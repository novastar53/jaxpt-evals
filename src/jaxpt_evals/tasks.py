"""Fixed zero-shot completion protocols and streaming held-out loss."""

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from .engine import Request, Scorer

ARC_ROOT = "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453"
SOURCES = {
    "hellaswag": (
        "https://huggingface.co/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet",
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    ),
    "arc-easy": (
        f"{ARC_ROOT}/ARC-Easy/test-00000-of-00001.parquet",
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    ),
    "arc-challenge": (
        f"{ARC_ROOT}/ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
}


def dataset(name, cache: Path):
    url, digest = SOURCES[name]
    dest = cache / f"{name}-{digest[:12]}{Path(url).suffix}"
    if dest.exists():
        data = dest.read_bytes()
    else:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    if not dest.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as out:
            out.write(data)
    return dest


@dataclass
class Question:
    prompt: str
    choices: list[str]
    answer: int


def questions(name, path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if name == "hellaswag":
                    yield Question(row["ctx"], row["endings"], int(row["label"]))
                else:
                    yield Question(row["prompt"], row["choices"], row["answer"])
    else:
        import pyarrow.parquet as pq

        for row in pq.ParquetFile(path).read().to_pylist():
            if name == "hellaswag":
                yield Question(row["ctx"], row["endings"], int(row["label"]))
                continue
            choices = row["choices"]
            yield Question(
                f"Question: {row['question']}\nAnswer:",
                choices["text"],
                choices["label"].index(row["answerKey"]),
            )


def multiple_choice(scorer: Scorer, items, encode, limit=None, seed=0):
    items = list(items)
    if not items:
        raise ValueError("No questions")
    indices = list(range(len(items)))
    if limit is not None and limit < len(items):
        random.Random(seed).shuffle(indices)
        indices = indices[:limit]
    lengths = []
    labels = []

    def requests_for_items():
        for i in indices:
            q = items[i]
            if (
                not isinstance(q.choices, list)
                or len(q.choices) < 2
                or type(q.answer) is not int
                or not 0 <= q.answer < len(q.choices)
            ):
                raise ValueError(f"Invalid choices or answer at index {i}")
            prompt = encode(q.prompt)
            labels.append(q.answer)
            counts = []
            for choice in q.choices:
                if not choice.strip():
                    raise ValueError(f"Empty choice at index {i}")
                suffix = encode(" " + choice)
                counts.append(len(suffix))
                yield Request(prompt + suffix, len(prompt))
            lengths.append(counts)

    sums = scorer.score(requests_for_items())
    offset = raw = norm = 0
    gold_loss = gold_tokens = 0
    for label, counts in zip(labels, lengths, strict=True):
        scores = sums[offset : offset + len(counts)]
        raw += int(np.argmax(scores) == label)
        norm += int(np.argmax(scores / counts) == label)
        gold_loss -= float(scores[label])
        gold_tokens += counts[label]
        offset += len(counts)
    return {
        "examples": len(labels),
        "accuracy": raw / len(labels),
        "accuracy_per_token": norm / len(labels),
        "gold_nll_per_token": gold_loss / gold_tokens,
        "sample_sha256": hashlib.sha256(
            np.asarray(indices, dtype="<i8").tobytes()
        ).hexdigest(),
    }


def read_tokens(path: Path):
    if path.suffix == ".npy":
        tokens = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".bin":
        header = np.fromfile(path, dtype="<i4", count=256)
        if (
            len(header) != 256
            or header[0] != 20240520
            or path.stat().st_size != 1024 + int(header[2]) * 2
        ):
            raise ValueError("Invalid FineWeb binary shard")
        tokens = np.memmap(path, dtype="<u2", mode="r", offset=1024)
    else:
        raise ValueError("Expected a .npy or .bin validation shard")
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or len(tokens) < 2:
        raise ValueError("Need a one-dimensional shard of integer token IDs")
    return tokens


def perplexity(scorer: Scorer, path: Path, window=None, limit=None):
    tokens = read_tokens(path)
    width = window if window is not None else scorer.model.context
    if not 1 <= width <= scorer.model.context:
        raise ValueError("Window outside model context")
    count = len(tokens) - 1
    if limit is not None:
        count = min(count, width * limit)
    # Adjacent windows share one boundary token. Every target counts once.
    scores = scorer.score(
        Request(tokens[i : min(i + width, count) + 1], 1)
        for i in range(0, count, width)
    )
    ce = -float(scores.sum()) / count
    fingerprint = hashlib.sha256()
    for i in range(0, count + 1, 1 << 20):
        fingerprint.update(
            np.asarray(tokens[i : min(i + (1 << 20), count + 1)], dtype="<i4").tobytes()
        )
    digest = fingerprint.hexdigest()
    return {
        "tokens": count,
        "window": width,
        "cross_entropy": ce,
        "perplexity": math.exp(ce),
        "token_sha256": digest,
    }
