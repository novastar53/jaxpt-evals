"""One checkpoint, many tasks. No training data loader or optimizer required."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import jax
import tiktoken

from .adapters import ARCHES, load
from .engine import Scorer
from .tasks import SOURCES, dataset, multiple_choice, perplexity, questions


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def revision(path):
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer(name):
    if name == "gpt2":
        return tiktoken.get_encoding("gpt2").encode_ordinary, name
    from tokenizers import Tokenizer

    path = Path(name).expanduser()
    enc = Tokenizer.from_file(str(path))
    enc.no_padding()
    enc.no_truncation()
    return lambda s: enc.encode(s, add_special_tokens=False).ids, fingerprint(path)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["tiny_moe", "jaxpt"], required=True)
    p.add_argument("--repo", type=Path, help="Trusted checkout (default ~/dev/BACKEND)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--step", type=int, help="tiny_moe retained step (default latest complete)"
    )
    p.add_argument("--arch", choices=ARCHES, help="Required for jaxpt")
    p.add_argument("--config", type=Path, help="JSON overrides to model configuration")
    p.add_argument(
        "--tasks", nargs="+", choices=[*SOURCES, "ppl", "custom"], required=True
    )
    p.add_argument(
        "--shard", type=Path, help="Pretokenized validation .bin or .npy for ppl"
    )
    p.add_argument(
        "--window", type=positive, help="ppl context length (default model context)"
    )
    p.add_argument("--custom", type=Path, help="Local multiple-choice JSONL")
    p.add_argument("--hellaswag", type=Path, help="Local HellaSwag validation JSONL")
    p.add_argument("--tokenizer", default="gpt2", help="gpt2 or path to tokenizer.json")
    p.add_argument(
        "--limit", type=positive, help="Max questions or validation windows per task"
    )
    p.add_argument("--seed", type=int, default=0, help="Subsample seed for questions")
    p.add_argument(
        "--batch-size", type=positive, default=8, help="Candidate rows per batch"
    )
    p.add_argument("--cache", type=Path, default=Path(".cache/data"))
    p.add_argument(
        "--output", type=Path, help="New JSON report (always printed to stdout)"
    )
    args = p.parse_args(argv)
    if args.backend == "jaxpt" and (not args.arch or args.step is not None):
        p.error("jaxpt needs --arch and a checkpoint directory without --step")
    if args.backend == "tiny_moe" and args.arch:
        p.error("--arch is for jaxpt only")
    if len(set(args.tasks)) != len(args.tasks):
        p.error("Duplicate task")
    if "ppl" in args.tasks and args.shard is None:
        p.error("ppl needs --shard")
    if "custom" in args.tasks and args.custom is None:
        p.error("custom needs --custom")
    if args.output and args.output.exists():
        p.error("Report already exists")
    if (
        args.arch == "smollm"
        and args.tokenizer == "gpt2"
        and set(args.tasks) != {"ppl"}
    ):
        p.error("Provide the training tokenizer.json for SmolLM")
    return args


def evaluate(args):
    repo = (args.repo or Path.home() / "dev" / args.backend).expanduser().resolve()
    settings = json.loads(args.config.read_text()) if args.config else {}
    start = perf_counter()
    model, info = load(
        args.backend, repo, args.checkpoint, settings, arch=args.arch, step=args.step
    )
    scorer = Scorer(model, args.batch_size)
    report = {
        "protocol": "jaxpt-evals-v1",
        "model": info,
        "model_revision": revision(repo),
        "eval_revision": revision(Path(__file__).resolve().parent),
        "jax": jax.__version__,
        "devices": [str(d) for d in model.mesh.devices.flat],
        "batch_size": args.batch_size,
        "limit": args.limit,
        "seed": args.seed,
        "prefix_only": model.prefix_only,
        "load_seconds": perf_counter() - start,
        "tasks": {},
    }
    if model.prefix_only:
        print(
            "SoftMOE requires a separate forward pass per target. Start with --limit 1.",
            file=sys.stderr,
        )
    encode = None
    for name in args.tasks:
        before = scorer.batches, scorer.input_slots, scorer.targets
        start = perf_counter()
        if name == "ppl":
            metrics = perplexity(scorer, args.shard, args.window, args.limit)
        else:
            if encode is None:
                encode, report["tokenizer"] = tokenizer(args.tokenizer)
            path = getattr(args, name, None) or dataset(name, args.cache)
            metrics = multiple_choice(
                scorer, questions(name, path), encode, args.limit, args.seed
            )
            metrics["dataset_sha256"] = fingerprint(path)
        elapsed = perf_counter() - start
        targets = scorer.targets - before[2]
        report["tasks"][name] = {
            **metrics,
            "seconds": elapsed,
            "batches": scorer.batches - before[0],
            "input_slots": scorer.input_slots - before[1],
            "scored_tokens": targets,
            "scored_tokens_per_second": targets / elapsed,
        }
    return report


def main(argv=None):
    args = parse(argv)
    report = evaluate(args)
    result = json.dumps(report, indent=2, default=str, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            print(result, file=f)
    print(result)


if __name__ == "__main__":
    main()
