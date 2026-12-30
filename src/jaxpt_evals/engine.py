"""Batched conditional log likelihood. Only one number per row leaves the device."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class Model:
    # forward(state, integer_ids) -> logits, or (features, projection) inside jit
    forward: Callable
    state: Any
    context: int
    vocab: int
    softcap: float = 0
    prefix_only: bool = False
    mesh: jax.sharding.Mesh | None = None
    deferred_projection: bool = False


@dataclass
class Request:
    tokens: list[int] | np.ndarray
    start: int  # index of first target, at least 1


def _logp(logits, targets, cap):
    scores = logits.astype(jnp.float32)
    if cap > 0:
        scores = cap * jnp.tanh(scores / cap)
    chosen = jnp.take_along_axis(scores, targets[..., None], axis=-1)[..., 0]
    return chosen - jax.nn.logsumexp(scores, axis=-1)


def _kernel(model):
    @partial(jax.jit, static_argnames=("short",))
    def score(state, tokens, bounds, *, short):
        x, y = tokens[:, :-1], tokens[:, 1:]
        output = model.forward(state, x)
        positions = jnp.arange(1, tokens.shape[1])
        mask = (positions >= bounds[:, :1]) & (positions < bounds[:, 1:])
        if model.deferred_projection:
            # Project long sequences in tiles to bound the temporary vocabulary tensor.
            hidden, project = output
            if short:
                # Suffixes begin at different offsets. Gather the first 32 target
                # positions per row before multiplying by the vocabulary matrix.
                cols = bounds[:, :1] - 1 + jnp.arange(32)
                rows = jnp.arange(len(x))[:, None]
                valid = cols + 1 < bounds[:, 1:]
                cols = jnp.clip(cols, 0, x.shape[1] - 1)
                lp = _logp(project(hidden[rows, cols]), y[rows, cols], model.softcap)
                return jnp.where(valid, lp, 0).sum(axis=1)
            width = min(128, x.shape[1])
            pad = (-x.shape[1]) % width

            def chunks(a):
                padded = jnp.pad(a, [(0, 0), (0, pad)] + [(0, 0)] * (a.ndim - 2))
                return padded.reshape(len(a), -1, width, *a.shape[2:]).swapaxes(0, 1)

            def tile(args):
                features, labels, valid = args
                lp = _logp(project(features), labels, model.softcap)
                return jnp.where(valid, lp, 0).sum(axis=1)

            return jax.lax.map(tile, (chunks(hidden), chunks(y), chunks(mask))).sum(
                axis=0
            )
        if output.shape != (*x.shape, model.vocab):
            raise ValueError("Expected logits [batch, time, vocab]")
        if model.prefix_only:
            return _logp(output[:, -1], y[:, -1], model.softcap)
        lp = _logp(output, y, model.softcap)
        return jnp.where(mask, lp, 0).sum(axis=1)

    return score


class Scorer:
    def __init__(self, model: Model, batch_size: int = 8):
        if min(batch_size, model.context, model.vocab) <= 0:
            raise ValueError("Batch size, context and vocabulary must be positive")
        self.model, self.batch_size = model, batch_size
        self.kernel = _kernel(model)
        self.batches = self.input_slots = self.targets = 0
        self.sharding = None
        if model.mesh is not None and model.mesh.size > 1:
            if batch_size % model.mesh.size:
                raise ValueError("Batch size must be divisible by mesh size")
            self.sharding = jax.sharding.NamedSharding(
                model.mesh, jax.sharding.PartitionSpec("devices")
            )

    def _submit(self, length, rows):
        batch = np.zeros((self.batch_size, length + 1), dtype=np.int32)
        bounds = np.zeros((self.batch_size, 2), dtype=np.int32)
        for i, (_, tokens, start) in enumerate(rows):
            batch[i, : len(tokens)] = tokens
            bounds[i] = start, len(tokens)
        self.batches += 1
        self.input_slots += length * self.batch_size
        return self.kernel(
            self.model.state,
            jax.device_put(batch, self.sharding),
            jax.device_put(bounds, self.sharding),
            short=self.model.deferred_projection
            and length > 32
            and bool(np.all(bounds[:, 1] - bounds[:, 0] <= 32)),
        )

    def score(self, requests: Iterable[Request]) -> np.ndarray:
        """Sum log probabilities over each suffix in input order, never truncate."""
        buckets = defaultdict(list)
        totals = []
        pending = []

        def collect():
            indices, result = pending.pop(0)
            values = np.asarray(result)[: len(indices)]
            if not np.isfinite(values).all():
                raise FloatingPointError("Non-finite log likelihood")
            for idx, value in zip(indices, values, strict=True):
                totals[idx] += float(value)

        def submit(length):
            rows = buckets.pop(length)
            pending.append(([r[0] for r in rows], self._submit(length, rows)))
            if len(pending) >= 4:
                collect()

        with self.model.mesh if self.model.mesh is not None else nullcontext():
            for idx, req in enumerate(requests):
                ids = np.asarray(req.tokens)
                if (
                    ids.ndim != 1
                    or ids.dtype.kind not in "iu"
                    or not 1 <= req.start < len(ids)
                ):
                    raise ValueError("Need an integer prefix and at least one target")
                if len(ids) - 1 > self.model.context:
                    raise ValueError(
                        f"Input needs {len(ids) - 1} tokens, context is {self.model.context}"
                    )
                if ids.min() < 0 or ids.max() >= self.model.vocab:
                    raise ValueError("Token outside model vocabulary")
                totals.append(0.0)
                self.targets += len(ids) - req.start
                if self.model.prefix_only:
                    # Noncausal routing sees exactly the prefix, never right padding.
                    lengths = range(req.start, len(ids))
                else:
                    lengths = (len(ids) - 1,)
                for n in lengths:
                    length = (
                        n
                        if self.model.prefix_only
                        else min(self.model.context, max(32, 1 << (n - 1).bit_length()))
                    )
                    buckets[length].append(
                        (idx, ids[: n + 1], n if self.model.prefix_only else req.start)
                    )
                    if len(buckets[length]) == self.batch_size:
                        submit(length)
            for length in sorted(buckets):
                submit(length)
            while pending:
                collect()
        return np.asarray(totals)
