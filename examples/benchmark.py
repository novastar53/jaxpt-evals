"""Compare warm scoring paths on identical tokenized ARC candidates."""

from pathlib import Path
from time import perf_counter

import flax.nnx as nnx
import jax
import numpy as np
import tiktoken

from jaxpt_evals.adapters import _source
from jaxpt_evals.engine import Model, Request, Scorer
from jaxpt_evals.tasks import dataset, questions


def benchmark():
    api = _source(Path.home() / "dev/tiny_moe", "inference", "inference.py")
    mesh = jax.sharding.Mesh(jax.devices()[:1], ("devices",))
    with mesh:
        cfg = api.Config(
            n_layer=2,
            n_embed=16,
            n_glu_hidden=32,
            n_head=2,
            n_kv_head=1,
            block_size=256,
            sdpa_implementation="xla",
        )
        module = api.Tiny_MoE(cfg, nnx.Rngs(default=5, gate_noise=7))
        module.eval(add_noise=False, load_balance_loss=False, z_loss=False)
        graph, state = nnx.split(module)

    def deferred(state, ids):
        model = nnx.merge(graph, state)
        return model.hidden_states(ids)[0], model.embedding.attend

    def full(state, ids):
        return nnx.merge(graph, state)(ids)[0]

    encode = tiktoken.get_encoding("gpt2").encode_ordinary
    rows = []
    path = dataset("arc-easy", Path(".cache/data"))
    for q in list(questions("arc-easy", path))[:32]:
        prompt = encode(q.prompt)
        for choice in q.choices:
            rows.append(Request(prompt + encode(" " + choice), len(prompt)))

    print(f"{mesh.devices[0]} · {len(rows)} candidates")
    reference = None
    for fn, batch_size in [(full, 1), (full, 4), (deferred, 4)]:
        model = Model(
            fn,
            state,
            cfg.block_size,
            cfg.vocab_size,
            cfg.logit_softcap,
            mesh=mesh,
            deferred_projection=fn is deferred,
        )
        scorer = Scorer(model, batch_size)
        start = perf_counter()
        scores = scorer.score(rows)
        cold = perf_counter() - start
        if reference is None:
            reference = scores
        durations = []
        for _ in range(3):
            start = perf_counter()
            scores = scorer.score(rows)
            durations.append(perf_counter() - start)
        error = np.max(np.abs(scores - reference))
        print(
            f"{fn.__name__:8} B={batch_size} first={cold:.3f}s median={np.median(durations):.3f}s max_delta={error:.6g}"
        )


if __name__ == "__main__":
    benchmark()
