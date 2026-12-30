"""Exercise the public CLI on a temporary random jaxpt checkpoint, without training."""

import json
import tempfile
from pathlib import Path

import flax.nnx as nnx
import numpy as np

from jaxpt_evals.adapters import _source
from jaxpt_evals.cli import main

repo = Path.home() / "dev/jaxpt"
api = _source(repo / "src", "jaxpt.models", "jaxpt/models/__init__.py")
params = dict(n_layer=1, n_head=2, n_embed=16, n_mlp_hidden=32, block_size=512)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    model = api.GPT(api.GPTConfig(**params), nnx.Rngs(5))
    model.save_checkpoint(root / "checkpoint-0.pt")
    (root / "config.json").write_text(json.dumps(params))
    np.save(root / "val.npy", np.arange(100, dtype=np.uint16))
    main(
        [
            "--backend",
            "jaxpt",
            "--arch",
            "gpt",
            "--checkpoint",
            str(root / "checkpoint-0.pt"),
            "--config",
            str(root / "config.json"),
            "--tasks",
            "ppl",
            "hellaswag",
            "arc-easy",
            "arc-challenge",
            "--shard",
            str(root / "val.npy"),
            "--batch-size",
            "4",
            "--limit",
            "8",
        ]
    )
