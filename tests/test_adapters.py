"""Optional CPU round trips against the actual sibling source trees."""

import os
from dataclasses import dataclass
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from jaxpt_evals.adapters import ARCHES, _source, load
from jaxpt_evals.engine import Request, Scorer

JAXPT = Path(os.getenv("JAXPT_REPO", "~/dev/jaxpt")).expanduser()
TINY = Path(os.getenv("TINY_MOE_REPO", "~/dev/tiny_moe")).expanduser()
SMALL = dict(
    n_layer=2,
    n_embed=16,
    block_size=8,
    vocab_size=32,
    n_head=2,
    sdpa_implementation="xla",
)
IDS = [3, 1, 5, 2, 9, 4]


def reference(module, cap=0):
    total = 0
    for i in range(2, len(IDS)):
        output = module(jnp.array([IDS[:i]]))
        logits = output[0] if isinstance(output, tuple) else output
        scores = logits[0, -1].astype(jnp.float32)
        if cap:
            scores = cap * jnp.tanh(scores / cap)
        total += float(jax.nn.log_softmax(scores)[IDS[i]])
    return total


@pytest.mark.skipif(not (JAXPT / "src/jaxpt").is_dir(), reason="No jaxpt checkout")
@pytest.mark.parametrize("arch", ARCHES)
def test_jaxpt(tmp_path, arch):
    api = _source(JAXPT / "src", "jaxpt.models", "jaxpt/models/__init__.py")
    model_name, cfg_name = ARCHES[arch]
    params = dict(**SMALL, n_mlp_hidden=32)
    if arch != "gpt":
        params["n_kv_head"] = 1
    if arch.startswith("tiny"):
        params["n_experts"] = 2
    cfg = getattr(api, cfg_name)(**params)
    path = tmp_path / "checkpoint-11.pt"
    with jax.sharding.Mesh(jax.devices()[:1], ("devices",)):
        module = getattr(api, model_name)(cfg, nnx.Rngs(default=5, gate_noise=7))
        module.save_checkpoint(path)
        module.eval()
        expected = reference(module)
    model, _ = load("jaxpt", JAXPT, path, params, arch=arch)
    assert model.prefix_only == (arch == "tiny_moe_3")
    actual = Scorer(model, 2).score([Request(IDS, 2)])
    np.testing.assert_allclose(actual, [expected], atol=0.005)


@dataclass
class Trainer:
    lr: float = 0.01


class Cursor:
    def cursor(self):
        return {"position": 0}


@pytest.mark.skipif(
    not (TINY / "inference.py").is_file(), reason="No tiny_moe checkout"
)
def test_tiny_moe(tmp_path):
    api = _source(TINY, "inference", "inference.py")
    ckpt = _source(TINY, "training_checkpoint", "training_checkpoint.py")
    params = dict(**SMALL, n_glu_hidden=32, n_kv_head=1, logit_softcap=0.08)
    cfg = api.Config(**params)
    path = tmp_path / "run"
    with (
        jax.sharding.Mesh(jax.devices()[:1], ("devices",)),
        ckpt.new_checkpoints(path) as manager,
    ):
        module = api.Tiny_MoE(cfg, nnx.Rngs(default=5, gate_noise=7))
        opt = nnx.Optimizer(module, optax.adamw(0.01), wrt=nnx.Param)
        ckpt.save_training(manager, module, opt, Trainer(), Cursor(), Cursor())
        module.eval(add_noise=False, load_balance_loss=False, z_loss=False)
        expected = reference(module, cfg.logit_softcap)
    model, info = load("tiny_moe", TINY, path, params)
    assert info["step"] == 0
    actual = Scorer(model, 2).score([Request(IDS, 2)])
    np.testing.assert_allclose(actual, [expected], atol=0.005)
