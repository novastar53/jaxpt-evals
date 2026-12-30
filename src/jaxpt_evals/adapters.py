"""Load a trusted source checkout, without invoking a trainer or its CLI."""

import importlib
import sys
from dataclasses import asdict
from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from .engine import Model

ARCHES = {
    "gpt": ("GPT", "GPTConfig"),
    "smollm": ("SmolLM", "SmolLM_Config"),
    "tiny_moe": ("Tiny_MoE", "Tiny_MoE_Config"),
    "tiny_moe_2": ("Tiny_MoE_2", "Tiny_MoE_2_Config"),
    "tiny_moe_3": ("Tiny_MoE_3", "Tiny_MoE_3_Config"),
}


def _source(root, module, filename):
    root = Path(root).expanduser().resolve(strict=True)
    expected = (root / filename).resolve(strict=True)
    if not expected.is_relative_to(root):
        raise ValueError("Source file outside checkout")
    sys.path.insert(0, str(root))
    try:
        loaded = importlib.import_module(module)
    finally:
        sys.path.pop(0)
    if Path(loaded.__file__).resolve() != expected:
        raise ImportError(f"Conflicting {module} import. Use a fresh process.")
    return loaded


def _config(cls, settings):
    settings = dict(settings)
    if settings.get("use_cache"):
        raise ValueError("Evaluation needs use_cache=false")
    for key in ("dtype", "param_dtype"):
        if key in settings:
            settings[key] = {
                "bfloat16": jnp.bfloat16,
                "float32": jnp.float32,
                "float16": jnp.float16,
            }[settings[key]]
    if "window_size" in settings:
        settings["window_size"] = tuple(settings["window_size"])
    return cls(**settings)


def load(backend, repo, checkpoint, settings, *, arch=None, step=None):
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    if not checkpoint.is_dir():
        raise ValueError("Expected a local Orbax directory")
    if backend == "tiny_moe":
        if arch is not None:
            raise ValueError("--arch applies only to jaxpt")
        api = _source(repo, "inference", "inference.py")
        module, step = api.load_model_with_step(
            checkpoint, step, config=_config(api.Config, settings)
        )
        mesh = api.model_mesh(module)
        graph, state = nnx.split(module)

        def forward(state, ids):
            model = nnx.merge(graph, state)
            return model.hidden_states(ids)[0], model.embedding.attend

        cap = module.config.logit_softcap
    elif backend == "jaxpt":
        if arch not in ARCHES or step is not None:
            raise ValueError(
                "Specify --arch and the exact checkpoint-N.pt directory for jaxpt"
            )
        api = _source(
            Path(repo).expanduser() / "src", "jaxpt.models", "jaxpt/models/__init__.py"
        )
        model_name, cfg_name = ARCHES[arch]
        cfg = _config(getattr(api, cfg_name), settings)
        mesh = jax.sharding.Mesh(jax.devices()[:1], ("devices",))
        with mesh, jax.default_device(jax.devices()[0]):
            # These model-only checkpoints omit RNG state. Supply explicit
            # destination sharding so a GPU training mesh need not exist here.
            template = nnx.eval_shape(
                lambda: getattr(api, model_name)(
                    cfg, nnx.Rngs(default=0, gate_noise=42)
                )
            )
            graphdef, rng, weights = nnx.split(template, nnx.RngState, ...)
            target = jax.tree.map(
                lambda x, layout: jax.ShapeDtypeStruct(
                    x.shape, x.dtype, sharding=layout
                ),
                weights,
                nnx.get_named_sharding(weights, mesh),
            )
            with ocp.StandardCheckpointer() as reader:
                weights = reader.restore(checkpoint, target=target)
            rng = jax.tree.map(
                lambda x: (
                    jax.random.key(42)
                    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
                    else jnp.zeros(x.shape, x.dtype)
                ),
                rng,
            )
            module = nnx.merge(graphdef, rng, weights)
            if arch != "gpt":
                position = importlib.import_module("jaxpt.modules.position")
                position.refresh_llama_rope(module)
            module.eval()
            graph, state = nnx.split(module)

        def forward(state, ids):
            result = nnx.merge(graph, state)(ids)
            return result[0] if isinstance(result, tuple) else result

        cap = 0
    else:
        raise ValueError(f"Unknown backend {backend}")
    cfg = module.config
    return Model(
        forward,
        state,
        cfg.block_size,
        cfg.vocab_size,
        cap,
        arch == "tiny_moe_3",
        mesh,
        deferred_projection=backend == "tiny_moe",
    ), {
        "backend": backend,
        "arch": arch or "tiny_moe",
        "step": step,
        "checkpoint": str(checkpoint),
        "config": asdict(cfg),
    }
