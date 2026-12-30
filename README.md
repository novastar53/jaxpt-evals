# jaxpt-evals

Evaluate JAX language models directly from local Orbax checkpoints. Load a checkpoint once, run multiple tasks, and save a JSON report with metrics, data fingerprints and timing. Start with **validation loss** to compare pretraining runs and **HellaSwag** to check whether improvements transfer to completion ranking.

[Evaluation priorities and research](docs/roadmap.md) · [Scoring engine](src/jaxpt_evals/engine.py) · [CPU benchmark](examples/benchmark.py)

## Quick start

Use Python 3.12 or 3.13 and uv. This environment imports model source from trusted local checkouts. It does not install the two training projects together, which would conflict because they pin different Python versions.

```sh
uv sync --locked --python 3.13.1 --extra jaxpt --extra benchmarks
source .venv/bin/activate
jaxpt-evals --help
python examples/smoke.py
```

The smoke test uses `~/dev/jaxpt`, temporary random GPT weights, a synthetic token stream and eight real questions per benchmark. It checks the pipeline. Its scores have no scientific meaning. First use fetches the GPT-2 encoding and the requested public datasets. Dataset cache entries under `.cache/data` are verified against pinned SHA-256 digests. No checkpoint leaves the machine.

For NVIDIA Linux, add `--extra cuda` to the sync command. CPU was tested locally. Use `--repo PATH` to select a different model checkout. The examples below use placeholder checkpoint and validation paths.

### Standalone tiny_moe

```sh
jaxpt-evals --backend tiny_moe --checkpoint /path/to/run \
  --tasks hellaswag arc-easy arc-challenge --limit 128 --seed 0 \
  --batch-size 8 --output results/quick.json

jaxpt-evals --backend tiny_moe --checkpoint /path/to/run --step 10000 \
  --tasks ppl --shard /path/to/val.bin --window 1024 --limit 64 \
  --output results/validation-10000.json
```

Pass the run directory containing numbered steps. The adapter uses the [native loader](https://github.com/novastar53/tiny_moe/blob/5b68f9470d4b55790aa1b9ddcc3d554817122c18/inference.py) to select the latest complete step or the requested retained step. It restores only model state, disables noise and auxiliary losses, and applies the training logit softcap in FP32. The default architecture comes from Config. For a different architecture supply expected settings with `--config FILE.json`. Batch size must divide evenly across the visible device mesh.

### jaxpt

```sh
jaxpt-evals --backend jaxpt --arch tiny_moe_2 \
  --config examples/jaxpt-tiny-moe-2.json \
  --checkpoint /path/to/checkpoints/run/checkpoint-10000.pt \
  --tasks hellaswag --hellaswag ~/dev/jaxpt/hellaswag/hellaswag_val.jsonl \
  --batch-size 4 --limit 128 --output results/jaxpt-10000.json
```

Select the exact model-only Orbax directory, even though the suffix is `.pt`. Use `gpt`, `smollm`, `tiny_moe`, `tiny_moe_2` or `tiny_moe_3`. The adapter restores onto the first visible device using an abstract parameter tree. JSON fields override the architecture defaults. Match the training run, including shape-independent settings like RoPE frequency and router capacity. These checkpoints lack a complete embedded configuration. The [example](examples/jaxpt-tiny-moe-2.json) matches [train_tiny_moe_2.py](https://github.com/novastar53/jaxpt/blob/9beb626014e19bd6409d93e23100f0655126672b/trainers/train_tiny_moe_2.py) using XLA attention.

**SoftMoE caution.** In this [jaxpt implementation](https://github.com/novastar53/jaxpt/blob/9beb626014e19bd6409d93e23100f0655126672b/src/jaxpt/modules/moe.py), Tiny_MoE_3 dispatch mixes all time positions. The scorer therefore supplies only the exact prefix for each next-token prediction. This can compile once per prefix length and is expensive. Start with `--window 16 --limit 1` for loss. These scores measure prefix prediction and can differ from the training objective.

## Metrics and comparability

| Task | Inputs | Outputs |
| --- | --- | --- |
| `ppl` | Flat integer .npy or FineWeb .bin with 256 little-endian int32 header values and uint16 tokens | Mean next-token cross-entropy in nats and its exponential |
| `hellaswag` | [Validation](https://huggingface.co/datasets/Rowan/hellaswag), 10,042 questions. Uses raw ctx and endings like jaxpt. Optional local JSONL. | Raw accuracy, accuracy using mean log probability per answer token, gold-answer loss |
| `arc-easy`, `arc-challenge` | [Test](https://huggingface.co/datasets/allenai/ai2_arc), 2,376 and 1,172 questions. Prompt is `Question: {question}\nAnswer:` | Same three metrics |
| `custom` | `--custom questions.jsonl` with one record like `{"prompt":"The sky is","choices":["blue","square"],"answer":0}` per line | Same three metrics |

* Each choice gets a leading space and is encoded separately from the prompt, with no BOS or EOS. Use the training tokenizer. GPT-2 is the default. Pass a local `--tokenizer /path/to/tokenizer.json` for SmolLM or other vocabularies with the jaxpt extra installed.
* Raw accuracy maximizes summed conditional log probability. `accuracy_per_token` divides each sum by that choice's token count first. Ties favor the first choice. `gold_nll_per_token` pools all correct-answer tokens. These are local zero-shot protocols. Published harness results may use other prompts or normalization.
* Validation windows reset context every `--window` predictions, sharing one token at boundaries so each target after the initial token counts once. A short tail counts by token. The standalone trainer skips a boundary target between batches, so long-run values can differ. Compare identical token hashes and windows with the same tokenizer.
* `--limit` caps seeded questions per task or consecutive validation windows from offset zero. Omit it for full evaluations. Overlong inputs and invalid IDs fail explicitly. Select a fresh output name for every report.

## Speed and extension

The JIT kernel takes weights as inputs. Causal rows are grouped into powers of two starting at 32 and capped by context length. Padding masks exclude unused targets. A bounded queue overlaps dispatch and host work. Only row sums return to the host. Standalone tiny_moe projects at most 32 positions for short endings and uses 128-position tiles for long sequences. The jaxpt path uses the native full logits, so reduce the batch size for long windows.

For repeated runs, set `export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax"` before launch in a trusted directory. See the [JAX cache guide](https://docs.jax.dev/en/latest/persistent_compilation_cache.html). Reported task time includes data preparation and any compilation. Run `python examples/benchmark.py` for separate first-call and warm timings on 128 ARC candidates using a small random standalone model. Measure on the deployment hardware before choosing a batch size.

To evaluate another causal JAX model, supply a pure forward function with logits shaped [batch, time, vocabulary]. The first target index is zero-based, so a two-token prompt uses `start=2`.

```python
from jaxpt_evals.engine import Model, Request, Scorer

model = Model(forward=apply_fn, state=params, context=2048, vocab=50304)
scorer = Scorer(model, batch_size=8)
scores = scorer.score([Request([10, 11, 12, 13], start=2)])
```

## Verification

```sh
ruff check src tests examples
pytest -q
XLA_FLAGS=--xla_force_host_platform_device_count=2 pytest -q tests/test_adapters.py::test_tiny_moe
```

Tests require no benchmark downloads. Integration tests create temporary miniature checkpoints with the source repositories and compare restored results against direct prefix predictions. Missing checkouts skip those tests. Set `JAXPT_REPO` and `TINY_MOE_REPO` for alternative test locations. Tested source revisions are linked above. No production-scale checkpoint or GPU throughput has been verified.
