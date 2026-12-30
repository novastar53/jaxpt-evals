# What to evaluate next

The first decision is which pretraining run deserves more compute. For small base models, a score that separates neighboring checkpoints is useful even before the model can follow instructions. Keep a fixed set of examples across ablations and include a continuous loss alongside discrete accuracy. This recommendation draws on [Signal and Noise](https://arxiv.org/abs/2508.13144) and [Quantifying Variance in Evaluation Benchmarks](https://arxiv.org/abs/2406.10229).

## Priority order

| Rank | Suite or addition | When to run | Reason and acceptance test |
| --- | --- | --- | --- |
| 1 · available | Held-out FineWeb-Edu or another local validation shard | Every checkpoint | Compare loss on the same token IDs, offsets and context. Report token-weighted cross-entropy and perplexity. Check against direct next-token loss with auxiliary losses disabled. |
| 2 · available | [HellaSwag validation](https://huggingface.co/datasets/Rowan/hellaswag) and [ARC Easy and Challenge test](https://huggingface.co/datasets/allenai/ai2_arc) | Fixed small samples during training, full splits at milestones | HellaSwag preserves the local jaxpt task. ARC adds short science answers and a harder split at little extra engineering cost. Log gold-answer loss even when accuracy stays flat. Keep final test results out of hyperparameter selection. |
| 3 · next | [Paloma](https://arxiv.org/abs/2312.10523) domain slices | Every major training or data change | Start with prose, web and code from distinct sources. Use document boundaries and a fixed per-domain byte budget. Add bits per UTF-8 byte for tokenizer changes. Validate against Paloma's windowing before labeling results as comparable. |
| 4 | [OLMES](https://arxiv.org/abs/2406.08446) core multiple choice | Milestones | Add PIQA, WinoGrande, OpenBookQA and BoolQ, then complete [core_9mcqa](https://github.com/allenai/olmes). Pin few-shot examples, normalization, choice ordering and prompts. Match per-item reference scores before publishing an aggregate. |
| 5 | [DataComp-LM CORE](https://arxiv.org/abs/2406.11794) | Finalists and pretraining recipe comparisons | Broader capability check for data ablations. Implement the exact task roster, scoring and baselines. Use the [corrected v2 centering](https://github.com/mlfoundations/dclm#readme). Never present a partial mean as CORE. |
| 6 | MMLU by subject, then [tinyBenchmarks](https://arxiv.org/abs/2402.14992) | Once models score reliably above chance | Establish full-subject baselines under OLMES. Compare rank order and absolute error for a curated subset on held-out local model families. Random limits are for development only. |
| 7 | [RULER](https://arxiv.org/abs/2404.06654) | Move up for context-extension experiments | Sweep retrieval and tracing at lengths that fit each model. Require prefix-safe decoding and report results by length. Start with loss by token position. |
| 8 | [GSM8K](https://arxiv.org/abs/2110.14168) and [IFEval](https://arxiv.org/abs/2311.07911) | After generation support, especially instruction tuning | Add batched greedy decoding, tested stop rules and answer extraction. Count malformed answers. IFEval checks verifiable constraints and is useful once models follow instructions. |

## Framework choices

Use the native JAX loop for frequent evaluations. Match external protocols through versioned task definitions and small reference cases. Keep the distinction between task data, scoring protocol and execution backend explicit.

| Reference | Best use here | Main cost or risk |
| --- | --- | --- |
| [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) | First interoperability target. Translate its likelihood requests to the existing scorer, including rolling windows in a separate path. | Its [HellaSwag formatting](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py) differs from the raw jaxpt context. Pin a harness commit and golden prompts. |
| [OLMES](https://github.com/allenai/olmes) | Reference for reproducible base-model comparisons, few-shot examples and task aggregation. | A shared dataset name alone does not establish protocol parity. |
| [Hugging Face Lighteval](https://github.com/huggingface/lighteval) | Revisit the older jaxpt integrations for task coverage and per-sample diagnostics. | Validate token boundaries and normalization against one canonical implementation before maintaining a second adapter. |
| [DCLM](https://github.com/mlfoundations/dclm) | Final pretraining data comparisons with versioned aggregation. | Higher task count and changing baseline versions complicate quick comparisons. |

## Suggested cadence

1. For a smoke check, run eight questions per task and inspect the counts and vocabulary. With 256 independent questions, the worst-case binomial standard error is about 3.1 percentage points. Small differences need more data.
2. For frequent comparisons, fix a validation shard, context and token budget. Use an unchanged seeded question subset as a diagnostic. Keep a separate untouched evaluation set for final comparisons. Never tune on ARC test scores.
3. For milestones, evaluate complete splits and compare per-task results before summarizing. Add paired bootstrap intervals on per-example differences once per-example export exists. Check overlap with the training corpus before claiming generalization.

The ranking is a recommendation for these base-model projects. Only the first two rows and custom choice files ship today.
