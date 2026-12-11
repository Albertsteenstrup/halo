# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @AlbertSteenstrup
- Branch of the public fork that holds the final code: submission

## What changed and why

I post-trained Ministral 3 8B with Halo's on-policy self-distillation (`scripts/training/distillation/self_distill.py`)
to write SQLite queries that give the right rows on two databases with the same tables but different data.
For each training question the base model often gets wrong, a script builds a hint from one of its own failed tries:
what went wrong, where its result differs from the right one, the failed query, a rule for the pitfall and the
checked answer. Only the teacher pass sees the hint, so the model learns to answer without it the way it would with it.
A quarter of the 1,567 training rows are general SQL questions answered by the base model itself, which keeps its
other SQL skills. The new code is in `competition_ft/`: data builders, the eval, the training config and Modal launchers.

## Result

On 312 held-out questions in 6 domains not used in training, with up to 4 turns, dual-DB exact is **33.45% for the
base model and 72.64% for the published adapter**, training seed 1001. Each side is the mean of eval seeds 42, 123 and 456,
temperature 0.2, 1,024 tokens per turn, vLLM 0.32.0, one H100. Numbers are rounded against me.
The eval sends each question as its two chat messages. Before commit `504cc515` it sent them as one text; the
manifest keeps every number measured that way under "old prompt form".

| Measured point | Base | Adapter |
|---|---:|---:|
| Held-out, 4 turns, mean of training seeds 1001-1003 (72.64 / 75.85 / 76.81, sd 2.18) | 33.45 | 75.10 |
| Held-out, one turn, seed 1001 / mean of 3 training seeds | 32.70 | 72.64 / 75.24 |
| fresh_v2: 104 questions in 2 new domains, not used to choose the recipe, seed 1001 / mean of 3 | 67.31 | 74.67 / 72.43 |
| fresh_v1: 104 questions in 2 other new domains, used as a dev set, seed 1001 / mean of 3 | 52.25 | 62.82 / 63.46 |
| BIRD Mini-Dev execution accuracy (500), seed 1001 / mean of 3 | 13.20 | 15.60 / 14.86 |
| MMLU-Pro (300, 3 eval seeds), seed 1001 | 64.78 | 62.88 |
| IFBench prompt-strict (300, 3 eval seeds), seed 1001 | 23.78 | 24.00 |
| BFCL_v3 correct of 250, greedy, seed 1001 / mean of 3 | 227 | 224 / 223.66 |
| Greedy, item by item, seed 1001: MMLU-Pro (1,000) / IFBench / LiveCodeBench (175) / GPQA Diamond / AIME25 | 64.70 / 25.00 / 29.15 / 45.96 / 26.67 | 64.00 / 23.00 / 30.28 / 44.94 / 23.33 |
| Clean clone of commit `504cc515` on Modal: eval command on the published adapter / retrain with `run.command` (seed 1001) | 33.34 | 72.75 / 75.00 |
| Old prompt form: held-out, 4 turns, seed 1001 / mean of 3 training seeds (68.37 / 83.54 / 71.26, sd 8.06) | 35.69 | 68.37 / 74.39 |

No general-skills task differs from the base model at p < 0.05 in an item-by-item McNemar test.

## How to reproduce

Train (one H100; the run reads the dataset and the base model from HuggingFace):

```bash
torchrun --nproc_per_node=1 scripts/training/distillation/self_distill.py competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml --seed=1001 --output_dir=/tmp/diag-opsd-12dom-rehearse-s1001 --report_to=none
```

Serve the base model and the adapter with the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
`$ADAPTER` is the HuggingFace repo `AlbertSteenstrup/Ministral-3-8B-DualDB-SQL-LoRA`, or the last
`checkpoint-*` folder under `/tmp/diag-opsd-12dom-rehearse-s1001` after your own run:

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port 8000 --max-model-len 16384 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --enable-lora --max-lora-rank 32 --lora-modules dualdb=$ADAPTER
```

Optional, for faster answers: add a converted copy of a third-party EAGLE-3 draft head to the same line.
For one request at a time the adapter then writes 220.8 instead of 121.0 tokens per second (50 held-out prompts),
and the held-out score is 72.75 instead of 72.33, within sampling noise. Every other number on this page is
measured without the head.

```bash
--speculative-config '{"method": "eagle3", "model": "AlbertSteenstrup/Ministral-3-8B-Instruct-2512-EAGLE3-vLLM", "num_speculative_tokens": 3}'
```

`modal run competition_ft/modal/modal_sql_speed.py` measures the speed and the held-out score with and without
the head on one Modal H100.

Score the base model and the adapter on the 312 held-out items (4 turns, eval seeds 42, 123 and 456, T 0.2):

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000/v1 python competition_ft/eval_dualdb.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16
VLLM_SERVER_URL=http://127.0.0.1:8000/v1 python competition_ft/eval_dualdb.py --model dualdb
```

`--dataset FILE` scores your own items in the same JSONL format instead.
`competition_ft/modal_rehearsal.py` runs these steps from a clean clone on Modal.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- On-policy self-distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)), run with Halo's `self_distill.py`. I add the hints: built from the model's own failed queries and how their results differ on two databases.
- SQaLe-2 ([trl-lab/SQaLe-2-text-to-SQL-Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and `-Schemas`, MIT): the prompts of the rehearsal rows.
- The EAGLE-3 draft head [flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512](https://huggingface.co/flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512) (Apache-2.0), used unchanged in the optional faster serve line; I only converted its format.

## Limits

- The 22 domains are synthetic and written by one team. Questions in a domain come from 13 templates, so the held-out score measures new schemas and data, not new kinds of question.
- Results vary by training seed: held-out 72.64 / 75.85 / 76.81 for seeds 1001-1003.
- On fresh_v1 the fine-tuned model gets about half as many moderate questions right as the base model, though its total is higher (seed 1001: 62.82 vs 52.25).
- No model runs a probe query: each question's system message asks for one final query. With the old prompt form the base model sometimes did.
- The base model's score depends on the prompt form: with the old form it scored 67.63 on fresh_v1 and 58.34 on fresh_v2, now 52.25 and 67.31.
- BFCL_v3 is 3 items lower than the base model for seed 1001 (224 vs 227). IFBench and AIME25 are lower in the greedy check, but not significantly.
- BIRD scores are low for every model, because the 2026-10-26 revision of BIRD Mini-Dev is harder. Compare them only within this harness.
- One general SQL training row shares the table name `recipes` with a held-out domain. Nothing else overlaps (decontamination report in the dataset).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AlbertSteenstrup, 2026-12-04
