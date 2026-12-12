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

I post-trained Ministral 3 8B with Halo into one LoRA adapter, in three stages. It writes better SQLite queries and
answers better on financial tables and text. `competition_ft/train_sql_finance.sh` runs the three stages from the
public data in [AlbertSteenstrup/dualdb-sql-finance-stages](https://huggingface.co/datasets/AlbertSteenstrup/dualdb-sql-finance-stages).

1. **SQL.** Halo's on-policy self-distillation (`scripts/training/distillation/self_distill.py`) on 12 synthetic
   domains. The teacher pass sees a hint built from one of the base model's failed queries; the student does not.
   `competition_ft/uncloc/train_routed.py` adds two things: each output row of each LoRA matrix steps by the root of
   the base model's measured uncertainty in that row, and the tenth of responses on which the hint teacher is least
   sure trains nothing. 294 steps.
2. **SQL repair.** The stage-1 model answers 3,000 questions on real schemas it never trained on. A failed answer is
   cut right before the first name SQLite rejects. The model writes 3 options there and finishes each 3 times. Options
   whose finishes run train, on the option's tokens only, weighted by how many run. 72 steps at a fifth of the stage-1 learning rate.
3. **Finance.** The 1,200 TAT-QA train questions on which the base model is most uncertain. Each target is the
   stage-2 model's own right reply when it sees a hint with the answer and where its facts sit; the student does not
   see the hint. 27% of the rows are SQL questions answered by the stage-2 model. 276 steps.

## Result

On 312 held-out SQL questions in 6 domains not used in training, with up to 4 turns, dual-DB exact is **33.77% for
the base model and 80.02% for the published adapter**, training seed 1001. My earlier SQL-only adapter scores 72.44
in the same job. On the TAT-QA test the adapter scores 78.17 against 70.60. Every score is the mean of eval seeds 42,
123 and 456 at temperature 0.2, with vLLM 0.32.0 on one B200; base and adapters ran in one job. Numbers are rounded
against me.

| Measured point | Base | Adapter, seed 1001 | Mean of seeds 1001-1003 |
|---|---:|---:|---:|
| SQL held-out (312) | 33.77 | 80.02 | 78.81 |
| SQL fresh_v1 / v2 / v3 / v4: 104 / 104 / 104 / 208 questions in new domains | 53.53 / 67.63 / 56.42 / 67.79 | 81.08 / 65.38 / 63.46 / 82.85 | 76.92 / 69.44 / 61.43 / 72.27 |
| SQL fresh_v5: 208 harder questions in 4 new domains | 48.88 | 43.42 | 43.64 |
| TAT-QA test (1,663) | 70.60 | 78.17 | 78.30 |
| FinQA test (1,147), never trained on | 71.64 | 71.96 | 73.78 |
| MATH-500 / GSM8K test (1,319) | 70.27 / 93.61 | 70.53 / 91.76 | 71.17 / 91.73 |
| MMLU-Pro (300) / IFBench prompt-strict (300) / BIRD Mini-Dev (500) | 65.12 / 22.00 / 13.60 | 60.33 / 22.33 / 13.86 | 60.88 / 23.29 / 12.84 |

The finance stage costs SQL: against the stage-2 model it starts from, held-out falls from 85.44 to 78.52 (mean of 3
training seeds, same jobs), while TAT-QA rises from 70.25 to 78.30. The math baselines come from an earlier job with
the same items and harness.

A retrain of seed 1001 with `run.command` from a clean clone of commit `082817c2` took 51 minutes on one B200. Its
first step matches the published run, then it drifts, since the GPU kernels are not deterministic. Against the
published adapter in one job it scores 78.20 against 79.17 on held-out, 77.71 against 78.21 on TAT-QA, and 67.07
against 70.80 on MATH-500.

## How to reproduce

Train (one B200, 51 minutes; the script reads the base model and the data from HuggingFace):

```bash
bash competition_ft/train_sql_finance.sh 1001 /tmp/sql-finance-s1001
```

Serve the base model and the adapter with the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.
`$ADAPTER` is `AlbertSteenstrup/Ministral-3-8B-SQL-Finance-LoRA`, or the last `checkpoint-*` folder under
`/tmp/sql-finance-s1001/stage3` after your own run:

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port 8000 --max-model-len 16384 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --enable-lora --max-lora-rank 32 --lora-modules sqlfin=$ADAPTER
```

Score SQL on the 312 held-out items (4 turns, eval seeds 42, 123 and 456, T 0.2):

```bash
VLLM_SERVER_URL=http://127.0.0.1:8000/v1 python competition_ft/eval_dualdb.py --model sqlfin
```

Score finance: build the items from TAT-QA's `tatqa_dataset_test_gold.json` and FinQA's `test.json`, then score.

```bash
python competition_ft/generality/finance/items.py --tatqa tatqa_dataset_test_gold.json --finqa test.json --out-dir /tmp/finance
python competition_ft/generality/math/eval_public.py --base-url http://127.0.0.1:8000/v1 --model sqlfin --items /tmp/finance/tatqa_test.jsonl --output /tmp/finance/sqlfin@tatqa.json --seeds 42,123,456
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- On-policy self-distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)), run with Halo's `self_distill.py`. I add the hints, built from the model's own failed queries.
- The uncertainty estimator of [arXiv:2603.29466](https://arxiv.org/abs/2603.29466) and [arXiv:2605.07776](https://arxiv.org/abs/2605.07776): it picks the finance questions and sets the row scales. Scaling each LoRA row's step by it is mine.
- The confidence gate of CARE-OPD ([arXiv:2611.34756](https://arxiv.org/abs/2611.34756)), unchanged.
- Option splicing and return-weighted training on the option's tokens, from SPLICE ([arXiv:2611.34777](https://arxiv.org/abs/2611.34777)). The cut at the first name SQLite rejects is mine.
- A fresh optimizer at each stage, from [Olmicro](https://allenai.org/papers/olmicro).
- SQaLe-2 ([trl-lab/SQaLe-2-text-to-SQL-Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and `-Schemas`, MIT): prompts and schemas of stage 2 and of the SQL rehearsal.
- TAT-QA ([NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA), CC BY 4.0): train questions of stage 3, test questions to score. FinQA ([czyssrs/FinQA](https://github.com/czyssrs/FinQA), MIT): test questions to score only.

## Limits

- The finance stage costs SQL: held-out is about 6.9 points below the stage-2 model it trains from.
- It costs general knowledge: MMLU-Pro is 60.33 against 65.12 for the base model, with the losses in law, biology, economics and computer science. The stage-1 and stage-2 models lose 1.45 in another job, so most of the loss comes with the finance stage.
- On fresh_v5 (208 harder questions) the adapter is below the base model: 43.42 against 48.88. My earlier SQL-only adapter is below it too (45.68). On fresh_v2, seed 1001 is 65.38 against 67.63.
- Results vary by training seed: held-out 80.02 / 75.21 / 81.19 and fresh_v4 82.85 / 70.19 / 63.78 for seeds 1001-1003.
- A retrain gives a different adapter. The clean-clone retrain of seed 1001 scores 67.07 on MATH-500, below the base model (70.27).
- GSM8K is 1.85 points below the base model. FinQA, never trained on, barely moves for seed 1001 (71.96 against 71.64).
- The SQL domains are synthetic and written by one team. Questions in a domain come from 13 templates, so the held-out score measures new schemas and data, not new kinds of question.
- 6 of the 1,663 TAT-QA test questions share more than half of their table and text with a training question (TAT-QA's own split). No test question shares a document with training.
- Not measured on this adapter: BFCL, LiveCodeBench, GPQA Diamond and AIME.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AlbertSteenstrup, 2026-12-04
