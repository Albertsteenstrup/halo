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

I post-trained Ministral 3 8B with Halo to write SQLite queries and to answer questions on financial tables and text.
`competition_ft/train_sql_finance.sh` trains it in three stages from the public data in
[AlbertSteenstrup/dualdb-sql-finance-stages](https://huggingface.co/datasets/AlbertSteenstrup/dualdb-sql-finance-stages)
and writes the full model.

1. **SQL.** Halo's offline self-distillation (`scripts/training/distillation/self_distill.py`) on 12 synthetic
   domains, with a LoRA adapter. The teacher pass sees a hint built from one of the base model's failed queries; the
   student does not. `competition_ft/uncloc/train_routed.py` scales each LoRA row's step by the root of the base
   model's measured uncertainty in that row, and the tenth of responses on which the teacher is least sure trains
   nothing. 294 steps.
2. **SQL repair.** The stage-1 model answers 3,000 questions on real schemas it never trained on. A failed answer is
   cut right before the first name SQLite rejects. The model writes 3 options there and finishes each 3 times. Options
   whose finishes run train, on the option's tokens only, weighted by how many run. 72 steps at a fifth of the stage-1
   learning rate.
3. **Finance.** The 1,200 TAT-QA train questions on which the base model is most uncertain. Each target is the
   stage-2 model's own right reply when it sees a hint with the answer and where its facts sit; the student does not
   see the hint. 27% of the
   rows are SQL questions answered by the stage-2 model. The stage-2 adapter is merged into the weights. Then
   2,785,280 random weight entries of the 238 attention and MLP matrices train from zero (LiT,
   `competition_ft/uncloc/lit.py`) and are added to the weights. That is as many as a rank-1 LoRA has. Stage 3 moves
   few weights, spread over every matrix, so that it changes less of what stages 1 and 2 learned. 276 steps.

## Result

On 312 held-out SQL questions in 6 domains not used in training, with up to 4 turns, dual-DB exact is **33.34%
for the base model and 83.44% for this model** (training seed 1001). On the TAT-QA test it scores 77.87
against 70.61. Every score is the mean of eval seeds 42, 123 and 456 at temperature 0.2, with vLLM 0.32.0 on one
B200 on Modal. The base model ran in its own job with the same image, items and harness. Numbers are rounded against
me.

| Measured point | Base | This model |
|---|---:|---:|
| SQL held-out (312) | 33.34 | 83.44 |
| SQL fresh_v1 / v2 / v3 / v4: 104 / 104 / 104 / 208 questions in new domains | 53.85 / 66.35 / 56.74 / 68.92 | 73.39 / 70.51 / 63.14 / 79.80 |
| SQL fresh_v5: 208 harder questions in 4 new domains | 48.72 | 36.05 |
| TAT-QA test (1,663) | 70.61 | 77.87 |
| FinQA test (1,147), never trained on | 71.81 | 74.60 |
| MATH-500 / GSM8K test (1,319) | 70.00 / 93.81 | 71.40 / 91.21 |
| MMLU-Pro (300) / IFBench prompt-strict (300) / BIRD Mini-Dev (500) | 63.45 / 22.00 / 13.27 | 61.00 / 25.66 / 13.20 |

`run.command` ran from a clean clone of commit `cce27cb1` on a Modal B200 with `MAX_STEPS=3`, 3 updates per
stage: it read the data, trained the three stages and wrote the model. A full retrain of this model was not run.

## How to reproduce

Train (one B200, about 64 minutes; the script reads the base model and the data from HuggingFace):

```bash
bash competition_ft/train_sql_finance.sh 1001 /tmp/sql-finance-s1001
```

Serve the model with the vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. `$MODEL` is
`AlbertSteenstrup/Ministral-3-8B-SQL-Finance`, or `/tmp/sql-finance-s1001/model` after your own run, or
`mistralai/Ministral-3-8B-Instruct-2512-BF16` for the base model:

```bash
vllm serve $MODEL --served-model-name sqlfin --host 127.0.0.1 --port 8000 --max-model-len 16384 --tensor-parallel-size 1 --gpu-memory-utilization 0.90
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

- Self-distillation where the same model, shown privileged context, is the teacher, from on-policy self-distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)). That paper trains on the model's own samples. I run Halo's offline form, `self_distill.py`, which trains on fixed responses. I add the hints, built from the model's own failed queries.
- The uncertainty estimator of [arXiv:2603.29466](https://arxiv.org/abs/2603.29466) and [arXiv:2605.07776](https://arxiv.org/abs/2605.07776): it picks the finance questions and sets the SQL row scales. Scaling each LoRA row's step by it is mine.
- The confidence gate of CARE-OPD ([arXiv:2611.34756](https://arxiv.org/abs/2611.34756)), unchanged.
- Option splicing and return-weighted training on the option's tokens, from SPLICE ([arXiv:2611.34777](https://arxiv.org/abs/2611.34777)). The cut at the first name SQLite rejects is mine.
- A fresh optimizer at each stage, from [Olmicro](https://allenai.org/papers/olmicro).
- Random sparse coordinate fine-tuning, LiT ([arXiv:2611.41224](https://arxiv.org/abs/2611.41224)): stage 3 trains its fixed random weight entries with its settings (AdamW at 1e-3, constant, no weight decay, clip 1.0). Running it on the merged stage-2 model with the stage's self-distillation loss is mine.
- SQaLe-2 ([trl-lab/SQaLe-2-text-to-SQL-Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) and `-Schemas`, MIT): prompts and schemas of stage 2 and of the SQL rehearsal.
- TAT-QA ([NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA), CC BY 4.0): train questions of stage 3, test questions to score. FinQA ([czyssrs/FinQA](https://github.com/czyssrs/FinQA), MIT): test questions to score only.

## Limits

- The finance stage costs SQL. The stage-2 model it trains from scored 85.58 on held-out, 45.35 on fresh_v5 and 82.05 on fresh_v2 in an earlier GPU cluster job with another vLLM build (competition_ft/artifacts/sql_finance/x063o-060-s1001, p1001). This model scores 83.44, 36.05 and 70.51.
- On fresh_v5 (208 harder SQL questions in 4 new domains) the model is below the base model: 36.05 against 48.72.
- It costs some general skill: GSM8K 91.21 against 93.81, MMLU-Pro 61.00 against 63.45. BIRD Mini-Dev does not move (13.20 against 13.27).
- Only training seed 1001 is measured. I did not measure how much the result varies by training seed.
- A full retrain of this model with run.command was not run, only a run with 3 updates per stage from a clean clone. GPU kernels are not deterministic, so a retrain gives a different model.
- The base model and this model were scored in separate jobs, with the same image, items and harness.
- The SQL domains are synthetic and written by one team. Questions in a domain come from 13 templates, so the held-out score measures new schemas and data, not new kinds of question.
- 6 of the 1,663 TAT-QA test questions share more than half of their table and text with a training question (TAT-QA's own split). No test question shares a document with training.
- Not measured on this model: BFCL, LiveCodeBench, GPQA Diamond and AIME.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AlbertSteenstrup, 2026-12-04
