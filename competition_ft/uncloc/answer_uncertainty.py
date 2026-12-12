"""Measure the base model's epistemic uncertainty (U_E) at the answer of each sampled reply (experiment 061).

    python -m competition_ft.uncloc.answer_uncertainty --items pool.jsonl --replies replies.json --out ue.jsonl
For each reply of an eval_public.py run, the token where the value of its last `<answer>` tag starts (the last token
of the reply when it has no tag) is scored on its prefix: U_E is the squared norm of the gradient of p(token) over
every text parameter, the uncertainty paper's estimator as localize.token_pass computes it. Writes one line per reply
(id, ue, p, prefix length, whether the answer was right) and resumes after the lines already written.
With `--rows-ids ROWS.jsonl` it measures instead, at the wrong replies to the questions of ROWS, the mean squared
gradient of p(token) on each output row of every LoRA-able matrix, and writes it to OUT (npz) as the row file of
localize.py, which train_routed.py reads as ROWS_NPZ (experiment 063).
"""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from competition_ft.uncloc import matrices
from competition_ft.uncloc.artifacts import LOG_FORMAT
from competition_ft.uncloc.localize import text_parameters
from competition_ft.uncloc.rows import ROW_SCORE
from competition_ft.uncloc.token_stats import BASE_MODEL, load_model, next_token_logprobs, prompt_ids

logger = logging.getLogger(__name__)

ANSWER_TAG = "<answer>"


def answer_token(tokenizer: Any, reply: str) -> tuple[list[int], int]:
    """The reply's token ids and the index of the token where the value of its last answer tag starts."""
    encoded = tokenizer(reply, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), encoded["offset_mapping"]
    tag = reply.rfind(ANSWER_TAG)
    if tag < 0:
        return ids, len(ids) - 1
    start = tag + len(ANSWER_TAG)
    while start < len(reply) and reply[start].isspace():
        start += 1
    index = next((i for i, (_, end) in enumerate(offsets) if end > start), len(ids) - 1)
    return ids, index


def epistemic(model: torch.nn.Module, parameters: Sequence[torch.Tensor], prefix: list[int], token: int) -> dict:
    """p(token) after `prefix` and the squared norm of its gradient over `parameters`."""
    logp, _ = next_token_logprobs(model, prefix, 1)
    probability = logp[0, token].exp()
    grads = torch.autograd.grad(probability, parameters)
    ue = sum(grad.float().square().sum(dtype=torch.float64) for grad in grads)
    return {"ue": float(ue), "p": float(probability)}


def wrong_answer_rows(
    model: torch.nn.Module, tokenizer: Any, items: dict[str, dict], records: Sequence[dict]
) -> tuple[dict[str, np.ndarray], int]:
    """Per output row of every LoRA-able matrix, under `<matrix>/ROW_SCORE`: the mean over `records` of the squared
    gradient of p(answer token), summed over the row. Returns the rows and the number of replies measured."""
    lora = [
        (name.removesuffix(".weight"), parameter)
        for name, parameter in text_parameters(model)
        if matrices.lora_matrix(name.removesuffix(".weight"))
    ]
    for _, parameter in lora:
        parameter.requires_grad_(True)
    sums = [torch.zeros(parameter.shape[0], dtype=torch.float64, device=parameter.device) for _, parameter in lora]
    for number, record in enumerate(records, 1):
        reply_ids, index = answer_token(tokenizer, record["text"])
        prefix = prompt_ids(tokenizer, items[record["id"]]["messages"]) + reply_ids[:index]
        logp, _ = next_token_logprobs(model, prefix, 1)
        grads = torch.autograd.grad(logp[0, reply_ids[index]].exp(), [parameter for _, parameter in lora])
        for total, grad in zip(sums, grads, strict=True):
            total += grad.float().square().sum(1, dtype=torch.float64)
        if number % 100 == 0:
            logger.info("%d of %d wrong replies", number, len(records))
    if not records:
        raise ValueError("no wrong reply to measure: the rows' questions have no wrong reply in the replies file")
    rows = {
        f"{name}/{ROW_SCORE}": (total / len(records)).cpu().numpy()
        for (name, _), total in zip(lora, sums, strict=True)
    }
    return rows, len(records)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", type=Path, required=True, help="the items the replies answer (jsonl)")
    parser.add_argument("--replies", type=Path, required=True, help="an eval_public.py output file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows-ids", type=Path, help="row mode: the training rows (jsonl) whose questions count")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    items = {row["id"]: row for row in map(json.loads, args.items.read_text().splitlines()) if row}
    records = json.loads(args.replies.read_text())["records"]
    if args.rows_ids is not None:
        ids = {json.loads(line)["id"] for line in args.rows_ids.read_text().splitlines() if line.strip()}
        wrong = [r for r in records if r["id"] in ids and not r["correct"] and r["text"].strip()]
        model, tokenizer = load_model(args.model, args.device)
        rows, measured = wrong_answer_rows(model, tokenizer, items, wrong)
        np.savez_compressed(args.out, **rows)
        logger.info("%d matrices from %d wrong replies to %d rows' questions", len(rows), measured, len(ids))
        return 0
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.read_text().splitlines() if line.strip()}
    model, tokenizer = load_model(args.model, args.device)
    parameters = [parameter for _, parameter in text_parameters(model)]
    for parameter in parameters:
        parameter.requires_grad_(True)
    started = time.monotonic()
    with args.out.open("a", encoding="utf-8") as handle:
        for number, record in enumerate(records, 1):
            if record["id"] in done or not record["text"].strip():
                continue
            reply_ids, index = answer_token(tokenizer, record["text"])
            prefix = prompt_ids(tokenizer, items[record["id"]]["messages"]) + reply_ids[:index]
            values = epistemic(model, parameters, prefix, reply_ids[index])
            line = {"id": record["id"], **values, "prefix_tokens": len(prefix), "correct": record["correct"]}
            handle.write(json.dumps(line) + "\n")
            handle.flush()
            if number % 200 == 0:
                logger.info("%d of %d replies, %.0f s", number, len(records), time.monotonic() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
