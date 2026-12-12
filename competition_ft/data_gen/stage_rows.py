"""The rows of a finance stage (experiment 063): finance targets and SQL rehearsal, both written by the model the stage
starts from, served by vLLM.

`targets`: each finance row's question, with its hint injected as Halo injects it for the teacher, answered greedily;
a reply becomes the row's target when the finance checker scores it right and it does not name the hint. The student
prompt keeps no hint. Rows with no such reply are dropped.
`answers`: the 399 SQaLe-2 prompts of 036's rehearsal, answered greedily.
`mix`: the finance rows, then the rehearsal answers 036's filter keeps (`build_rehearsal_mix.build_rehearsal_rows`:
stopped, holds `<final_sql>`, fits 9,000 characters; correctness is not checked), with an empty hint and the mean
confidence of the finance rows.

    python competition_ft/data_gen/stage_rows.py targets --rows ROWS.jsonl --items POOL.jsonl --config CONFIG.yaml \
        --base-url URL --model NAME --out TARGETS.jsonl
    python competition_ft/data_gen/stage_rows.py answers --prompts PROMPTS.jsonl --base-url URL --model NAME \
        --out ANSWERS.jsonl
    python competition_ft/data_gen/stage_rows.py mix --rows TARGETS.jsonl --answers ANSWERS.jsonl --out STAGE.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_COMPETITION_FT = Path(__file__).resolve().parents[1]
if str(_COMPETITION_FT.parent) not in sys.path:
    sys.path.insert(0, str(_COMPETITION_FT.parent))

from competition_ft.data_gen.build_rehearsal_mix import build_rehearsal_rows  # noqa: E402
from competition_ft.generality.finance import check as finance_check  # noqa: E402
from halo.data.collators.self_distill import inject_privileged_hint, privileged_hint  # noqa: E402

KEYS = ("id", "messages", "answer", "privileged_solution", "confidence", "domain", "category")
MIN_KEPT = 0.9
RETRIES = 3
HINT_WORDS = ("hint", "diagnostic reference", "reference answer")


def answer(prompt: Mapping[str, Any], base_url: str, model: str, max_tokens: int) -> dict[str, Any]:
    """The greedy chat answer of `model` to the prompt's messages, with its finish reason."""
    payload = {"model": model, "messages": prompt["messages"], "temperature": 0.0, "max_tokens": max_tokens}
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(RETRIES):
        try:
            choice = json.loads(opener.open(request, timeout=900).read())["choices"][0]
            break
        except OSError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(5)
    return {
        "id": prompt["id"],
        "messages": prompt["messages"],
        "answer_text": choice["message"]["content"],
        "finish_reason": choice["finish_reason"],
    }


def teacher_prompt(row: Mapping[str, Any], template: str) -> dict[str, Any]:
    """The row's system and user messages with its hint injected as Halo injects it for the teacher term."""
    hint = privileged_hint(template, solution=row["privileged_solution"])
    if hint is None:
        raise ValueError(f"row {row['id']} has no hint")
    return {"id": row["id"], "messages": inject_privileged_hint(row["messages"][:2], hint)}


def target_verdict(item: Mapping[str, Any], reply: Mapping[str, Any]) -> str:
    """`kept` when the reply stopped, the finance checker scores it right and it does not name the hint; else why not."""
    if reply["finish_reason"] != "stop":
        return "not_stop"
    if not finance_check.score(item, reply["answer_text"])["correct"]:
        return "wrong"
    if any(word in reply["answer_text"].lower() for word in HINT_WORDS):
        return "names_hint"
    return "kept"


def targets(
    rows: Sequence[Mapping[str, Any]], items: Mapping[str, Mapping[str, Any]], replies: Sequence[Mapping[str, Any]]
) -> tuple[list[dict], dict[str, Any]]:
    """The rows whose teacher reply is kept, each with that reply as its target after the student prompt."""
    kept, verdicts = [], Counter()
    for row, reply in zip(rows, replies, strict=True):
        verdict = target_verdict(items[row["id"]], reply)
        verdicts[(verdict, row["category"])] += 1
        if verdict == "kept":
            target = {"role": "assistant", "content": reply["answer_text"]}
            kept.append({**row, "messages": [*row["messages"][:2], target]})
    summary = {f"{verdict}/{category}": count for (verdict, category), count in sorted(verdicts.items())}
    return kept, {"rows": len(rows), "kept": len(kept), **summary}


def mix(rows: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]]) -> tuple[list[dict], dict[str, Any]]:
    """The finance rows, then the rehearsal rows 036's filter keeps, each with the fields of `KEYS` only (the two kinds
    of row hold different extra fields, and one data file needs one set). Raises when the filter keeps less than
    `MIN_KEPT` of the answers, which would move the rehearsal share away from 036's."""
    confidence = statistics.fmean(float(row["confidence"]) for row in rows)
    _, counts = build_rehearsal_rows(answers, confidence=confidence, n=0)
    if counts["kept"] < MIN_KEPT * len(answers):
        raise ValueError(f"036's filter keeps {counts['kept']} of {len(answers)} rehearsal answers: {counts}")
    rehearsal, _ = build_rehearsal_rows(answers, confidence=confidence, n=counts["kept"])
    stage = [{key: row[key] for key in KEYS} for row in [*rows, *rehearsal]]
    summary = {
        **counts,
        "finance_rows": len(rows),
        "rehearsal_rows": len(rehearsal),
        "rehearsal_share": round(len(rehearsal) / len(stage), 4),
        "rehearsal_confidence": round(confidence, 4),
    }
    return stage, summary


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("targets", "answers", "mix"))
    parser.add_argument("--prompts", type=Path, help="answers: prompts with an id and system and user messages")
    parser.add_argument("--items", type=Path, help="targets: the finance items of the rows' questions (the pool)")
    parser.add_argument("--config", type=Path, help="targets: the training config, which holds the hint template")
    parser.add_argument("--base-url", help="the OpenAI-compatible server, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--model", help="the served model or adapter name")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--rows", type=Path, help="targets, mix: the finance rows")
    parser.add_argument("--answers", type=Path, help="mix: the output of `answers`")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "targets":
        rows = _jsonl(args.rows)
        items = {item["id"]: item for item in _jsonl(args.items)}
        template = yaml.safe_load(args.config.read_text())["sdpg_hint_template"]
        prompts = [teacher_prompt(row, template) for row in rows]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            replies = list(pool.map(lambda p: answer(p, args.base_url, args.model, args.max_tokens), prompts))
        kept, summary = targets(rows, items, replies)
        _write_jsonl(kept, args.out)
        sys.stdout.write(json.dumps(summary) + "\n")
    elif args.step == "answers":
        prompts = _jsonl(args.prompts)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            answers = list(pool.map(lambda p: answer(p, args.base_url, args.model, args.max_tokens), prompts))
        _write_jsonl(answers, args.out)
        stopped = sum(a["finish_reason"] == "stop" for a in answers)
        sys.stdout.write(json.dumps({"answers": len(answers), "stopped": stopped}) + "\n")
    else:
        stage, summary = mix(_jsonl(args.rows), _jsonl(args.answers))
        _write_jsonl(stage, args.out)
        sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
