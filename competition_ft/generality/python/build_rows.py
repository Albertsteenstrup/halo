"""Build the 044 Python training files from the items, the base rollouts and the MBPP rehearsal answers.

Writes, in `--data-dir`: `diag_python.jsonl` (one hint row per training item the base model failed at least once),
`diag_python_rehearse.jsonl` (those rows, then rehearsal rows at the SQL share), `diag_python_rehearse_nohint.jsonl`
(the same rows with every hint emptied), `heldout.jsonl` (the eval items) and `summary.json` with each sha256.
Rows use the SQL rows' keys, so the files concatenate with the SQL training file.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from competition_ft.build_diag_opsd_data import (
    DEFAULT_GENERAL_MAX_CHARS,
    classify_difficulty_bucket,
    compute_diag_confidence,
)
from competition_ft.generality.python.check import extract_code
from competition_ft.generality.python.hints import build_hint
from competition_ft.generality.python.items import SYSTEM_PROMPT, build_items, write_jsonl

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[4] / "data_v1" / "generality" / "python"
ROLLOUTS_PER_ITEM = 8
REHEARSAL_SHARE = 0.2546  # 399 of 1,567 rows in the submitted SQL file
# Most informative first: a concrete wrong value beats an exception, a hang, a parse error or a missing block.
FAILURE_PRIORITY = {"wrong_output": 0, "exception": 1, "timeout": 2, "syntax_error": 3, "no_code": 4}
# Rehearsal prompts that decontamination.py flags against an eval set; build_all skips them.
DECONTAM_EXCLUDED_REHEARSAL = {
    "mbpp_889": "prompt 13-gram with livecodebench lcb_abc380_d: the counting run '1 2 3 ... 16' in its test lists",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _messages(user: str, assistant: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


def build_hint_rows(
    items: Sequence[dict[str, Any]], rollouts: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per item with at least one failed rollout; the hint comes from the most informative failure."""
    by_id = {r["id"]: r for r in rollouts}
    rows: list[dict[str, Any]] = []
    histogram: Counter[int] = Counter()
    all_failures: Counter[str] = Counter()
    chosen: Counter[str] = Counter()
    for item in items:
        rollout = by_id[item["id"]]
        results = rollout["results"]
        if len(results) != ROLLOUTS_PER_ITEM:
            raise ValueError(f"{item['id']}: {len(results)} rollouts, expected {ROLLOUTS_PER_ITEM}")
        n_pass = sum(r["passed_all"] for r in results)
        histogram[n_pass] += 1
        failed = [i for i, r in enumerate(results) if not r["passed_all"]]
        all_failures.update(results[i]["category"] for i in failed)
        if not failed:
            continue
        pick = min(failed, key=lambda i: (FAILURE_PRIORITY[results[i]["category"]], i))
        chosen[results[pick]["category"]] += 1
        pass_rate = n_pass / len(results)
        rows.append(
            {
                "id": item["id"],
                "messages": _messages(item["prompt"], f"```python\n{item['solution']}\n```"),
                "answer": item["solution"],
                "privileged_solution": build_hint(
                    item, rollout["completions"][pick]["text"], results[pick], (n_pass, len(results))
                ),
                "confidence": compute_diag_confidence(pass_rate),
                "pass_rate_base": pass_rate,
                "difficulty_bucket": classify_difficulty_bucket(n_pass, len(results)),
                "diagnosis_category": results[pick]["category"],
                "domain": "python",
                "difficulty": item["difficulty"],
                "category": item["family"],
            }
        )
    stats = {
        "train_items": len(items),
        "pass_count_histogram": {str(k): histogram[k] for k in range(ROLLOUTS_PER_ITEM + 1)},
        "base_pass_at_1": round(sum(k * v for k, v in histogram.items()) / (ROLLOUTS_PER_ITEM * len(items)), 4),
        "dropped_solved_8_of_8": histogram[ROLLOUTS_PER_ITEM],
        "hint_rows": len(rows),
        "hint_rows_by_family": dict(sorted(Counter(r["category"] for r in rows).items())),
        "failed_rollout_categories": dict(all_failures.most_common()),
        "chosen_hint_categories": dict(chosen.most_common()),
    }
    return rows, stats


def rehearsal_count(n_hint: int) -> int:
    return round(n_hint * REHEARSAL_SHARE / (1 - REHEARSAL_SHARE))


def build_rehearsal_rows(
    answers: Sequence[dict[str, Any]], *, n: int, confidence: float
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep answers that are not decontamination-excluded, stopped normally, hold a ```python block and fit 9,000
    chars; take the first `n` in file order. Correctness is not checked."""
    counts = {"input": len(answers), "decontam_excluded": 0, "not_stop": 0, "no_code": 0, "too_long": 0, "kept": 0}
    rows: list[dict[str, Any]] = []
    for rec in answers:
        text = str(rec.get("answer_text") or "").strip()
        if rec["id"] in DECONTAM_EXCLUDED_REHEARSAL:
            counts["decontam_excluded"] += 1
            continue
        if rec.get("finish_reason") != "stop":
            counts["not_stop"] += 1
            continue
        code = extract_code(text)
        if code is None:
            counts["no_code"] += 1
            continue
        user = rec["messages"][1]["content"]
        if len(user) + len(text) > DEFAULT_GENERAL_MAX_CHARS:
            counts["too_long"] += 1
            continue
        counts["kept"] += 1
        if len(rows) < n:
            rows.append(
                {
                    "id": str(rec["id"]),
                    "messages": _messages(user, text),
                    "answer": code,
                    "privileged_solution": "",
                    "confidence": confidence,
                    "pass_rate_base": None,
                    "difficulty_bucket": "unscored",
                    "diagnosis_category": "none",
                    "domain": "rehearsal_python",
                    "difficulty": "rehearsal",
                    "category": "rehearsal_mbpp",
                }
            )
    if len(rows) < n:
        raise ValueError(f"Only {len(rows)} usable rehearsal answers, need {n}: {counts}")
    return rows, counts


def build_all(data_dir: Path) -> dict[str, Any]:
    items = build_items("train")
    stored = _read_jsonl(data_dir / "train_items.jsonl")
    if stored != json.loads(json.dumps(items)):
        raise ValueError("train_items.jsonl differs from the generator; rerun items.py before building rows")
    hint_rows, stats = build_hint_rows(items, _read_jsonl(data_dir / "rollouts.jsonl"))
    confidence = round(sum(r["confidence"] for r in hint_rows) / len(hint_rows), 4)
    n_rehearsal = rehearsal_count(len(hint_rows))
    rehearsal_rows, answer_counts = build_rehearsal_rows(
        _read_jsonl(data_dir / "rehearsal_answers.jsonl"), n=n_rehearsal, confidence=confidence
    )
    mixed = hint_rows + rehearsal_rows
    nohint = [{**r, "privileged_solution": ""} for r in mixed]
    sha = {
        "diag_python.jsonl": write_jsonl(data_dir / "diag_python.jsonl", hint_rows),
        "diag_python_rehearse.jsonl": write_jsonl(data_dir / "diag_python_rehearse.jsonl", mixed),
        "diag_python_rehearse_nohint.jsonl": write_jsonl(data_dir / "diag_python_rehearse_nohint.jsonl", nohint),
        "heldout.jsonl": write_jsonl(data_dir / "heldout.jsonl", build_items("heldout")),
    }
    summary = {
        **stats,
        "rehearsal_rows": len(rehearsal_rows),
        "total_rows": len(mixed),
        "rehearsal_frac": round(len(rehearsal_rows) / len(mixed), 4),
        "rehearsal_confidence": confidence,
        "rehearsal_answer_counts": answer_counts,
        "rehearsal_decontam_excluded": DECONTAM_EXCLUDED_REHEARSAL,
        "rehearsal_source": json.loads((data_dir / "rehearsal_meta.json").read_text(encoding="utf-8")),
        "sha256": sha,
    }
    (data_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(build_all(args.data_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
