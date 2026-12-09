"""Build the 044 math training files and the held-out eval file from the items, base rollouts and rehearsal answers.

Writes, in the SQL row format: `diag_math.jsonl` (one hint row per training item the base model does not solve 8/8),
`diag_math_rehearse.jsonl` (those rows, then GSM8K rows targeting the base model's own greedy answer at the SQL
share of 25.46%), `diag_math_rehearse_nohint.jsonl` (the same rows with every hint emptied), `heldout.jsonl` and
`build_summary.json` with the sha256 of each file. From the repo root:
    python3 competition_ft/generality/math/build_rows.py --data-dir competition_ft/data/generality/math
`--self-targets` (experiment 046) instead writes `diag_math_selftarget_rehearse.jsonl`: the strategy file with each hint
row's target replaced by the base model's own correct answer (`rollouts.jsonl`), or, for a row it never solved, by one
it wrote with the hint (`hinted_answers.jsonl`, modal_math.py `--mode hinted`), and `selftarget_summary.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.build_diag_opsd_data import DEFAULT_GENERAL_MAX_CHARS  # noqa: E402
from competition_ft.generality.math.check import FAILURE_PRIORITY, extract_answer, parse_number, score  # noqa: E402
from competition_ft.generality.math.hints import build_hint  # noqa: E402
from competition_ft.generality.math.items import SYSTEM_PROMPT, build_items, prompt_messages  # noqa: E402

REHEARSAL_SHARE = 0.2546
MIN_CONFIDENCE = 0.15
GSM8K = {
    "repo_id": "openai/gsm8k",
    "config": "main",
    "split": "train",
    "revision": "740312add88f781978c0658806c59bc2815b9866",
    "file": "main/train-00000-of-00001.parquet",
    "license": "MIT",
}
GSM8K_SAMPLE_SEED = 44
GSM8K_SAMPLE_SIZE = 320
# Equals `sdpg_hint_template` of the training config (a test checks it): the teacher branch's text after the user turn.
HINT_TEMPLATE = "\n[Diagnostic Reference]\n{solution}\nDo not mention this hint.\n"
HINTED_SEEDS = (101, 102, 103, 104)
HINT_MENTION_RE = re.compile(r"hint|diagnostic|reference|verified gold|failed solution|base model|pitfall", re.I)


def _row(item_id: str, question: str, target: str, answer: str, hint: str, confidence: float, **meta: Any) -> dict:
    return {
        "id": item_id,
        "messages": [*prompt_messages(question), {"role": "assistant", "content": target}],
        "answer": answer,
        "privileged_solution": hint,
        "confidence": confidence,
        **meta,
    }


def build_hint_rows(
    items: Sequence[Mapping[str, Any]], rollouts: Sequence[Mapping[str, Any]]
) -> tuple[list[dict], dict[str, Any]]:
    """One row per training item with a failed rollout; the hint uses the most informative failure, lowest seed first.

    Raises if an item has no rollouts or the items differ in rollout count.
    """
    by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rollout in rollouts:
        by_id[str(rollout["id"])].append(rollout)
    rows: list[dict] = []
    histogram: Counter[int] = Counter()
    categories: Counter[str] = Counter()
    chosen: Counter[str] = Counter()
    counts = {len(by_id.get(item["id"], [])) for item in items}
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"every training item needs the same nonzero number of rollouts, got counts {sorted(counts)}")
    per_item = counts.pop()
    for item in items:
        graded = [(score(item, r["text"]), r) for r in sorted(by_id[item["id"]], key=lambda r: int(r["seed"]))]
        n_pass, n_total = sum(res["correct"] for res, _ in graded), len(graded)
        histogram[n_pass] += 1
        categories.update(res["category"] for res, _ in graded)
        if n_pass == n_total:
            continue
        result, rollout = min(
            ((res, r) for res, r in graded if not res["correct"]),
            key=lambda pair: (FAILURE_PRIORITY[pair[0]["category"]], int(pair[1]["seed"])),
        )
        chosen[result["category"]] += 1
        rows.append(
            _row(
                item["id"],
                item["question"],
                item["solution"],
                item["answer"],
                build_hint(item, rollout["text"], result, (n_pass, n_total)),
                round(max(MIN_CONFIDENCE, 1 - n_pass / n_total), 4),
                pass_rate_base=n_pass / n_total,
                difficulty_bucket="frontier" if n_pass == 0 else "goldilocks",
                diagnosis_category=result["category"],
                domain=item["family"],
                difficulty=item["difficulty"],
                category=item["trap"],
            )
        )
    stats = {
        "training_items": len(items),
        "rollouts_per_item": per_item,
        "pass_histogram": {str(k): histogram.get(k, 0) for k in range(per_item + 1)},
        "dropped_solved_every_time": len(items) - len(rows),
        "hint_rows": len(rows),
        "rollout_categories": dict(categories.most_common()),
        "hint_failure_categories": dict(chosen.most_common()),
        "base_pass_at_1": round(sum(k * v for k, v in histogram.items()) / (len(items) * per_item), 4),
    }
    return rows, stats


def build_rehearsal_rows(
    answers: Sequence[Mapping[str, Any]], *, confidence: float, n: int
) -> tuple[list[dict], dict[str, int]]:
    """Keep answers that stopped normally, hold a number in an `<answer>` tag and fit the 9,000-char budget; take the
    first `n` in file order. Correctness is counted, not filtered on. Returns (rows, counts)."""
    counts = {"input": len(answers), "not_stop": 0, "no_answer": 0, "too_long": 0, "kept": 0, "taken_correct": 0}
    rows: list[dict] = []
    for rec in answers:
        text = str(rec.get("answer_text") or "").strip()
        raw = extract_answer(text)
        pred = None if raw is None else parse_number(raw)
        if rec.get("finish_reason") != "stop":
            counts["not_stop"] += 1
        elif pred is None:
            counts["no_answer"] += 1
        elif len(rec["question"]) + len(text) > DEFAULT_GENERAL_MAX_CHARS:
            counts["too_long"] += 1
        else:
            counts["kept"] += 1
            if len(rows) < n:
                counts["taken_correct"] += abs(pred - parse_number(str(rec["gold"]))) < 1e-6
                rows.append(
                    _row(
                        str(rec["id"]),
                        rec["question"],
                        text,
                        raw.strip(),
                        "",
                        confidence,
                        pass_rate_base=None,
                        difficulty_bucket="unscored",
                        diagnosis_category="none",
                        domain="rehearsal_gsm8k",
                        difficulty="unscored",
                        category="rehearsal_gsm8k",
                    )
                )
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} usable rehearsal answers, need {n}: {counts}")
    return rows, counts


def teacher_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """The row's prompt as Halo's teacher branch sees it: the hint appended to the last user turn, no target."""
    messages = [dict(m) for m in row["messages"] if m["role"] != "assistant"]
    messages[-1]["content"] += HINT_TEMPLATE.format(solution=row["privileged_solution"])
    return messages


def _usable(rec: Mapping[str, Any], item: Mapping[str, Any], question: str) -> str | None:
    """Why a sampled answer cannot be a target (`not_stop`, `wrong`, `too_long`), or None when it can."""
    text = str(rec["text"]).strip()
    if rec["finish_reason"] != "stop":
        return "not_stop"
    if not score(item, text)["correct"]:
        return "wrong"
    if len(question) + len(text) > DEFAULT_GENERAL_MAX_CHARS:
        return "too_long"
    return None


def build_self_target_rows(
    rows: Sequence[Mapping[str, Any]],
    answers: Sequence[Mapping[str, Any]],
    items: Sequence[Mapping[str, Any]],
    base_rollouts: Sequence[Mapping[str, Any]],
) -> tuple[list[dict], dict[str, Any]]:
    """Give each hint row the base model's own lowest-seed usable answer without the hint; for a row it never solved,
    the lowest-seed usable hinted answer that does not mention the hint; a row with neither keeps its gold target.
    Rows without a hint pass through. Returns (rows, stats), the stats holding target counts by source and lengths."""
    by_item = {item["id"]: item for item in items}
    hinted: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    own: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for source, recs in ((hinted, answers), (own, base_rollouts)):
        for rec in recs:
            source[str(rec["id"])].append(rec)
    out: list[dict] = []
    sources: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    lengths: list[int] = []
    for row in rows:
        if not row["privileged_solution"]:
            out.append(dict(row))
            continue
        item, question = by_item[row["id"]], row["messages"][-2]["content"]
        kept = next((str(r["text"]).strip() for r in sorted(own[row["id"]], key=lambda r: int(r["seed"]))
                     if _usable(r, item, question) is None), None)  # fmt: skip
        sources["own"] += kept is not None
        for rec in sorted(hinted[row["id"]], key=lambda r: int(r["seed"])) if kept is None else []:
            reason = _usable(rec, item, question) or ("mentions_hint" if HINT_MENTION_RE.search(rec["text"]) else None)
            if reason is None:
                kept = str(rec["text"]).strip()
                sources["hinted"] += 1
                break
            skipped[reason] += 1
        if kept is None:
            sources["gold"] += 1
            out.append(dict(row))
            continue
        lengths.append(len(kept))
        out.append({**row, "messages": [*row["messages"][:-1], {"role": "assistant", "content": kept}]})
    hint_ids = {row["id"] for row in rows if row["privileged_solution"]}
    own_correct = [len(str(r["text"]).strip()) for r in base_rollouts
                   if r["id"] in hint_ids and score(by_item[r["id"]], r["text"])["correct"]]  # fmt: skip
    stats = {
        "hint_rows": len(hint_ids),
        "targets_by_source": {k: sources.get(k, 0) for k in ("own", "hinted", "gold")},
        "skipped_hinted_answers": dict(skipped.most_common()),
        "median_chars_new_target": statistics.median(lengths) if lengths else None,
        "median_chars_gold": statistics.median(len(r["messages"][-1]["content"]) for r in rows if r["id"] in hint_ids),
        "median_chars_base_own_correct": statistics.median(own_correct) if own_correct else None,
    }
    return out, stats


def heldout_rows(items: Sequence[Mapping[str, Any]]) -> list[dict]:
    return [
        {
            "id": item["id"],
            "question": item["question"],
            "messages": prompt_messages(item["question"]),
            "answer": item["answer"],
            "decimals": item["decimals"],
            "intermediates": item["intermediates"],
            "solution": item["solution"],
            "domain": item["family"],
            "family": item["family"],
            "difficulty": item["difficulty"],
            "trap": item["trap"],
        }
        for item in items
    ]


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_all(rollouts: Path, rehearsal: Path, out_dir: Path) -> dict[str, Any]:
    """Write the four files and the summary into `out_dir`; returns the summary."""
    hint_rows, stats = build_hint_rows(build_items("train"), _read_jsonl(rollouts))
    confidence = round(sum(r["confidence"] for r in hint_rows) / len(hint_rows), 4)
    n_rehearsal = round(len(hint_rows) * REHEARSAL_SHARE / (1 - REHEARSAL_SHARE))
    rehearsal_rows, rehearsal_counts = build_rehearsal_rows(
        _read_jsonl(rehearsal), confidence=confidence, n=n_rehearsal
    )
    mix = hint_rows + rehearsal_rows
    files = {
        "diag_math.jsonl": _jsonl(hint_rows),
        "diag_math_rehearse.jsonl": _jsonl(mix),
        "diag_math_rehearse_nohint.jsonl": _jsonl([{**r, "privileged_solution": ""} for r in mix]),
        "heldout.jsonl": _jsonl(heldout_rows(build_items("heldout"))),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    summary = {
        **stats,
        "rehearsal_rows": len(rehearsal_rows),
        "total_rows": len(mix),
        "rehearsal_frac": round(len(rehearsal_rows) / len(mix), 4),
        "rehearsal_confidence": confidence,
        "rehearsal_answer_counts": rehearsal_counts,
        "rehearsal_source": {**GSM8K, "sample_seed": GSM8K_SAMPLE_SEED, "sample_size": GSM8K_SAMPLE_SIZE},
        "system_prompt": SYSTEM_PROMPT,
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (rollouts, rehearsal)},
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "rows": {name: data.count(b"\n") for name, data in files.items()},
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_self_targets(data_dir: Path) -> dict[str, Any]:
    """Write `diag_math_selftarget_rehearse.jsonl` and `selftarget_summary.json` into `data_dir`; returns the summary."""
    source = data_dir / "diag_math_rehearse.jsonl"
    answers = data_dir / "hinted_answers.jsonl"
    rows, stats = build_self_target_rows(
        _read_jsonl(source), _read_jsonl(answers), build_items("train"), _read_jsonl(data_dir / "rollouts.jsonl")
    )
    data = _jsonl(rows)
    (data_dir / "diag_math_selftarget_rehearse.jsonl").write_bytes(data)
    summary = {
        **stats,
        "total_rows": len(rows),
        "hinted_seeds": list(HINTED_SEEDS),
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, answers)},
        "sha256": {"diag_math_selftarget_rehearse.jsonl": hashlib.sha256(data).hexdigest()},
    }
    (data_dir / "selftarget_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="holds rollouts.jsonl and rehearsal_answers.jsonl"
    )
    parser.add_argument("--self-targets", action="store_true", help="046: build the self-target file instead")
    args = parser.parse_args(argv)
    if args.self_targets:
        print(json.dumps(build_self_targets(args.data_dir), indent=2))  # noqa: T201
        return 0
    summary = build_all(args.data_dir / "rollouts.jsonl", args.data_dir / "rehearsal_answers.jsonl", args.data_dir)
    print(json.dumps(summary, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
