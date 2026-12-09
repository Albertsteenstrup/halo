"""Build the 034 `rehearse` training file: the 586 Diag-OPSD rows, then SQaLe-2 rows whose target is the base model's
own greedy answer.

Rehearsal rows carry an empty `privileged_solution`. Halo then injects no hint (`privileged_hint` returns None for a
blank slot), so the teacher branch is the student prompt itself and the OPD term on these rows is a KL between the
same weights with and without LoRA dropout. The SFT term trains on the base answer; the reference KL holds the
student near the frozen base on the same tokens. Their `confidence` is the DualDB mean, so the train-split
normalizer, and with it each DualDB row's weight, stays as in 002.

Select the prompts (used by `competition_ft/modal/modal_rehearsal_answers.py`), then build the mix:

    python3 competition_ft/data_gen/build_rehearsal_mix.py \
        --diag-opsd competition_ft/data/diag_opsd.jsonl --base-answers competition_ft/data/rehearsal/base_answers.jsonl \
        --out competition_ft/data/diag_opsd_rehearse.jsonl

The 12-domain file keeps the same rehearsal share (399 of 1,567 rows). It needs a second batch of 240 prompts
(`select_rehearsal_prompts_b2`, launcher `--mode sql2`), and takes answers from batch 1, then batch 2:

    python3 competition_ft/data_gen/build_rehearsal_mix.py --diag-opsd competition_ft/data/diag_opsd_12dom.jsonl \
        --base-answers competition_ft/data/rehearsal/base_answers.jsonl competition_ft/data/rehearsal/base_answers_b2.jsonl \
        --n 399 --out competition_ft/data/diag_opsd_12dom_rehearse.jsonl

Arm `rehearse-v2` appends, after those 786 rows, 70 tool-calling and 70 general-chat rows from
`data_v1/adapter_edit/ref_prompts.jsonl`, each targeting the base model's own greedy answer (`--v2-answers`):

    python3 halo-private/competition_ft/data_gen/build_rehearsal_mix.py \
        --v2-answers data_v1/rehearsal/base_answers_v2.jsonl \
        --out data_v1/diag_opsd_rehearse_v2.jsonl --summary-out data_v1/rehearsal/rehearse_v2_summary.json

A tool row keeps its `tools` list (as in `data_v1/native_tools_v2/train_tools_v2.jsonl`) and an assistant turn with
OpenAI-style `tool_calls`; training must then pass `--tools_field=tools`, or the template renders no tool list.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

_COMPETITION_FT = Path(__file__).resolve().parents[1]
if str(_COMPETITION_FT.parent) not in sys.path:
    sys.path.insert(0, str(_COMPETITION_FT.parent))

from competition_ft.build_diag_opsd_data import (  # noqa: E402
    DEFAULT_GENERAL_MAX_CHARS,
    SYSTEM_PROMPT_SINGLE,
    extract_gold_sql,
    extract_row_id,
    extract_user_prompt,
)

SELECT_N = 240
SELECT_SEED = 42
B2_SELECT_SEED = 43
REHEARSAL_N = 200
_FINAL_SQL_BLOCK_RE = re.compile(r"<final_sql>(.*?)</final_sql>", re.DOTALL)

V2_SELECT_SEED = 42
V2_SELECT_TOOLS = 120
V2_SELECT_PER_KIND = 24
V2_N_PER_GROUP = 70
V2_GENERAL_KINDS = ("chat", "code", "if", "math", "sci")
V2_FINISH_REASONS = ("stop", "tool_calls")
# Same pattern as competition_ft.adapter_edit.SQL_PATTERN, which filtered the reference prompts (that module needs
# torch, so it is not imported here).
SQL_PATTERN = re.compile(r"sql|dualdb|\bselect\b[\s\S]*\bfrom\b", re.IGNORECASE)


def select_rehearsal_prompts(
    sqale_rows: Sequence[Mapping[str, Any]], n: int = SELECT_N, seed: int = SELECT_SEED
) -> List[Dict[str, Any]]:
    """Sample `n` prompts with 009's pool filter (prompt + 2 x gold SQL <= 9,000 chars) and 009's chat format."""
    pool = [
        idx
        for idx, row in enumerate(sqale_rows)
        if len(extract_user_prompt(row)) + 2 * len(extract_gold_sql(row)) <= DEFAULT_GENERAL_MAX_CHARS
    ]
    picked = random.Random(seed).sample(pool, n)
    return [
        {
            "id": extract_row_id(sqale_rows[idx], idx),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
                {"role": "user", "content": extract_user_prompt(sqale_rows[idx])},
            ],
        }
        for idx in picked
    ]


def select_rehearsal_prompts_b2(sqale_rows: Sequence[Mapping[str, Any]], n: int = SELECT_N) -> List[Dict[str, Any]]:
    """The second batch: a seed-43 sample of the same pool with batch 1's prompts left out, first `n` in order."""
    used = {p["id"] for p in select_rehearsal_prompts(sqale_rows)}
    picked = select_rehearsal_prompts(sqale_rows, n=2 * n, seed=B2_SELECT_SEED)
    return [p for p in picked if p["id"] not in used][:n]


def final_sql_block(text: str) -> str | None:
    """The last non-empty `<final_sql>` block, or None. No fenced-SQL fallback: the tag itself is the check."""
    blocks = [b.strip() for b in _FINAL_SQL_BLOCK_RE.findall(text or "")]
    blocks = [b for b in blocks if b]
    return blocks[-1] if blocks else None


def build_rehearsal_rows(
    base_answers: Sequence[Mapping[str, Any]], *, confidence: float, n: int = REHEARSAL_N
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep answers that stopped normally, hold a `<final_sql>` block and fit 009's 9,000-char budget; take the
    first `n` in file order. Correctness is not checked. Returns (rows, counts)."""
    counts = {"input": len(base_answers), "not_stop": 0, "no_final_sql": 0, "too_long": 0, "kept": 0}
    rows: List[Dict[str, Any]] = []
    for rec in base_answers:
        text = str(rec.get("answer_text") or "").strip()
        if rec.get("finish_reason") != "stop":
            counts["not_stop"] += 1
            continue
        sql = final_sql_block(text)
        if sql is None:
            counts["no_final_sql"] += 1
            continue
        system, user = rec["messages"][0], rec["messages"][1]
        if len(user["content"]) + len(text) > DEFAULT_GENERAL_MAX_CHARS:
            counts["too_long"] += 1
            continue
        counts["kept"] += 1
        if len(rows) < n:
            rows.append(
                {
                    "id": str(rec["id"]),
                    "messages": [
                        {"role": "system", "content": system["content"]},
                        {"role": "user", "content": user["content"]},
                        {"role": "assistant", "content": text},
                    ],
                    "answer": sql,
                    "privileged_solution": "",
                    "confidence": confidence,
                    "pass_rate_base": None,
                    "difficulty_bucket": "unscored",
                    "diagnosis_category": "none",
                    "domain": "rehearsal_sql",
                    "difficulty": "hard",
                    "category": "rehearsal_sql",
                }
            )
    if len(rows) < n:
        raise ValueError(f"Only {len(rows)} usable base answers, need {n}: {counts}")
    return rows, counts


def prompt_kind(row: Mapping[str, Any]) -> str:
    """`tools` for a prompt with tool definitions, else the reasoning domain in its id (`hybspec_<kind>_...`)."""
    return "tools" if row.get("tools") else str(row["id"]).split("_")[1]


def select_v2_prompts(
    ref_rows: Sequence[Mapping[str, Any]],
    n_tools: int = V2_SELECT_TOOLS,
    n_per_kind: int = V2_SELECT_PER_KIND,
    seed: int = V2_SELECT_SEED,
) -> List[Dict[str, Any]]:
    """`n_tools` tool prompts, then `n_per_kind` prompts of each general kind in shuffled order, so that the first
    rows kept spread over all five kinds."""
    by_kind: Dict[str, List[Mapping[str, Any]]] = {}
    for row in ref_rows:
        by_kind.setdefault(prompt_kind(row), []).append(row)
    if set(by_kind) != {"tools", *V2_GENERAL_KINDS}:
        raise ValueError(f"Unexpected prompt kinds {sorted(by_kind)}")
    rng = random.Random(seed)
    tools = rng.sample(by_kind["tools"], n_tools)
    general = [row for kind in V2_GENERAL_KINDS for row in rng.sample(by_kind[kind], n_per_kind)]
    rng.shuffle(general)
    picked = []
    for row in tools + general:
        prompt = {"id": row["id"], "kind": prompt_kind(row), "messages": row["messages"]}
        if row.get("tools"):
            prompt["tools"] = row["tools"]
        picked.append(prompt)
    return picked


def _tool_call(call: Mapping[str, Any]) -> Dict[str, Any]:
    """An OpenAI-style call with only the keys the chat template reads, so every call has the same Arrow shape."""
    function = call["function"]
    arguments = function["arguments"]
    return {
        "id": str(call.get("id") or ""),
        "type": "function",
        "function": {
            "name": function["name"],
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
        },
    }


def build_v2_rows(
    base_answers: Sequence[Mapping[str, Any]], *, confidence: float, n_per_group: int = V2_N_PER_GROUP
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Keep answers that ended with `stop` or `tool_calls`, are not empty, hold no SQL and fit the 9,000-char budget
    (all message text, tool calls and tool definitions). A tool prompt keeps a plain-text answer too. Take the first
    `n_per_group` tool rows, then the first `n_per_group` general rows, in file order. Returns (rows, counts)."""
    counts: Dict[str, Any] = {"input": len(base_answers), "not_stop": 0, "empty": 0, "has_sql": 0, "too_long": 0}
    kept: Dict[str, List[Dict[str, Any]]] = {"tools": [], "general": []}
    for rec in base_answers:
        if rec.get("finish_reason") not in V2_FINISH_REASONS:
            counts["not_stop"] += 1
            continue
        text = str(rec.get("answer_text") or "").strip()
        calls = [_tool_call(c) for c in rec.get("tool_calls") or []]
        if not text and not calls:
            counts["empty"] += 1
            continue
        if SQL_PATTERN.search(text + json.dumps(calls, ensure_ascii=False)):
            counts["has_sql"] += 1
            continue
        assistant: Dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            assistant["tool_calls"] = calls
        messages = [{"role": m["role"], "content": m["content"]} for m in rec["messages"]] + [assistant]
        size = sum(len(m["content"]) for m in messages)
        size += len(json.dumps(calls, ensure_ascii=False)) if calls else 0
        size += len(json.dumps(rec["tools"], ensure_ascii=False)) if rec.get("tools") else 0
        if size > DEFAULT_GENERAL_MAX_CHARS:
            counts["too_long"] += 1
            continue
        kind = str(rec["kind"])
        row: Dict[str, Any] = {
            "id": str(rec["id"]),
            "messages": messages,
            "answer": "",
            "privileged_solution": "",
            "confidence": confidence,
            "pass_rate_base": None,
            "difficulty_bucket": "unscored",
            "diagnosis_category": "none",
            "domain": f"rehearsal_{kind}",
            "difficulty": "hard",
            "category": "rehearsal_tools" if kind == "tools" else "rehearsal_general",
        }
        if rec.get("tools"):
            row["tools"] = rec["tools"]
        kept["tools" if kind == "tools" else "general"].append(row)
    for group, group_rows in kept.items():
        if len(group_rows) < n_per_group:
            raise ValueError(f"Only {len(group_rows)} usable {group} base answers, need {n_per_group}: {counts}")
    rows = kept["tools"][:n_per_group] + kept["general"][:n_per_group]
    kinds: Dict[str, Dict[str, int]] = {}
    for group, group_rows in kept.items():
        for i, row in enumerate(group_rows):
            entry = kinds.setdefault(row["domain"].removeprefix("rehearsal_"), {"kept": 0, "taken": 0})
            entry["kept"] += 1
            entry["taken"] += i < n_per_group
    counts["kept_by_kind"] = dict(sorted(kinds.items()))
    counts["tool_rows_with_tool_call"] = sum("tool_calls" in r["messages"][-1] for r in rows if r.get("tools"))
    return rows, counts


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_mix(
    diag_opsd: Path,
    base_answers: Path | Sequence[Path],
    out: Path,
    n: int = REHEARSAL_N,
    v2_answers: Path | None = None,
) -> Dict[str, Any]:
    """Write the DualDB file's bytes unchanged, then the SQL rehearsal rows, then (with `v2_answers`) the tool and
    general rehearsal rows. Returns the summary."""
    head = diag_opsd.read_bytes()
    if not head.endswith(b"\n"):
        head += b"\n"
    dualdb = [json.loads(line) for line in head.decode("utf-8").splitlines() if line.strip()]
    confidence = round(sum(float(r["confidence"]) for r in dualdb) / len(dualdb), 4)
    answer_files = [base_answers] if isinstance(base_answers, Path) else list(base_answers)
    answers = [rec for path in answer_files for rec in _read_jsonl(path)]
    rows, counts = build_rehearsal_rows(answers, confidence=confidence, n=n)
    summary: Dict[str, Any] = {"dualdb_rows": len(dualdb), "sql_rehearsal_rows": len(rows)}
    if v2_answers is not None:
        v2_rows, v2_counts = build_v2_rows(_read_jsonl(v2_answers), confidence=confidence)
        rows += v2_rows
        summary["v2_rehearsal_rows"] = len(v2_rows)
        summary["v2_answer_counts"] = v2_counts
    tail = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(head + tail)
    return {
        **summary,
        "rehearsal_rows": len(rows),
        "total_rows": len(dualdb) + len(rows),
        "rehearsal_frac": round(len(rows) / (len(dualdb) + len(rows)), 4),
        "rehearsal_confidence": confidence,
        "base_answer_counts": counts,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--diag-opsd", type=Path, default=Path("competition_ft/data/diag_opsd.jsonl"))
    parser.add_argument("--base-answers", type=Path, nargs="+",
                        default=[Path("competition_ft/data/rehearsal/base_answers.jsonl")],
                        help="base answers to the SQL prompts, read in the order given")
    parser.add_argument("--out", type=Path, default=Path("competition_ft/data/diag_opsd_rehearse.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument("--n", type=int, default=REHEARSAL_N)
    parser.add_argument("--v2-answers", type=Path, default=None, help="base answers to the rehearse-v2 prompts")
    args = parser.parse_args(argv)
    summary = build_mix(args.diag_opsd, args.base_answers, args.out, n=args.n, v2_answers=args.v2_answers)
    text = json.dumps(summary, indent=2)
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
