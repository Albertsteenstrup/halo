"""Stdlib-only Diagnostic On-Policy Self-Distillation (Diag-OPSD) dataset builder.

Combines verified DualDB-SQL training items with K-rollout base-model trajectories
(from `competition_ft/eval_vllm.py --save_trajectories`) to produce:
  1. `--diag-opsd-out`: Halo `self_distill.py` JSONL (`messages`, `answer`,
     `privileged_solution`, `confidence`) where the privileged teacher sees the
     base policy's real counterfactual SQLite execution diagnosis, the domain
     pitfall rule, and the verified gold SQL, weighted by `(1 - pass_rate_base)`.
  2. `--sft-baseline-out`: Apples-to-apples plain SFT JSONL (identical items and
     `messages`, no privileged hint, uniform weight).
  3. `--grpo-filtered-out`: Pass-rate filtered Environmental GRPO JSONL keeping
     `goldilocks` (0 < p < 1) and `frontier` (p == 0) items while dropping
     `trivial` (p == 1) items.
  4. `--summary-out`: Exact JSON stats (bucket counts, error-category distribution
     of base failures, pass@1 vs pass@K headroom, and confidence stats).
`--opsd-domains` restricts outputs 1-2 to the named domains and output 3 to the
complement so a two-stage recipe trains on disjoint domain halves.
`--general-sql` with `--general-frac` appends general single-database text-to-SQL rows
(e.g. decontaminated SQaLe-2) to output 1 only; their privileged context is the gold SQL.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from competition_ft.sql_env import SYSTEM_PROMPT_SINGLE
    from competition_ft.sql_verifier import (
        DualDBGrade,
        ExecResult,
        _cells_equal,
        execute_readonly_sql,
        extract_final_sql,
        verify_dual_db,
    )
except ImportError:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from sql_env import SYSTEM_PROMPT_SINGLE  # type: ignore
    from sql_verifier import (  # type: ignore
        DualDBGrade,
        ExecResult,
        _cells_equal,
        execute_readonly_sql,
        extract_final_sql,
        verify_dual_db,
    )

# Lower rank = more informative failure for counterfactual teacher diagnosis.
FAILURE_CATEGORY_PRIORITY: Dict[str, int] = {
    "primary_only_overfit": 0,
    "value_mismatch": 1,
    "empty_result": 2,
    "wrong_columns": 3,
    "schema_error": 4,
    "syntax_error": 5,
    "runtime_error": 6,
    "timeout": 7,
    "non_readonly": 8,
    "format_missing": 9,
    "generation_error": 10,
}

DEFAULT_MIN_CONFIDENCE = 0.15
DEFAULT_CONFIDENCE_EXPONENT = 1.0
DEFAULT_MAX_FAILED_SQL_CHARS = 360
DEFAULT_MAX_DIFF_CELL_CHARS = 40
DEFAULT_MAX_EXECUTION_DIFF_CHARS = 300
DIFF_FLOAT_TOL = 1e-4
DEFAULT_GENERAL_MAX_CHARS = 9000

_WS_RE = re.compile(r"\s+")


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")
    rows: List[Dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object at {file_path}:{line_no}, got {type(obj).__name__}"
                )
            rows.append(obj)
    return rows


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def extract_row_id(row: Mapping[str, Any], fallback_idx: int) -> str:
    for key in ("id", "row_id", "task_id", "example_id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"row_{fallback_idx:05d}"


def build_user_prompt_from_fields(
    ddl: str,
    question: str,
    buggy_sql: Optional[str] = None,
) -> str:
    parts = [
        "Database schema (SQLite):",
        "```sql",
        ddl.strip(),
        "```",
        "",
        f"Task: {question.strip()}",
    ]
    if buggy_sql and str(buggy_sql).strip():
        parts.extend(
            [
                "",
                "Faulty SQL to fix:",
                "```sql",
                str(buggy_sql).strip(),
                "```",
            ]
        )
    parts.extend(
        [
            "",
            "Write a single read-only SQLite SELECT/WITH query inside <final_sql>...</final_sql> tags.",
        ]
    )
    return "\n".join(parts)


def extract_user_prompt(row: Mapping[str, Any]) -> str:
    """Return the plain user prompt string from a DualDB-SQL dataset row."""
    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, list):
        for msg in reversed(raw_prompt):
            if isinstance(msg, Mapping) and msg.get("role") == "user":
                content = str(msg.get("content") or "").strip()
                if content:
                    return content
    elif isinstance(raw_prompt, str) and raw_prompt.strip():
        return raw_prompt.strip()

    ddl = str(row.get("ddl") or "").strip()
    question = str(row.get("question") or row.get("task") or "").strip()
    buggy_sql = row.get("buggy_sql")
    if not question:
        raise ValueError(f"Row {row.get('id', '<unknown>')} has no user prompt or question.")
    return build_user_prompt_from_fields(
        ddl,
        question,
        buggy_sql=None if buggy_sql is None or str(buggy_sql) == "None" else str(buggy_sql),
    )


def extract_gold_sql(row: Mapping[str, Any]) -> str:
    gold = row.get("gold_sql")
    if gold is None or not str(gold).strip():
        gold = row.get("answer")
    if gold is None or not str(gold).strip():
        raise ValueError(f"Row {row.get('id', '<unknown>')} is missing non-empty gold_sql/answer.")
    return str(gold).strip()


def extract_pitfall_hint(row: Mapping[str, Any]) -> str:
    hint = str(row.get("pitfall_hint") or "").strip()
    if hint:
        return hint
    category = str(row.get("category") or "analytical SQL").replace("_", " ")
    return f"Ensure join cardinality, NULL handling, and {category} semantics generalize across unseen rows."


def extract_rollout_assistant_text(rollout: Mapping[str, Any]) -> str:
    """Extract the final assistant text from an `eval_vllm.py` trajectory record."""
    messages = rollout.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                content = msg.get("content")
                if content is not None:
                    return str(content)
    for key in ("final_submission_text", "completion", "assistant_text", "response"):
        val = rollout.get(key)
        if isinstance(val, str) and val.strip():
            return val
    final_sql = rollout.get("final_sql")
    if isinstance(final_sql, str) and final_sql.strip():
        return f"<final_sql>\n{final_sql.strip()}\n</final_sql>"
    return ""


def _rollout_is_dual_exact(rollout: Mapping[str, Any]) -> bool:
    if "dual_db_exact" in rollout:
        return bool(rollout["dual_db_exact"])
    grade = rollout.get("grade")
    if isinstance(grade, Mapping) and "dual_exact" in grade:
        return bool(grade["dual_exact"])
    metrics = rollout.get("metrics")
    if isinstance(metrics, Mapping) and "outcome/dual_db_exact" in metrics:
        return float(metrics["outcome/dual_db_exact"]) >= 1.0
    return False


def _rollout_error_category(rollout: Mapping[str, Any]) -> str:
    cat = rollout.get("error_category")
    if isinstance(cat, str) and cat.strip():
        return cat.strip()
    grade = rollout.get("grade")
    if isinstance(grade, Mapping):
        gcat = grade.get("error_category")
        if isinstance(gcat, str) and gcat.strip():
            return gcat.strip()
    return "unknown"


def _compact_sql_snippet(sql: Optional[str], max_chars: int = DEFAULT_MAX_FAILED_SQL_CHARS) -> str:
    if not sql or not sql.strip():
        return "(none extracted)"
    collapsed = _WS_RE.sub(" ", sql.strip())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _truncate_text(text: str, max_chars: int) -> str:
    collapsed = _WS_RE.sub(" ", str(text)).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _format_diff_value(value: Any, max_chars: int) -> str:
    if value is None:
        return "NULL"
    text = repr(value) if isinstance(value, str) else str(value)
    return _truncate_text(text, max_chars)


def _cell_sort_key(value: Any) -> Tuple[int, Any]:
    if value is None:
        return (2, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value))
    return (1, repr(value))


def _row_sort_key(row: Sequence[Any]) -> Tuple[Tuple[int, Any], ...]:
    return tuple(_cell_sort_key(value) for value in row)


def _result_difference(
    db_label: str,
    pred: ExecResult,
    gold: ExecResult,
    *,
    order_sensitive: bool,
    max_cell_chars: int,
) -> Optional[str]:
    if len(pred.columns) != len(gold.columns):
        pred_cols = _truncate_text(", ".join(pred.columns), max_cell_chars)
        gold_cols = _truncate_text(", ".join(gold.columns), max_cell_chars)
        return f"{db_label}: columns differ (pred [{pred_cols}] vs gold [{gold_cols}])"
    pred_rows = list(pred.rows)
    gold_rows = list(gold.rows)
    if not pred_rows and not gold_rows:
        return None
    if not order_sensitive:
        pred_rows.sort(key=_row_sort_key)
        gold_rows.sort(key=_row_sort_key)
    for row_idx, (pred_row, gold_row) in enumerate(zip(pred_rows, gold_rows)):
        for col_idx, (pred_val, gold_val) in enumerate(zip(pred_row, gold_row)):
            if not _cells_equal(pred_val, gold_val, DIFF_FLOAT_TOL):
                col_name = pred.columns[col_idx] if col_idx < len(pred.columns) else f"col{col_idx}"
                return (
                    f"{db_label}: row {row_idx} col `{col_name}` "
                    f"pred {_format_diff_value(pred_val, max_cell_chars)} "
                    f"vs gold {_format_diff_value(gold_val, max_cell_chars)}"
                )
    if len(pred_rows) != len(gold_rows):
        return f"{db_label}: row count differs (pred {len(pred_rows)} vs gold {len(gold_rows)})"
    return None


def build_failed_sql_execution_diff(
    failed_sql: Optional[str],
    gold_sql: str,
    *,
    ddl: str,
    primary_inserts: str,
    shadow_inserts: str,
    order_sensitive: bool = False,
    max_cell_chars: int = DEFAULT_MAX_DIFF_CELL_CHARS,
    max_total_chars: int = DEFAULT_MAX_EXECUTION_DIFF_CHARS,
) -> Optional[str]:
    """Return the first row/cell where the failed SQL's results differ from the gold SQL.

    Runs both queries on the primary and shadow databases and reports per database
    the first differing cell, a row-count or column-count mismatch, or an
    empty result. Returns None when either query fails to execute on either database,
    or when both databases agree. The text is bounded to `max_total_chars`.
    """
    if not failed_sql or not failed_sql.strip() or not gold_sql.strip():
        return None

    pred_primary = execute_readonly_sql(ddl, primary_inserts, failed_sql)
    if not pred_primary.ok:
        return None
    pred_shadow = execute_readonly_sql(ddl, shadow_inserts, failed_sql)
    if not pred_shadow.ok:
        return None
    gold_primary = execute_readonly_sql(ddl, primary_inserts, gold_sql)
    if not gold_primary.ok:
        return None
    gold_shadow = execute_readonly_sql(ddl, shadow_inserts, gold_sql)
    if not gold_shadow.ok:
        return None

    differences: List[str] = []
    for label, pred, gold in (
        ("primary", pred_primary, gold_primary),
        ("shadow", pred_shadow, gold_shadow),
    ):
        difference = _result_difference(
            label,
            pred,
            gold,
            order_sensitive=order_sensitive,
            max_cell_chars=max_cell_chars,
        )
        if difference is not None:
            differences.append(difference)
    if not differences:
        return None
    return _truncate_text("; ".join(differences), max_total_chars)


def classify_difficulty_bucket(n_pass: int, n_total: int) -> str:
    if n_total <= 0:
        return "unscored"
    if n_pass >= n_total:
        return "trivial"
    if n_pass <= 0:
        return "frontier"
    return "goldilocks"


def compute_diag_confidence(
    pass_rate_base: Optional[float],
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    exponent: float = DEFAULT_CONFIDENCE_EXPONENT,
) -> float:
    """Compute per-sample Diag-OPSD confidence weight in `[min_confidence, 1.0]`."""
    if pass_rate_base is None:
        return 1.0
    p = max(0.0, min(1.0, float(pass_rate_base)))
    raw = (1.0 - p) ** float(exponent)
    return round(max(float(min_confidence), min(1.0, raw)), 4)


def diagnose_failed_rollout(
    row: Mapping[str, Any],
    rollout: Mapping[str, Any],
    *,
    max_failed_sql_chars: int = DEFAULT_MAX_FAILED_SQL_CHARS,
) -> Dict[str, Any]:
    """Re-verify a failed base rollout against primary+shadow DBs for exact counterfactual diagnosis."""
    assistant_text = extract_rollout_assistant_text(rollout)
    extracted_sql = extract_final_sql(assistant_text)
    ddl = str(row.get("ddl") or "")
    primary_inserts = str(row.get("primary_inserts") or "")
    shadow_inserts = str(row.get("shadow_inserts") or "")
    gold_sql = extract_gold_sql(row)
    order_sensitive = bool(row.get("order_sensitive", False))

    if rollout.get("generation_error") is not None and not assistant_text.strip():
        return {
            "error_category": "generation_error",
            "details": f"base rollout failed to generate: {rollout.get('generation_error')}",
            "failed_sql": "(none extracted)",
            "seed": rollout.get("seed"),
        }

    grade: DualDBGrade = verify_dual_db(
        assistant_text,
        ddl,
        primary_inserts,
        shadow_inserts,
        gold_sql,
        order_sensitive=order_sensitive,
        raw_sql=False,
    )
    if grade.dual_exact:
        # Rollout metadata flagged failure (e.g., stale grade); preserve reported category if any.
        reported = _rollout_error_category(rollout)
        cat = reported if reported not in ("unknown", "exact_match") else "value_mismatch"
        details = str((rollout.get("grade") or {}).get("details") or grade.details)
    else:
        cat = grade.error_category
        details = grade.details

    execution_diff = build_failed_sql_execution_diff(
        extracted_sql,
        gold_sql,
        ddl=ddl,
        primary_inserts=primary_inserts,
        shadow_inserts=shadow_inserts,
        order_sensitive=order_sensitive,
    )
    if execution_diff:
        details = f"{details}; row-level diff: {execution_diff}"

    return {
        "error_category": cat,
        "details": details,
        "failed_sql": _compact_sql_snippet(extracted_sql, max_chars=max_failed_sql_chars),
        "seed": rollout.get("seed"),
    }


def select_most_informative_failure(
    row: Mapping[str, Any],
    rollouts: Sequence[Mapping[str, Any]],
    *,
    max_failed_sql_chars: int = DEFAULT_MAX_FAILED_SQL_CHARS,
) -> Optional[Dict[str, Any]]:
    """Select the highest-priority failed base rollout and return its verified diagnosis."""
    failed_candidates: List[Tuple[int, int, int, Mapping[str, Any]]] = []
    for idx, rollout in enumerate(rollouts):
        if _rollout_is_dual_exact(rollout):
            continue
        cat = _rollout_error_category(rollout)
        prio = FAILURE_CATEGORY_PRIORITY.get(cat, len(FAILURE_CATEGORY_PRIORITY))
        seed = int(rollout.get("seed", idx)) if isinstance(rollout.get("seed", idx), int) else idx
        failed_candidates.append((prio, seed, idx, rollout))

    if not failed_candidates:
        return None

    # Re-verify candidates in priority order so exact verified category breaks any metadata tie cleanly.
    failed_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    best_diag: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[int, int, int]] = None
    for _prio, seed, idx, rollout in failed_candidates:
        diag = diagnose_failed_rollout(row, rollout, max_failed_sql_chars=max_failed_sql_chars)
        verified_prio = FAILURE_CATEGORY_PRIORITY.get(
            diag["error_category"], len(FAILURE_CATEGORY_PRIORITY)
        )
        candidate_key = (verified_prio, seed, idx)
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_diag = diag
            if verified_prio == 0:
                break
    return best_diag


def build_privileged_diagnostic_context(
    row: Mapping[str, Any],
    *,
    n_pass: int,
    n_total: int,
    failure_diagnosis: Optional[Mapping[str, Any]],
) -> str:
    """Format the Diag-OPSD privileged teacher context (`privileged_solution` column)."""
    gold_sql = extract_gold_sql(row)
    pitfall_hint = extract_pitfall_hint(row)

    lines: List[str] = []
    if failure_diagnosis is not None:
        cat = str(failure_diagnosis.get("error_category") or "unknown")
        details = str(failure_diagnosis.get("details") or "").strip()
        failed_sql = str(failure_diagnosis.get("failed_sql") or "(none extracted)").strip()
        lines.append(
            f"Base model failure mode: {cat} (base pass rate: {n_pass}/{n_total})."
        )
        if details:
            lines.append(f"Counterfactual SQLite diagnosis: {details}.")
        if failed_sql and failed_sql != "(none extracted)":
            lines.append(f"Base model failed SQL: {failed_sql}")
        else:
            lines.append("Base model failed SQL: no valid <final_sql> query extracted.")
    elif n_total > 0:
        lines.append(
            f"Base model failure mode: none (base pass rate: {n_pass}/{n_total}; "
            "reinforce concise, schema-general SQL)."
        )
    else:
        lines.append(
            "Base model failure mode: unscored (no base rollouts supplied; apply domain rule)."
        )

    lines.append(f"Domain SQLite pitfall rule: {pitfall_hint}")
    lines.append(f"Verified gold SQL:\n{gold_sql}")
    return "\n".join(lines)


def build_student_messages(user_prompt: str, gold_sql: str) -> List[Dict[str, str]]:
    """Standard single-turn conversation shared identically by Diag-OPSD and SFT baseline."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": f"<final_sql>\n{gold_sql}\n</final_sql>"},
    ]


def build_general_sql_rows(
    general_rows: Sequence[Mapping[str, Any]],
    *,
    n_dualdb: int,
    general_frac: float,
    seed: int,
    max_chars: int = DEFAULT_GENERAL_MAX_CHARS,
) -> List[Dict[str, Any]]:
    """Sample general SQL rows so they make up `general_frac` of the mixed Diag-OPSD file.

    No dual-DB diagnosis or base pass rate exists for these rows, so the teacher sees only
    the gold SQL (plain on-policy self-distillation) and the weight is the unscored default 1.0.
    """
    if not (0.0 <= general_frac < 1.0):
        raise ValueError(f"general_frac must lie in [0, 1), got {general_frac}.")
    n_general = round(n_dualdb * general_frac / (1.0 - general_frac))
    # Drop rows whose prompt + gold SQL (seen twice by the teacher) could pass max_length 4096 tokens.
    pool = [
        idx
        for idx, row in enumerate(general_rows)
        if len(extract_user_prompt(row)) + 2 * len(extract_gold_sql(row)) <= max_chars
    ]
    if n_general > len(pool):
        raise ValueError(f"Need {n_general} general rows, only {len(pool)} fit in {max_chars} chars.")
    picked = random.Random(seed).sample(pool, n_general)
    out: List[Dict[str, Any]] = []
    for idx in picked:
        row = general_rows[idx]
        gold_sql = extract_gold_sql(row)
        out.append(
            {
                "id": extract_row_id(row, idx),
                "messages": build_student_messages(extract_user_prompt(row), gold_sql),
                "answer": gold_sql,
                "privileged_solution": f"Verified gold SQL:\n{gold_sql}",
                "confidence": compute_diag_confidence(None),
                "pass_rate_base": None,
                "difficulty_bucket": "unscored",
                "diagnosis_category": "none",
                "domain": "general_sql",
                "difficulty": str(row.get("difficulty") or "unknown"),
                "category": "general_sql",
            }
        )
    return out


def build_grpo_row(
    row: Mapping[str, Any],
    *,
    row_id: str,
    user_prompt: str,
    gold_sql: str,
    pass_rate_base: Optional[float],
    difficulty_bucket: str,
) -> Dict[str, Any]:
    """Build a Halo Environmental GRPO row matching `SQLiteDualDBEnvironment` context fields."""
    return {
        "id": row_id,
        "prompt": user_prompt,
        "answer": gold_sql,
        "ddl": str(row.get("ddl") or ""),
        "primary_inserts": str(row.get("primary_inserts") or ""),
        "shadow_inserts": str(row.get("shadow_inserts") or ""),
        "order_sensitive": bool(row.get("order_sensitive", False)),
        "domain": str(row.get("domain") or "unknown"),
        "difficulty": str(row.get("difficulty") or "unknown"),
        "category": str(row.get("category") or "unknown"),
        "pass_rate_base": pass_rate_base,
        "difficulty_bucket": difficulty_bucket,
    }


def resolve_opsd_domains(
    opsd_domains: Sequence[str] | str | None,
    train_rows: Sequence[Mapping[str, Any]],
) -> Optional[Tuple[str, ...]]:
    """Normalize the Diag-OPSD domain allowlist.

    A string is read as one comma-separated list. Returns None when no allowlist is given,
    otherwise the stripped names in the given order.
    Raises ValueError on an empty or duplicate name, or a name no training row carries.
    """
    if opsd_domains is None:
        return None
    if isinstance(opsd_domains, str):
        names = [part.strip() for part in opsd_domains.split(",")]
    else:
        names = [str(part).strip() for part in opsd_domains]
    if not names:
        raise ValueError("opsd_domains must name at least one domain.")
    if any(not name for name in names):
        raise ValueError("opsd_domains contains an empty domain name.")
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"opsd_domains repeats domain name(s): {', '.join(duplicates)}.")
    available = {str(row.get("domain") or "unknown") for row in train_rows}
    unknown = sorted(set(names) - available)
    if unknown:
        raise ValueError(
            f"opsd_domains names unknown domain(s): {', '.join(unknown)}. "
            f"Training rows hold: {', '.join(sorted(available))}."
        )
    return tuple(names)


def build_diag_opsd_datasets(
    train_rows: Sequence[Mapping[str, Any]],
    rollout_rows: Sequence[Mapping[str, Any]],
    *,
    opsd_domains: Sequence[str] | str | None = None,
    drop_trivial: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    confidence_exponent: float = DEFAULT_CONFIDENCE_EXPONENT,
    max_failed_sql_chars: int = DEFAULT_MAX_FAILED_SQL_CHARS,
) -> Dict[str, Any]:
    """Build Diag-OPSD, plain SFT baseline, pass-rate filtered GRPO datasets, and summary stats."""
    if not (0.0 < min_confidence <= 1.0):
        raise ValueError(f"min_confidence must lie in (0, 1], got {min_confidence}.")
    if confidence_exponent <= 0.0:
        raise ValueError(f"confidence_exponent must be > 0, got {confidence_exponent}.")

    opsd_allowlist = resolve_opsd_domains(opsd_domains, train_rows)
    opsd_domain_set = set(opsd_allowlist) if opsd_allowlist is not None else None

    rollouts_by_id: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for idx, rollout in enumerate(rollout_rows):
        rid = extract_row_id(rollout, idx)
        rollouts_by_id[rid].append(rollout)

    diag_opsd_rows: List[Dict[str, Any]] = []
    sft_baseline_rows: List[Dict[str, Any]] = []
    grpo_filtered_rows: List[Dict[str, Any]] = []

    bucket_counts: Counter[str] = Counter()
    all_failure_categories: Counter[str] = Counter()
    selected_diagnosis_categories: Counter[str] = Counter()
    pass_rates: List[float] = []
    k_values: List[int] = []
    n_pass_at_k = 0
    total_rollouts_matched = 0
    total_failed_rollouts = 0

    for idx, row in enumerate(train_rows):
        row_id = extract_row_id(row, idx)
        domain = str(row.get("domain") or "unknown")
        in_opsd_split = opsd_domain_set is None or domain in opsd_domain_set
        in_grpo_split = opsd_domain_set is None or domain not in opsd_domain_set
        user_prompt = extract_user_prompt(row)
        gold_sql = extract_gold_sql(row)
        messages = build_student_messages(user_prompt, gold_sql)

        item_rollouts = rollouts_by_id.get(row_id, [])
        n_total = len(item_rollouts)
        n_pass = sum(1 for r in item_rollouts if _rollout_is_dual_exact(r))
        pass_rate: Optional[float] = (n_pass / n_total) if n_total > 0 else None
        bucket = classify_difficulty_bucket(n_pass, n_total)
        bucket_counts[bucket] += 1

        if n_total > 0:
            total_rollouts_matched += n_total
            pass_rates.append(pass_rate if pass_rate is not None else 0.0)
            k_values.append(n_total)
            if n_pass > 0:
                n_pass_at_k += 1
            for rollout in item_rollouts:
                if not _rollout_is_dual_exact(rollout):
                    total_failed_rollouts += 1
                    all_failure_categories[_rollout_error_category(rollout)] += 1

        # Pass-rate filtered GRPO keeps goldilocks + frontier (and unscored if rollouts absent), drops trivial.
        if in_grpo_split and bucket != "trivial":
            grpo_filtered_rows.append(
                build_grpo_row(
                    row,
                    row_id=row_id,
                    user_prompt=user_prompt,
                    gold_sql=gold_sql,
                    pass_rate_base=pass_rate,
                    difficulty_bucket=bucket,
                )
            )

        if not in_opsd_split or (drop_trivial and bucket == "trivial"):
            continue

        failure_diag = select_most_informative_failure(
            row,
            item_rollouts,
            max_failed_sql_chars=max_failed_sql_chars,
        )
        if failure_diag is not None:
            selected_diagnosis_categories[failure_diag["error_category"]] += 1

        privileged_solution = build_privileged_diagnostic_context(
            row,
            n_pass=n_pass,
            n_total=n_total,
            failure_diagnosis=failure_diag,
        )
        confidence = compute_diag_confidence(
            pass_rate,
            min_confidence=min_confidence,
            exponent=confidence_exponent,
        )

        diag_opsd_rows.append(
            {
                "id": row_id,
                "messages": messages,
                "answer": gold_sql,
                "privileged_solution": privileged_solution,
                "confidence": confidence,
                "pass_rate_base": pass_rate,
                "difficulty_bucket": bucket,
                "diagnosis_category": (
                    failure_diag["error_category"] if failure_diag is not None else "none"
                ),
                "domain": domain,
                "difficulty": str(row.get("difficulty") or "unknown"),
                "category": str(row.get("category") or "unknown"),
            }
        )

        sft_baseline_rows.append(
            {
                "id": row_id,
                "messages": messages,
                "domain": domain,
                "difficulty": str(row.get("difficulty") or "unknown"),
                "category": str(row.get("category") or "unknown"),
                "pass_rate_base": pass_rate,
                "difficulty_bucket": bucket,
            }
        )

    if opsd_allowlist is not None:
        if not diag_opsd_rows:
            raise ValueError(
                f"opsd_domains {sorted(opsd_allowlist)} produced no diag_opsd rows; "
                "widen the domain list or drop --drop-trivial."
            )
        if not grpo_filtered_rows:
            raise ValueError(
                f"opsd_domains {sorted(opsd_allowlist)} left no grpo_filtered rows; "
                "narrow the domain list so the complement keeps non-trivial items."
            )

    n_items = len(train_rows)
    n_scored = len(pass_rates)
    pass_at_1 = (sum(pass_rates) / n_scored) if n_scored > 0 else 0.0
    pass_at_k = (n_pass_at_k / n_scored) if n_scored > 0 else 0.0
    avg_k = (sum(k_values) / n_scored) if n_scored > 0 else 0.0

    conf_vals = [float(r["confidence"]) for r in diag_opsd_rows]
    conf_stats = (
        {
            "min": min(conf_vals),
            "mean": round(sum(conf_vals) / len(conf_vals), 6),
            "max": max(conf_vals),
        }
        if conf_vals
        else {"min": 0.0, "mean": 0.0, "max": 0.0}
    )

    summary = {
        "total_train_items": n_items,
        "scored_items": n_scored,
        "unscored_items": bucket_counts.get("unscored", 0),
        "total_rollouts_matched": total_rollouts_matched,
        "avg_rollouts_per_scored_item": round(avg_k, 4),
        "drop_trivial": bool(drop_trivial),
        "min_confidence": float(min_confidence),
        "confidence_exponent": float(confidence_exponent),
        "buckets": {
            name: {
                "count": bucket_counts.get(name, 0),
                "rate": round(bucket_counts.get(name, 0) / n_items, 6) if n_items else 0.0,
            }
            for name in ("trivial", "goldilocks", "frontier", "unscored")
        },
        "base_headroom": {
            "pass_at_1": round(pass_at_1, 6),
            "pass_at_k": round(pass_at_k, 6),
            "headroom_gain": round(pass_at_k - pass_at_1, 6),
        },
        "base_failure_error_categories": {
            cat: {
                "count": cnt,
                "rate": round(cnt / total_failed_rollouts, 6) if total_failed_rollouts else 0.0,
            }
            for cat, cnt in sorted(all_failure_categories.items(), key=lambda kv: (-kv[1], kv[0]))
        },
        "selected_diagnosis_categories": {
            cat: cnt
            for cat, cnt in sorted(
                selected_diagnosis_categories.items(), key=lambda kv: (-kv[1], kv[0])
            )
        },
        "confidence_stats": conf_stats,
        "output_counts": {
            "diag_opsd": len(diag_opsd_rows),
            "sft_baseline": len(sft_baseline_rows),
            "grpo_filtered": len(grpo_filtered_rows),
        },
    }

    if opsd_allowlist is not None:
        train_domains = {str(row.get("domain") or "unknown") for row in train_rows}
        opsd_counts = Counter(str(r["domain"]) for r in diag_opsd_rows)
        grpo_counts = Counter(str(r["domain"]) for r in grpo_filtered_rows)
        summary["domain_split"] = {
            "opsd_domains": sorted(opsd_allowlist),
            "grpo_domains": sorted(train_domains - set(opsd_allowlist)),
            "disjoint": not (set(opsd_counts) & set(grpo_counts)),
            "opsd_output_counts": dict(sorted(opsd_counts.items())),
            "grpo_output_counts": dict(sorted(grpo_counts.items())),
        }

    return {
        "diag_opsd": diag_opsd_rows,
        "sft_baseline": sft_baseline_rows,
        "grpo_filtered": grpo_filtered_rows,
        "summary": summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build Diag-OPSD (Halo self_distill.py), apples-to-apples plain SFT, "
            "and pass-rate filtered Environmental GRPO datasets from verified DualDB-SQL "
            "items and K-rollout base trajectories."
        )
    )
    parser.add_argument(
        "--train-jsonl",
        required=True,
        help="Input verified DualDB-SQL training JSONL (e.g. competition_ft/data/train.jsonl).",
    )
    parser.add_argument(
        "--rollouts-jsonl",
        required=True,
        help="Base-model K-rollout trajectories JSONL from eval_vllm.py --save_trajectories.",
    )
    parser.add_argument(
        "--diag-opsd-out",
        required=True,
        help="Output JSONL path for Halo self_distill.py (Diag-OPSD).",
    )
    parser.add_argument(
        "--sft-baseline-out",
        required=True,
        help="Output JSONL path for apples-to-apples plain SFT baseline.",
    )
    parser.add_argument(
        "--grpo-filtered-out",
        required=True,
        help="Output JSONL path for pass-rate filtered Environmental GRPO (drops trivial 8/8).",
    )
    parser.add_argument(
        "--summary-out",
        required=True,
        help="Output JSON path for dataset & headroom summary stats.",
    )
    parser.add_argument(
        "--drop-trivial",
        action="store_true",
        help="Exclude trivial (pass_rate == 1.0) items from diag-opsd and sft-baseline outputs.",
    )
    parser.add_argument(
        "--opsd-domains",
        default=None,
        help=(
            "Comma-separated domain names for Stage 1: diag-opsd and sft-baseline keep only "
            "these domains, grpo-filtered keeps the complement. Default: no domain split."
        ),
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f"Minimum per-sample confidence weight (default: {DEFAULT_MIN_CONFIDENCE}).",
    )
    parser.add_argument(
        "--confidence-exponent",
        type=float,
        default=DEFAULT_CONFIDENCE_EXPONENT,
        help=f"Exponent on (1 - pass_rate_base) (default: {DEFAULT_CONFIDENCE_EXPONENT}).",
    )
    parser.add_argument(
        "--max-failed-sql-chars",
        type=int,
        default=DEFAULT_MAX_FAILED_SQL_CHARS,
        help=f"Max characters of failed SQL snippet in teacher context (default: {DEFAULT_MAX_FAILED_SQL_CHARS}).",
    )
    parser.add_argument(
        "--general-sql",
        default=None,
        help="Optional decontaminated general text-to-SQL JSONL (e.g. SQaLe-2) to mix into --diag-opsd-out.",
    )
    parser.add_argument(
        "--general-frac",
        type=float,
        default=0.0,
        help="Fraction of the mixed Diag-OPSD file drawn from --general-sql (default: 0.0).",
    )
    parser.add_argument(
        "--general-seed",
        type=int,
        default=42,
        help="Seed for sampling --general-sql rows (default: 42).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    train_rows = load_jsonl(args.train_jsonl)
    rollout_rows = load_jsonl(args.rollouts_jsonl)
    built = build_diag_opsd_datasets(
        train_rows,
        rollout_rows,
        opsd_domains=args.opsd_domains,
        drop_trivial=args.drop_trivial,
        min_confidence=args.min_confidence,
        confidence_exponent=args.confidence_exponent,
        max_failed_sql_chars=args.max_failed_sql_chars,
    )

    if args.general_sql and args.general_frac > 0.0:
        general = build_general_sql_rows(
            load_jsonl(args.general_sql),
            n_dualdb=len(built["diag_opsd"]),
            general_frac=args.general_frac,
            seed=args.general_seed,
        )
        built["diag_opsd"].extend(general)
        built["summary"]["general_sql"] = {
            "path": str(args.general_sql),
            "frac": args.general_frac,
            "seed": args.general_seed,
            "rows": len(general),
        }

    write_jsonl(args.diag_opsd_out, built["diag_opsd"])
    write_jsonl(args.sft_baseline_out, built["sft_baseline"])
    write_jsonl(args.grpo_filtered_out, built["grpo_filtered"])

    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(built["summary"], indent=2) + "\n", encoding="utf-8")

    print(json.dumps(built["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
