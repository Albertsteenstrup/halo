"""Verified Dual-DB SQLite dataset generator (stdlib-only).

Generates contamination-proof train and held-out eval JSONL files from
`competition_ft.schema_bank`, self-verifying every item against BOTH a primary DB
and a shadow DB via `competition_ft.sql_verifier`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from competition_ft.schema_bank import EVAL_DOMAINS, TRAIN_DOMAINS, DomainSchema, TaskSpec
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from competition_ft.schema_bank import EVAL_DOMAINS, TRAIN_DOMAINS, DomainSchema, TaskSpec

try:
    from competition_ft.sql_verifier import (
        compare_results,
        execute_readonly_sql,
        verify_dual_db,
    )
except ImportError as exc:
    raise ImportError(
        "competition_ft.sql_verifier is required to verify generated Dual-DB items. "
        "Ensure competition_ft/sql_verifier.py is present."
    ) from exc


# Explicit system prompt (matches sql_env.SYSTEM_PROMPT_SINGLE; avoids Ministral-3 date injection)
SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Given a database schema and a task, "
    "write a single read-only SQLite SELECT/WITH query that generalizes to "
    "unseen data with the same schema. Do not hardcode specific row values "
    "unless explicitly requested by the task. Put your final query inside "
    "<final_sql>...</final_sql> tags."
)

MAX_RESULT_ROWS = 200
_WS_RE = re.compile(r"\s+")


def _norm_key(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def build_user_prompt(ddl: str, question: str, buggy_sql: Optional[str] = None) -> str:
    """Format the user turn containing schema DDL, question, and optional buggy SQL."""
    parts = [
        "Database schema (SQLite):",
        "```sql",
        ddl.strip(),
        "```",
        "",
        f"Task: {question.strip()}",
    ]
    if buggy_sql:
        parts.extend(
            [
                "",
                "Faulty SQL to fix:",
                "```sql",
                buggy_sql.strip(),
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


def _deterministic_seed(base_seed: int, domain: str, template_id: str, variant_idx: int, attempt: int, side: int) -> int:
    payload = f"{base_seed}:{domain}:{template_id}:{variant_idx}:{attempt}:{side}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % 1000000 + 1


def generate_item(
    domain_schema: DomainSchema,
    spec: TaskSpec,
    variant_idx: int,
    item_seq: int,
    base_seed: int = 42,
    max_seed_retries: int = 25,
    timeout_ms: int = 1000,
) -> Dict[str, Any]:
    """Build and dual-DB self-verify a single dataset item."""
    rendered = spec.build_fn(variant_idx)
    ddl = domain_schema.ddl
    gold_sql = rendered.gold_sql.strip()
    buggy_sql = rendered.buggy_sql.strip() if rendered.buggy_sql else None
    order_sensitive = rendered.order_sensitive if rendered.order_sensitive is not None else spec.order_sensitive
    allow_empty = rendered.allow_empty or spec.allow_empty
    pitfall_hint = rendered.pitfall_hint or spec.pitfall_hint

    last_reason = "unknown failure"
    for attempt in range(max_seed_retries):
        p_seed = _deterministic_seed(base_seed, domain_schema.domain, spec.template_id, variant_idx, attempt, 0)
        s_seed = _deterministic_seed(base_seed, domain_schema.domain, spec.template_id, variant_idx, attempt, 1)
        if s_seed == p_seed:
            s_seed += 1

        primary_inserts = domain_schema.generate_inserts(p_seed)
        shadow_inserts = domain_schema.generate_inserts(s_seed)

        p_res = execute_readonly_sql(ddl, primary_inserts, gold_sql, timeout_ms=timeout_ms, max_rows=MAX_RESULT_ROWS + 5)
        if not p_res.ok:
            last_reason = f"primary exec failed: {p_res.error_type}: {p_res.error_message}"
            continue

        s_res = execute_readonly_sql(ddl, shadow_inserts, gold_sql, timeout_ms=timeout_ms, max_rows=MAX_RESULT_ROWS + 5)
        if not s_res.ok:
            last_reason = f"shadow exec failed: {s_res.error_type}: {s_res.error_message}"
            continue

        if not allow_empty and (len(p_res.rows) == 0 or len(s_res.rows) == 0):
            last_reason = f"empty result (primary={len(p_res.rows)}, shadow={len(s_res.rows)})"
            continue

        if len(p_res.rows) > MAX_RESULT_ROWS or len(s_res.rows) > MAX_RESULT_ROWS:
            last_reason = f"too many rows (primary={len(p_res.rows)}, shadow={len(s_res.rows)})"
            continue

        # Anti-hardcoding invariant: primary and shadow must produce different answers
        if p_res.rows == s_res.rows or compare_results(p_res, s_res, order_sensitive=order_sensitive):
            last_reason = "primary_rows == shadow_rows (anti-hardcoding violation)"
            continue

        # Gold self-check via verify_dual_db
        gold_grade = verify_dual_db(
            gold_sql,
            ddl,
            primary_inserts,
            shadow_inserts,
            gold_sql,
            order_sensitive=order_sensitive,
            raw_sql=True,
        )
        if not gold_grade.dual_exact:
            last_reason = f"gold_sql failed verify_dual_db: {gold_grade.error_category}"
            continue

        # Bug-repair invariant: buggy_sql must produce a DIFFERENT result (or error) on at least one DB
        if spec.difficulty == "bug_repair":
            if not buggy_sql:
                raise ValueError(f"bug_repair template {domain_schema.domain}.{spec.template_id} missing buggy_sql")
            bug_grade = verify_dual_db(
                buggy_sql,
                ddl,
                primary_inserts,
                shadow_inserts,
                gold_sql,
                order_sensitive=order_sensitive,
                raw_sql=True,
            )
            if bug_grade.dual_exact:
                last_reason = "buggy_sql matched gold_sql on both DBs (bug not observable)"
                continue

        # Trap invariant: each listed wrong query runs on both DBs and produces a different result on at least one.
        # A trap that fails to run is a broken trap, not a missed gold, so it stops the build.
        trap_grades = [
            verify_dual_db(
                trap_sql,
                ddl,
                primary_inserts,
                shadow_inserts,
                gold_sql,
                order_sensitive=order_sensitive,
                raw_sql=True,
            )
            for trap_sql in rendered.trap_sqls
        ]
        for idx, trap_grade in enumerate(trap_grades):
            if not (trap_grade.primary_exec_ok and trap_grade.shadow_exec_ok):
                raise ValueError(
                    f"trap_sqls[{idx}] of {domain_schema.domain}.{spec.template_id} (variant={variant_idx}) "
                    f"does not run: {trap_grade.details}"
                )
        accepted_trap = next((idx for idx, trap_grade in enumerate(trap_grades) if trap_grade.dual_exact), None)
        if accepted_trap is not None:
            last_reason = f"trap_sqls[{accepted_trap}] matched gold_sql on both DBs (trap not observable)"
            continue

        item_id = f"{domain_schema.domain}_{spec.difficulty}_{item_seq:03d}"
        user_content = build_user_prompt(ddl, rendered.question, buggy_sql=buggy_sql)
        return {
            "id": item_id,
            "split": domain_schema.split,
            "domain": domain_schema.domain,
            "difficulty": spec.difficulty,
            "category": spec.category,
            "ddl": ddl,
            "primary_inserts": primary_inserts,
            "shadow_inserts": shadow_inserts,
            "question": rendered.question,
            "buggy_sql": buggy_sql,
            "gold_sql": gold_sql,
            "order_sensitive": bool(order_sensitive),
            "pitfall_hint": pitfall_hint,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "answer": gold_sql,
        }

    raise RuntimeError(
        f"Failed to verify item for {domain_schema.domain}.{spec.template_id} "
        f"(variant={variant_idx}) after {max_seed_retries} attempts: {last_reason}"
    )


def generate_split(
    domains: Sequence[DomainSchema],
    variants_per_template: int,
    base_seed: int = 42,
    max_seed_retries: int = 25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate and self-verify all items for a list of domains."""
    items: List[Dict[str, Any]] = []
    seen_questions = set()
    seen_ids = set()
    by_domain: Counter = Counter()
    by_difficulty: Counter = Counter()
    by_category: Counter = Counter()
    attempted = 0
    verified = 0

    for domain_schema in domains:
        diff_counters: Counter = Counter()
        for spec in domain_schema.tasks:
            for v_idx in range(variants_per_template):
                attempted += 1
                diff_counters[spec.difficulty] += 1
                item = generate_item(
                    domain_schema=domain_schema,
                    spec=spec,
                    variant_idx=v_idx,
                    item_seq=diff_counters[spec.difficulty],
                    base_seed=base_seed,
                    max_seed_retries=max_seed_retries,
                )
                qkey = (item["domain"], _norm_key(item["question"]))
                if qkey in seen_questions:
                    raise RuntimeError(
                        f"Duplicate normalized question in {domain_schema.domain}.{spec.template_id} variant {v_idx}"
                    )
                if item["id"] in seen_ids:
                    raise RuntimeError(f"Duplicate item id: {item['id']}")
                seen_questions.add(qkey)
                seen_ids.add(item["id"])

                items.append(item)
                verified += 1
                by_domain[item["domain"]] += 1
                by_difficulty[item["difficulty"]] += 1
                by_category[item["category"]] += 1

    stats = {
        "attempted": attempted,
        "verified": verified,
        "pass_rate": round(100.0 * verified / attempted, 2) if attempted else 0.0,
        "by_domain": dict(sorted(by_domain.items())),
        "by_difficulty": dict(sorted(by_difficulty.items())),
        "by_category": dict(sorted(by_category.items())),
    }
    return items, stats


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    default_out = Path(__file__).resolve().parent / "data"
    parser = argparse.ArgumentParser(description="Generate verified Dual-DB SQLite train/eval datasets.")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Output directory for JSONL files.")
    parser.add_argument("--train-filename", type=str, default="pilot_train.jsonl", help="Train JSONL filename.")
    parser.add_argument("--eval-filename", type=str, default="pilot_eval.jsonl", help="Eval JSONL filename.")
    parser.add_argument("--train-variants", type=int, default=3, help="Variants per train template (156 templates).")
    parser.add_argument("--eval-variants", type=int, default=2, help="Variants per eval template (78 templates).")
    parser.add_argument("--base-seed", type=int, default=42, help="Base deterministic seed.")
    parser.add_argument("--max-seed-retries", type=int, default=25, help="Max seed-pair retries per item.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional path to write generation summary JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    train_items, train_stats = generate_split(
        TRAIN_DOMAINS,
        variants_per_template=args.train_variants,
        base_seed=args.base_seed,
        max_seed_retries=args.max_seed_retries,
    )
    eval_items, eval_stats = generate_split(
        EVAL_DOMAINS,
        variants_per_template=args.eval_variants,
        base_seed=args.base_seed + 10000,
        max_seed_retries=args.max_seed_retries,
    )

    train_path = args.out_dir / args.train_filename
    eval_path = args.out_dir / args.eval_filename
    write_jsonl(train_path, train_items)
    write_jsonl(eval_path, eval_items)

    summary = {
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "train": train_stats,
        "eval": eval_stats,
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Generated train={len(train_items)} ({train_stats['pass_rate']}% verified) -> {train_path}\n"
        f"Generated eval={len(eval_items)} ({eval_stats['pass_rate']}% verified) -> {eval_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
