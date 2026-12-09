"""Shared dataclasses and deterministic SQL/date helpers for schema_bank domains."""
from __future__ import annotations

import datetime
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class RenderedTask:
    question: str
    gold_sql: str
    buggy_sql: Optional[str] = None
    variant_key: str = ""
    pitfall_hint: str = ""
    order_sensitive: bool = False
    allow_empty: bool = False
    # Plausible wrong queries; the generator keeps only seeds on which each one misses the gold on a database.
    trap_sqls: Tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    template_id: str
    difficulty: str  # moderate | hard | extra_hard | bug_repair
    category: str
    order_sensitive: bool
    pitfall_hint: str
    build_fn: Callable[[int], RenderedTask]
    allow_empty: bool = False


@dataclass(frozen=True)
class DomainSchema:
    domain: str
    split: str  # train | eval
    description: str
    tables: Tuple[str, ...]
    ddl: str
    generate_inserts: Callable[[int], str]
    tasks: Tuple[TaskSpec, ...]


DATE_WINDOWS: Tuple[Tuple[str, str], ...] = (
    ("2024-01-01", "2024-12-31"),
    ("2025-01-01", "2025-12-31"),
    ("2024-07-01", "2025-06-30"),
    ("2024-04-01", "2025-03-31"),
    ("2024-10-01", "2025-09-30"),
    ("2025-01-01", "2025-06-30"),
    ("2024-07-01", "2024-12-31"),
    ("2025-04-01", "2025-12-31"),
    ("2024-01-01", "2025-06-30"),
    ("2024-04-01", "2025-12-31"),
)

# Shorter windows used when querying narrower periods
HALF_WINDOWS: Tuple[Tuple[str, str], ...] = (
    ("2024-01-01", "2024-06-30"),
    ("2024-07-01", "2024-12-31"),
    ("2025-01-01", "2025-06-30"),
    ("2025-07-01", "2025-12-31"),
    ("2024-04-01", "2024-09-30"),
    ("2024-10-01", "2025-03-31"),
    ("2025-03-01", "2025-08-31"),
    ("2024-06-01", "2024-11-30"),
    ("2025-02-01", "2025-07-31"),
    ("2024-09-01", "2025-02-28"),
)


def sql_val(val: Any) -> str:
    """Format a Python primitive as a SQLite literal."""
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.4f}".rstrip("0").rstrip(".")
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def make_inserts(table: str, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Build SQL INSERT statements for a table."""
    if not rows:
        return ""
    col_list = ", ".join(columns)
    lines = []
    for row in rows:
        vals = ", ".join(sql_val(v) for v in row)
        lines.append(f"INSERT INTO {table} ({col_list}) VALUES ({vals});")
    return "\n".join(lines)


def join_inserts(blocks: Sequence[str]) -> str:
    return "\n".join(b for b in blocks if b)


def add_days(iso_date: str, days: int) -> str:
    d = datetime.date.fromisoformat(iso_date)
    return (d + datetime.timedelta(days=days)).isoformat()


def rand_date(
    rng: random.Random,
    start_iso: str = "2024-01-01",
    end_iso: str = "2025-12-20",
) -> str:
    d0 = datetime.date.fromisoformat(start_iso)
    d1 = datetime.date.fromisoformat(end_iso)
    span = (d1 - d0).days
    return (d0 + datetime.timedelta(days=rng.randint(0, max(span, 0)))).isoformat()


def seeded_rng(seed: int, salt: int) -> random.Random:
    return random.Random((seed * 2654435761 + salt * 1000003) & 0xFFFFFFFFFFFFFFFF)


def pick_variant(items: Sequence[Any], variant_idx: int) -> Any:
    return items[variant_idx % len(items)]


_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?",
    re.IGNORECASE,
)


def extract_ddl_tables(ddl: str) -> List[str]:
    """Return lowercase table names declared in CREATE TABLE statements."""
    return [m.group(1).lower() for m in _CREATE_TABLE_RE.finditer(ddl)]
