"""Contamination-proof Dual-DB relational schema bank (12 train + 6 disjoint held-out eval domains)."""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from competition_ft._domain_utils import (
    DomainSchema,
    RenderedTask,
    TaskSpec,
    extract_ddl_tables,
)
from competition_ft._eval_domains_a import EVAL_DOMAINS_A
from competition_ft._eval_domains_b import EVAL_DOMAINS_B
from competition_ft._train_domains_a import TRAIN_DOMAINS_A
from competition_ft._train_domains_b import TRAIN_DOMAINS_B
from competition_ft._train_domains_c import TRAIN_DOMAINS_C

TRAIN_DOMAINS: Tuple[DomainSchema, ...] = tuple(
    TRAIN_DOMAINS_A + TRAIN_DOMAINS_B + TRAIN_DOMAINS_C
)
EVAL_DOMAINS: Tuple[DomainSchema, ...] = tuple(EVAL_DOMAINS_A + EVAL_DOMAINS_B)
ALL_DOMAINS: Tuple[DomainSchema, ...] = TRAIN_DOMAINS + EVAL_DOMAINS

SCHEMA_BANK: Dict[str, DomainSchema] = {d.domain: d for d in ALL_DOMAINS}


def get_domain(domain: str) -> DomainSchema:
    if domain not in SCHEMA_BANK:
        raise KeyError(f"Unknown domain: {domain!r}")
    return SCHEMA_BANK[domain]


def list_domains(split: Optional[str] = None) -> List[str]:
    if split is None:
        return [d.domain for d in ALL_DOMAINS]
    if split == "train":
        return [d.domain for d in TRAIN_DOMAINS]
    if split == "eval":
        return [d.domain for d in EVAL_DOMAINS]
    raise ValueError(f"Invalid split: {split!r}")


def get_split_tables(split: str) -> Set[str]:
    tables: Set[str] = set()
    for d in ALL_DOMAINS:
        if d.split == split:
            tables.update(extract_ddl_tables(d.ddl))
    return tables


def validate_schema_bank() -> None:
    """Assert structural integrity and strict train/eval disjointness."""
    assert len(TRAIN_DOMAINS) == 12, f"Expected 12 train domains, got {len(TRAIN_DOMAINS)}"
    assert len(EVAL_DOMAINS) == 6, f"Expected 6 eval domains, got {len(EVAL_DOMAINS)}"
    assert len(SCHEMA_BANK) == 18, "Duplicate domain names detected"

    seen_tables: Dict[str, str] = {}
    for d in ALL_DOMAINS:
        ddl_tables = set(extract_ddl_tables(d.ddl))
        decl_tables = {t.lower() for t in d.tables}
        assert ddl_tables == decl_tables, (
            f"Domain {d.domain}: DDL tables {sorted(ddl_tables)} != declared {sorted(decl_tables)}"
        )
        for tbl in ddl_tables:
            assert tbl not in seen_tables, (
                f"Duplicate table name {tbl!r} shared by {seen_tables[tbl]} and {d.domain}"
            )
            seen_tables[tbl] = d.domain
        assert len(d.tasks) >= 12, f"Domain {d.domain} has only {len(d.tasks)} templates (<12)"

    train_tables = get_split_tables("train")
    eval_tables = get_split_tables("eval")
    overlap = train_tables & eval_tables
    assert not overlap, f"Train/eval table overlap detected: {sorted(overlap)}"


validate_schema_bank()

__all__ = [
    "ALL_DOMAINS",
    "DomainSchema",
    "EVAL_DOMAINS",
    "RenderedTask",
    "SCHEMA_BANK",
    "TRAIN_DOMAINS",
    "TaskSpec",
    "extract_ddl_tables",
    "get_domain",
    "get_split_tables",
    "list_domains",
    "validate_schema_bank",
]
