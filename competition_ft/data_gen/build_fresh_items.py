"""Build the 104 DualDB-SQL items of the fresh domains public_library and wildlife_survey (2 x 13 tasks x 4 variants).

Both domains were written on 2026-12-09, after all training and selection, so no training or selection step saw them.
    python competition_ft/data_gen/build_fresh_items.py  ->  competition_ft/data/fresh_v1.jsonl, checked against EXPECTED_SHA256.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft._domain_utils import DomainSchema  # noqa: E402
from competition_ft._fresh_domains import FRESH_DOMAINS  # noqa: E402
from competition_ft.data_gen.build_sql_data import jsonl_bytes, sha256_hex  # noqa: E402
from competition_ft.generate_dataset import generate_split  # noqa: E402

DEFAULT_OUT = _REPO_ROOT / "competition_ft" / "data" / "fresh_v1.jsonl"
VARIANTS = 4
BASE_SEED = 20261209
MAX_SEED_RETRIES = 25
EXPECTED_SHA256 = "5adfcfb37b1db3eef286b5a592bd3f39904c6f4f3a20e2c2a4ab365611a7ba81"


def build_fresh_items(
    domains: Sequence[DomainSchema] = FRESH_DOMAINS, base_seed: int = BASE_SEED
) -> list[dict[str, Any]]:
    items, _ = generate_split(domains, VARIANTS, base_seed=base_seed, max_seed_retries=MAX_SEED_RETRIES)
    return items


def write_checked(path: Path, data: bytes, check: bool, expected: str = EXPECTED_SHA256) -> None:
    """Write `data` only after its sha256 passed, so a mismatch never replaces a good file."""
    digest = sha256_hex(data)
    print(f"{'ok' if digest == expected else 'MISMATCH'} {digest} {path}")
    if check and digest != expected:
        raise SystemExit(f"{path.name}: sha256 {digest} != expected {expected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main(
    argv: Sequence[str] | None = None,
    *,
    build: Callable[[], list[dict[str, Any]]] = build_fresh_items,
    default_out: Path = DEFAULT_OUT,
    expected: str = EXPECTED_SHA256,
) -> int:
    parser = argparse.ArgumentParser(description="Build the fresh-domain DualDB-SQL items.")
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--no-check", action="store_true", help="Write the file even when its sha256 differs.")
    args = parser.parse_args(argv)

    items = build()
    print(f"{len(items)} items")
    for (domain, difficulty), count in sorted(Counter((r["domain"], r["difficulty"]) for r in items).items()):
        print(f"  {domain:16s} {difficulty:11s} {count}")
    write_checked(args.out, jsonl_bytes(items), check=not args.no_check, expected=expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
