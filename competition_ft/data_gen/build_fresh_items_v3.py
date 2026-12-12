"""Build the 104 DualDB-SQL items of the third fresh set, domains observatory_time and ski_resort (2 x 13 tasks x 4
variants), with the code path of build_fresh_items.py.

Both domains were written on 2026-12-11 from the code alone, with no model output or eval result in view. The set is
meant to be scored once, as an unseen test.
    python competition_ft/data_gen/build_fresh_items_v3.py  ->  competition_ft/data/fresh_v3.jsonl, checked against EXPECTED_SHA256.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft._fresh_domains_v3 import FRESH_DOMAINS_V3  # noqa: E402
from competition_ft.data_gen import build_fresh_items as bfi  # noqa: E402

DEFAULT_OUT = bfi.DEFAULT_OUT.with_name("fresh_v3.jsonl")
BASE_SEED = 20261211
EXPECTED_SHA256 = "3466531ff8115cdfbf93aad1900f1c65560bd6de088e3b19a5c53c4df03ed818"


def build_fresh_items_v3() -> list[dict[str, Any]]:
    return bfi.build_fresh_items(FRESH_DOMAINS_V3, BASE_SEED)


def main(argv: Sequence[str] | None = None) -> int:
    return bfi.main(argv, build=build_fresh_items_v3, default_out=DEFAULT_OUT, expected=EXPECTED_SHA256)


if __name__ == "__main__":
    raise SystemExit(main())
