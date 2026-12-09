"""Build the 104 DualDB-SQL items of the second fresh set, domains blood_service and apiary_coop (2 x 13 tasks x 4
variants), with the code path of build_fresh_items.py.

Both domains were written on 2026-12-09 from the code alone, with no model output or eval result in view. The set is
meant to be scored once, as the final test.
    python competition_ft/data_gen/build_fresh_items_v2.py  ->  competition_ft/data/fresh_v2.jsonl, checked against EXPECTED_SHA256.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft._fresh_domains_v2 import FRESH_DOMAINS_V2  # noqa: E402
from competition_ft.data_gen import build_fresh_items as bfi  # noqa: E402

DEFAULT_OUT = bfi.DEFAULT_OUT.with_name("fresh_v2.jsonl")
BASE_SEED = 20261210
EXPECTED_SHA256 = "a62a71dd2ee84be5b7ea1e21c5bb56701eceeb2160e45d54cd06ee3568b3a599"


def build_fresh_items_v2() -> list[dict[str, Any]]:
    return bfi.build_fresh_items(FRESH_DOMAINS_V2, BASE_SEED)


def main(argv: Sequence[str] | None = None) -> int:
    return bfi.main(argv, build=build_fresh_items_v2, default_out=DEFAULT_OUT, expected=EXPECTED_SHA256)


if __name__ == "__main__":
    raise SystemExit(main())
