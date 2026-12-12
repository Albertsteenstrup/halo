"""Build the 208 DualDB-SQL items of the fourth fresh set, domains film_production, court_docket, waste_recycling and
esports_league (4 x 13 tasks x 4 variants), with the code path of build_fresh_items.py.

The four domains were written on 2026-12-11 from the code alone, with no model output or eval result in view. The set
is meant to be scored once, as an unseen test.
    python competition_ft/data_gen/build_fresh_items_v4.py  ->  competition_ft/data/fresh_v4.jsonl, checked against EXPECTED_SHA256.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft._fresh_domains_v4 import FRESH_DOMAINS_V4  # noqa: E402
from competition_ft.data_gen import build_fresh_items as bfi  # noqa: E402

DEFAULT_OUT = bfi.DEFAULT_OUT.with_name("fresh_v4.jsonl")
BASE_SEED = 20261212
EXPECTED_SHA256 = "1bb2eda9a56f287ff08bbd9c727cbc9f4e6c64eb0a49b18555d27d5cee7215fc"


def build_fresh_items_v4() -> list[dict[str, Any]]:
    return bfi.build_fresh_items(FRESH_DOMAINS_V4, BASE_SEED)


def main(argv: Sequence[str] | None = None) -> int:
    return bfi.main(argv, build=build_fresh_items_v4, default_out=DEFAULT_OUT, expected=EXPECTED_SHA256)


if __name__ == "__main__":
    raise SystemExit(main())
