"""Build the MATH-500 test items whose answer is a plain number, in the 044 held-out row format, for experiment 046.

Only plain-number answers (`42`, `-3`, `0.25`) are kept, so check.py scores them unchanged. From the repo root:
    python3 competition_ft/generality/math/math500.py --source competition_ft/data/generality/math/math500/test.jsonl \
        --out competition_ft/data/generality/math/math500/math500_number.jsonl
The source is `HuggingFaceH4/MATH-500` test.jsonl at revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.generality.math.items import prompt_messages  # noqa: E402

PLAIN_NUMBER_RE = re.compile(r"^-?\d+(?:\.(\d+))?$")


def math500_rows(source: Sequence[Mapping[str, Any]]) -> list[dict]:
    """One eval row per item whose stripped answer is a plain number; `decimals` is its count of decimal places."""
    rows = []
    for rec in source:
        answer = str(rec["answer"]).strip()
        match = PLAIN_NUMBER_RE.match(answer)
        if not match:
            continue
        family = str(rec["subject"]).lower().replace(" & ", "_").replace(" ", "_")
        rows.append(
            {
                "id": "math500_" + str(rec["unique_id"]).removeprefix("test/").removesuffix(".json").replace("/", "_"),
                "question": rec["problem"],
                "messages": prompt_messages(rec["problem"]),
                "answer": answer,
                "decimals": len(match.group(1) or ""),
                "intermediates": [],
                "solution": rec["solution"],
                "domain": family,
                "family": family,
                "difficulty": f"level{rec['level']}",
                "trap": "none",
                "split": "math500",
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="MATH-500 test.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    source = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = math500_rows(source)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    args.out.write_bytes(data)
    print(f"{len(rows)} of {len(source)} items, sha256 {hashlib.sha256(data).hexdigest()}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
