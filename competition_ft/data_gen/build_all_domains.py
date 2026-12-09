"""Build the SQL + math + Python training file of experiment 045 by joining three checked files in a fixed order.

Each input is the full training file of its domain, rehearsal rows included, and must match its sha256:
    python3 competition_ft/data_gen/build_all_domains.py --sql diag_opsd_12dom_rehearse.jsonl \
        --math diag_math_rehearse.jsonl --python diag_python_rehearse.jsonl --out diag_opsd_all_rehearse.jsonl
The SQL file comes from `build_rehearsal_mix.py`, the others from `competition_ft/generality/<domain>/build_rows.py`.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, Sequence

INPUT_SHA256: Dict[str, str] = {
    "sql": "22dd2609151dd89fe4ddb73f10d4df256824963acdc2e7d110d0f8b4af875b51",
    "math": "76b185e55d5169e5d69588c50a949136a984705a3a267414e75a6c055c307c99",
    "python": "04c5af6214a3d0f194dede041cbd65455254117f09e7f1112bae02ec98af8bf9",
}
OUTPUT_SHA256 = "10c157999c3ddd38a5dbb1349df5cd2fa613cbb2b95d15e14223d8d64a082520"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_all(paths: Dict[str, Path]) -> bytes:
    """The three files joined in INPUT_SHA256 order; raises when an input's sha256 differs from its pin."""
    parts = []
    for name, expected in INPUT_SHA256.items():
        data = paths[name].read_bytes()
        if sha256_hex(data) != expected:
            raise SystemExit(f"{paths[name]}: sha256 {sha256_hex(data)} != expected {expected} for the {name} file")
        parts.append(data if data.endswith(b"\n") else data + b"\n")
    return b"".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in INPUT_SHA256:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    data = build_all({name: getattr(args, name) for name in INPUT_SHA256})
    digest = sha256_hex(data)
    if OUTPUT_SHA256 and digest != OUTPUT_SHA256:
        raise SystemExit(f"output sha256 {digest} != expected {OUTPUT_SHA256}")
    args.out.write_bytes(data)
    print(f"{args.out}: {data.count(b'\n')} rows, sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
