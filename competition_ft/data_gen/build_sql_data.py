"""Rebuild the DualDB-SQL data of the Diag-OPSD recipe, byte for byte, with the Python standard library.

From the repo root:
    python competition_ft/data_gen/build_sql_data.py items
        -> competition_ft/data/train.jsonl (1,248 rows) and eval.jsonl (312 held-out rows), about 10 s on CPU.
    python competition_ft/data_gen/build_sql_data.py diag --rollouts competition_ft/data/train_k8_rollouts.jsonl.gz
        -> the above, then train_dense_clean.jsonl (1,212), diag_opsd.jsonl (586 rows, 6 domains),
           diag_opsd_12dom.jsonl (1,168 rows, all 12 training domains), sft_baseline.jsonl, grpo_filtered.jsonl
           and diag_opsd_summary.json.
    python competition_ft/data_gen/build_sql_data.py slim --trajectories <train_k8_trajectories.jsonl>
        -> competition_ft/data/train_k8_rollouts.jsonl.gz: only the rollout fields the Diag-OPSD builder reads.

The rollouts are 8 base-model samples per training item (mistralai/Ministral-3-8B-Instruct-2512-BF16 served by
vLLM, `competition_ft/eval_vllm.py --mode single --seeds 101,...,108 --temperature 0.8 --max_tokens 1024`).
They are the only model output in the data and cannot be regenerated bit for bit, so they ship as a file.
They were sampled while eval_vllm.py still sent an item's prompt list as one text; it now sends it as chat messages.
Every output is checked against the sha256 below; a mismatch exits non-zero. Seven hints in diag_opsd_12dom.jsonl
quote a failed query that calls SQLite's 'now', so their numbers can change with the clock; that file is checked
with those hints blanked, and the published file on HuggingFace is the one that was trained on.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft.build_diag_opsd_data import build_diag_opsd_datasets  # noqa: E402
from competition_ft.generate_dataset import generate_split  # noqa: E402
from competition_ft.schema_bank import EVAL_DOMAINS, TRAIN_DOMAINS  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "competition_ft" / "data"

TRAIN_VARIANTS = 8
EVAL_VARIANTS = 4
BASE_SEED = 42
EVAL_SEED_OFFSET = 10000
MAX_SEED_RETRIES = 25

# The six domains of diag_opsd.jsonl; diag_opsd_12dom.jsonl uses all twelve training domains.
OPSD_DOMAINS = "airline_ops,ci_telemetry,ecommerce_ops,fintech_ledger,hr_payroll,insurance_claims"

# Training items whose BGE-small-en-v1.5 embedding has cosine >= 0.85 with a held-out eval item
# (competition_ft/data_gen/dense_decontam_audit.py, 2026-12-04). They are dropped before Diag-OPSD.
DENSE_DROPPED_IDS = frozenset(
    [f"clinical_visits_bug_repair_{i:03d}" for i in range(1, 9)]
    + [f"fintech_ledger_bug_repair_{i:03d}" for i in (3, 4, 7, 8)]
    + [f"fleet_maintenance_hard_{i:03d}" for i in range(17, 25)]
    + [f"fleet_maintenance_bug_repair_{i:03d}" for i in range(1, 9)]
    + [f"airline_ops_extra_hard_{i:03d}" for i in range(9, 17)]
)

EXPECTED_SHA256: Dict[str, str] = {
    "train.jsonl": "4f6bbf0d092af14eba64005d00f07b06589b32e3334f2e390b27c833fe266588",
    "eval.jsonl": "ac691935b3f238c9c95198b63bc210c27dd9b1817bbb74e364da958c9e09bb53",
    "train_dense_clean.jsonl": "c3aae81cccf827bcd606aa96b83a17daec341816f58228a2972eb528eb307c8e",
    "diag_opsd.jsonl": "ff705fcdda9a5e04c4f586e794583f55ec2237e325cc47652e07db11b3ae938b",
    "diag_opsd_12dom.jsonl": "59a4e37b79205314932e8bde91d8fa3808c06dcb15c7df1fc3b4ad1d3ade889c",  # clock-free form
    "sft_baseline.jsonl": "45721d8da4899b7c3751493b13f4379eaa03bd31ee71a431dbd049c0c26d0138",
    "grpo_filtered.jsonl": "18375376527a1bf5636223a30f01436b01b4c8669764333892575857a0eb77dd",
    "diag_opsd_summary.json": "616ba1c2552320888f6cf54354ea6fda826e881a9057c56412a4d1ac1ee56b96",
    # sha256 of the uncompressed slim rollouts. The .gz bytes depend on the zlib build, so they are not pinned.
    "train_k8_rollouts.jsonl": "a490ac4671f343789089df8d1c04beb3a898f4741c758c1d69c4ff45fd2656eb",
}


def jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a JSONL file, gzipped when the name ends in .gz."""
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def build_items() -> Dict[str, List[Dict[str, Any]]]:
    train, _ = generate_split(TRAIN_DOMAINS, TRAIN_VARIANTS, base_seed=BASE_SEED, max_seed_retries=MAX_SEED_RETRIES)
    eval_rows, _ = generate_split(
        EVAL_DOMAINS, EVAL_VARIANTS, base_seed=BASE_SEED + EVAL_SEED_OFFSET, max_seed_retries=MAX_SEED_RETRIES
    )
    return {"train.jsonl": train, "eval.jsonl": eval_rows}


def dense_clean(train_rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    kept = [row for row in train_rows if row["id"] not in DENSE_DROPPED_IDS]
    if len(train_rows) - len(kept) != len(DENSE_DROPPED_IDS):
        raise ValueError(f"expected to drop {len(DENSE_DROPPED_IDS)} rows, dropped {len(train_rows) - len(kept)}")
    return kept


def build_diag(train_dense_rows: Sequence[Mapping[str, Any]], rollout_rows: Sequence[Mapping[str, Any]]) -> Dict[str, bytes]:
    built = build_diag_opsd_datasets(train_dense_rows, rollout_rows, opsd_domains=OPSD_DOMAINS, drop_trivial=True)
    return {
        "diag_opsd.jsonl": jsonl_bytes(built["diag_opsd"]),
        "sft_baseline.jsonl": jsonl_bytes(built["sft_baseline"]),
        "grpo_filtered.jsonl": jsonl_bytes(built["grpo_filtered"]),
        "diag_opsd_summary.json": (json.dumps(built["summary"], indent=2) + "\n").encode("utf-8"),
    }


def build_diag_12dom(train_dense_rows: Sequence[Mapping[str, Any]], rollout_rows: Sequence[Mapping[str, Any]]) -> bytes:
    """diag_opsd_12dom.jsonl: the Diag-OPSD rows of all 12 training domains."""
    rows = build_diag_opsd_datasets(train_dense_rows, rollout_rows, opsd_domains=None, drop_trivial=True)["diag_opsd"]
    return jsonl_bytes(rows)


def slim_rollout(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep what build_diag_opsd_data.py reads: id, seed, outcome, category, error and the last assistant text."""
    last = None
    for msg in reversed(record.get("messages") or []):
        if msg.get("role") == "assistant" and msg.get("content") is not None:
            last = msg["content"]
            break
    return {
        "row_id": record["row_id"],
        "seed": record["seed"],
        "dual_db_exact": record["dual_db_exact"],
        "error_category": record["error_category"],
        "generation_error": record["generation_error"],
        "grade": {"details": (record.get("grade") or {}).get("details")},
        "messages": [] if last is None else [{"role": "assistant", "content": last}],
    }


def gzip_bytes(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as fh:
        fh.write(data)
    return buf.getvalue()


def check_digest(name: str, data: bytes, path: Path, check: bool) -> None:
    digest = sha256_hex(data)
    expected = EXPECTED_SHA256[name]
    print(f"{'ok' if digest == expected else 'MISMATCH'} {digest} {path}")
    if check and digest != expected:
        raise SystemExit(f"{name}: sha256 {digest} != expected {expected}")


def clock_free(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Rows with every hint that quotes SQLite's 'now' blanked: the form whose sha256 is pinned for the 12-domain file."""
    return [{**r, "privileged_solution": ""} if "'now'" in r["privileged_solution"].lower() else r for r in rows]


def write_checked(out_dir: Path, name: str, data: bytes, check: bool, digest_data: Optional[bytes] = None) -> None:
    """Write `data` only after the sha256 of `digest_data` (default `data`) passed, so a mismatch never replaces a
    good file."""
    check_digest(name, data if digest_data is None else digest_data, out_dir / name, check)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_bytes(data)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild the DualDB-SQL data of the Diag-OPSD recipe.")
    parser.add_argument("stage", choices=("items", "diag", "slim"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_OUT_DIR / "train_k8_rollouts.jsonl.gz",
                        help="Base-model rollouts for `diag`: slim .jsonl.gz or full eval_vllm trajectories.")
    parser.add_argument("--trajectories", type=Path, default=None, help="Full eval_vllm trajectories for `slim`.")
    parser.add_argument("--no-check", action="store_true", help="Write outputs even when a sha256 differs.")
    args = parser.parse_args(argv)
    check = not args.no_check

    if args.stage == "slim":
        if args.trajectories is None:
            parser.error("slim needs --trajectories")
        slim = jsonl_bytes([slim_rollout(r) for r in read_jsonl(args.trajectories)])
        out_path = args.out_dir / "train_k8_rollouts.jsonl.gz"
        check_digest("train_k8_rollouts.jsonl", slim, out_path, check)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(gzip_bytes(slim))
        return 0

    items = build_items()
    for name, rows in items.items():
        write_checked(args.out_dir, name, jsonl_bytes(rows), check)
    if args.stage == "items":
        return 0

    train_dense = dense_clean(items["train.jsonl"])
    write_checked(args.out_dir, "train_dense_clean.jsonl", jsonl_bytes(train_dense), check)
    rollouts = read_jsonl(args.rollouts)
    for name, data in build_diag(train_dense, rollouts).items():
        write_checked(args.out_dir, name, data, check)
    data = build_diag_12dom(train_dense, rollouts)
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    write_checked(args.out_dir, "diag_opsd_12dom.jsonl", data, check, jsonl_bytes(clock_free(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
