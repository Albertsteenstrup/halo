"""Dense embedding decontamination audit (BGE-small-en-v1.5 through fastembed/ONNX, cosine >= 0.85).

It produced the drop list DENSE_DROPPED_IDS in build_sql_data.py. Needs numpy and fastembed, which the
Halo image does not install; the rerun does not need it. Run on 2026-12-04 as:
    python competition_ft/data_gen/dense_decontam_audit.py --train competition_ft/data/train.jsonl \
        --eval dualdb_eval=competition_ft/data/eval.jsonl --cache-dir <cache> --out <report.json> --clean-dir <dir>
(the original run also passed the SQaLe-2 rows and four external eval sets).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from competition_ft.embedding_decontam import extract_prompt_text  # noqa: E402


def load_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        value = json.loads(text)
        rows = value if isinstance(value, list) else next(
            (value[key] for key in ("data", "items", "examples", "questions") if isinstance(value.get(key), list)),
            [value],
        )
    return [row for row in rows if isinstance(row, dict)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--eval", action="append", required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clean-dir", type=Path, default=None)
    args = parser.parse_args()

    from fastembed import TextEmbedding

    train_sources = [load_rows(path) for path in args.train]
    train_texts = [extract_prompt_text(row) for rows in train_sources for row in rows]
    source_names = [path.name for path in args.train]
    benchmarks: dict[str, tuple[list[str], list[dict]]] = {}
    for spec in args.eval:
        label, raw_path = spec.split("=", 1)
        rows = load_rows(Path(raw_path))
        benchmarks[label] = ([extract_prompt_text(row) for row in rows], rows)

    model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir=str(args.cache_dir))
    train_vectors = np.asarray(list(model.embed(train_texts, batch_size=64)), dtype=np.float32)
    train_vectors /= np.maximum(np.linalg.norm(train_vectors, axis=1, keepdims=True), 1e-12)

    report = {"model": "BAAI/bge-small-en-v1.5", "threshold": args.threshold, "train_count": len(train_texts), "benchmarks": {}}
    flagged_global: set[int] = set()
    source_offsets: list[int] = []
    offset = 0
    for rows in train_sources:
        source_offsets.append(offset)
        offset += len(rows)
    for label, (texts, eval_rows) in benchmarks.items():
        vectors = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        scores = np.zeros(len(train_texts), dtype=np.float32)
        best = np.full(len(train_texts), -1, dtype=np.int32)
        for start in range(0, len(train_texts), 512):
            block = train_vectors[start : start + 512] @ vectors.T
            local_best = block.argmax(axis=1)
            scores[start : start + 512] = block[np.arange(block.shape[0]), local_best]
            best[start : start + 512] = local_best
        hits = np.where(scores >= args.threshold)[0]
        flagged_global.update(int(index) for index in hits)
        hit_details = []
        for index in hits[:100]:
            source_idx = next(i for i, start in reversed(list(enumerate(source_offsets))) if index >= start)
            local_idx = index - source_offsets[source_idx]
            train_row = train_sources[source_idx][local_idx]
            eval_row = eval_rows[int(best[index])]
            hit_details.append(
                {
                    "train_source": source_names[source_idx],
                    "train_index": int(local_idx),
                    "train_id": str(train_row.get("id") or train_row.get("question_id") or ""),
                    "eval_id": str(eval_row.get("id") or eval_row.get("question_id") or ""),
                    "cosine": round(float(scores[index]), 6),
                }
            )
        report["benchmarks"][label] = {
            "eval_count": len(texts),
            "cosine_hits": int(len(hits)),
            "max_cosine": round(float(scores.max()) if len(scores) else 0.0, 6),
            "top_train_index": int(scores.argmax()) if len(scores) else -1,
            "top_eval_index": int(best[scores.argmax()]) if len(scores) else -1,
            "hits": hit_details,
        }

    passed = all(item["cosine_hits"] == 0 for item in report["benchmarks"].values())
    report["passed"] = passed
    report["flagged_train_rows"] = len(flagged_global)
    if args.clean_dir is not None:
        args.clean_dir.mkdir(parents=True, exist_ok=True)
        for source_idx, (name, rows) in enumerate(zip(source_names, train_sources)):
            start = source_offsets[source_idx]
            kept = [row for local_idx, row in enumerate(rows) if start + local_idx not in flagged_global]
            out_path = args.clean_dir / f"{Path(name).stem}_dense_clean.jsonl"
            with out_path.open("w", encoding="utf-8") as handle:
                for row in kept:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.setdefault("clean_outputs", {})[name] = {"path": str(out_path), "kept": len(kept), "dropped": len(rows) - len(kept)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
