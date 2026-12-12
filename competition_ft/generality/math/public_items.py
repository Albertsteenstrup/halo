"""Load the public math benchmarks of experiment 051 at pinned revisions, in one item format.

Training questions: the train splits of GSM8K and MATH. Tests: MATH-500 and the GSM8K test split. An item is
`{id, source, subject, level, problem, solution, answer}`: `answer` is the number after `####` (GSM8K) or the content
of the last `\\boxed{}` of the solution (MATH). From the repo root (pyarrow reads the parquet files):
    uv run --no-project --python 3.12 --with pyarrow python competition_ft/generality/math/public_items.py
downloads the pinned files into `competition_ft/data/generality/math_public/raw/` and writes `items_<source>.jsonl`
and `sources.json` (revision, license, sha256 and counts) next to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.generality.math.build_rows import GSM8K  # noqa: E402
from competition_ft.generality.math.check_math import equal, last_boxed  # noqa: E402
from competition_ft.generality.math.items import prompt_messages  # noqa: E402

DATA_DIR = _HALO_PRIVATE / "competition_ft" / "data" / "generality" / "math_public"
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
_MATH = {
    "repo_id": "EleutherAI/hendrycks_math",
    "configs": list(MATH_SUBJECTS),
    "revision": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "license": "MIT",
}
_GSM8K = {"repo_id": GSM8K["repo_id"], "configs": ["main"], "revision": GSM8K["revision"], "license": GSM8K["license"]}
# `rows` is the size of the split at the pinned revision; `read_source` fails on any other count.
SOURCES: dict[str, dict[str, Any]] = {
    "gsm8k_train": {**_GSM8K, "split": "train", "files": ["main/train-00000-of-00001.parquet"], "rows": 7473},
    "gsm8k_test": {**_GSM8K, "split": "test", "files": ["main/test-00000-of-00001.parquet"], "rows": 1319},
    "math_train": {
        **_MATH,
        "split": "train",
        "files": [f"{s}/train-00000-of-00001.parquet" for s in MATH_SUBJECTS],
        "rows": 7500,
    },
    # Not a training or test file here: it shows that MATH-500 lies inside the MATH test split.
    "math_test": {
        **_MATH,
        "split": "test",
        "files": [f"{s}/test-00000-of-00001.parquet" for s in MATH_SUBJECTS],
        "rows": 5000,
    },
    "math500": {
        "repo_id": "HuggingFaceH4/MATH-500",
        "configs": ["default"],
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "license": "none stated on the dataset card; the problems come from MATH (MIT)",
        "split": "test",
        "files": ["test.jsonl"],
        "rows": 500,
    },
}
ITEM_SOURCES = ("gsm8k_train", "math_train", "gsm8k_test", "math500")
_CALCULATOR_RE = re.compile(r"<<[^<>]*>>")


def raw_path(raw_dir: Path, source: str, file: str) -> Path:
    return raw_dir / SOURCES[source]["repo_id"].replace("/", "__") / file


def download(raw_dir: Path) -> None:
    """Fetch every pinned file that `raw_dir` does not hold yet."""
    for name, src in SOURCES.items():
        for file in src["files"]:
            path = raw_path(raw_dir, name, file)
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/datasets/{src['repo_id']}/resolve/{src['revision']}/{file}"
                urllib.request.urlretrieve(url, path)


def read_source(raw_dir: Path, source: str) -> list[tuple[str, int, dict]]:
    """The records of one source as (file, row index in that file, record)."""
    out: list[tuple[str, int, dict]] = []
    for file in SOURCES[source]["files"]:
        path = raw_path(raw_dir, source, file)
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        else:
            import pyarrow.parquet as pq  # noqa: PLC0415  # only the parquet sources need it

            records = pq.read_table(path).to_pylist()
        out.extend((file, index, record) for index, record in enumerate(records))
    if len(out) != SOURCES[source]["rows"]:
        raise ValueError(f"{source}: {len(out)} records, the pinned revision has {SOURCES[source]['rows']}")
    return out


def subject_name(kind: str) -> str:
    """`Counting & Probability` -> `counting_probability`, the family name math500.py uses."""
    return kind.lower().replace(" & ", "_").replace(" ", "_")


def _level(value: Any) -> int | None:
    digits = str(value).removeprefix("Level ").strip()
    return int(digits) if digits.isdigit() else None


def gsm8k_item(record: Mapping[str, Any], index: int, split: str) -> dict[str, Any]:
    """The solution is the text before `####` without the `<<3*4=12>>` calculator marks."""
    solution, _, answer = str(record["answer"]).rpartition("####")
    return {
        "id": f"gsm8k_{split}_{index:05d}",
        "source": f"gsm8k_{split}",
        "subject": "grade_school_math",
        "level": None,
        "problem": str(record["question"]).strip(),
        "solution": _CALCULATOR_RE.sub("", solution).strip(),
        "answer": answer.strip().replace(",", ""),
    }


def math_train_item(record: Mapping[str, Any], config: str, index: int) -> dict[str, Any] | None:
    """None when the solution holds no `\\boxed{}` answer."""
    answer = last_boxed(str(record["solution"]))
    if not answer:
        return None
    return {
        "id": f"math_train_{config}_{index:04d}",
        "source": "math_train",
        "subject": subject_name(str(record["type"])),
        "level": _level(record["level"]),
        "problem": str(record["problem"]).strip(),
        "solution": str(record["solution"]).strip(),
        "answer": answer,
    }


def math500_item(record: Mapping[str, Any]) -> dict[str, Any]:
    """The id is the one math500.py gives; the answer is the dataset's `answer` field."""
    unique = str(record["unique_id"]).removeprefix("test/").removesuffix(".json").replace("/", "_")
    return {
        "id": "math500_" + unique,
        "source": "math500",
        "subject": subject_name(str(record["subject"])),
        "level": _level(record["level"]),
        "problem": str(record["problem"]).strip(),
        "solution": str(record["solution"]).strip(),
        "answer": str(record["answer"]).strip(),
    }


def load_items(raw_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """The items of the four sources, in file order; MATH train rows without a boxed answer are left out."""
    items: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "test"):
        records = read_source(raw_dir, f"gsm8k_{split}")
        items[f"gsm8k_{split}"] = [gsm8k_item(record, index, split) for _, index, record in records]
    math_train = (
        math_train_item(record, file.split("/")[0], index)
        for file, index, record in read_source(raw_dir, "math_train")
    )
    items["math_train"] = [item for item in math_train if item]
    items["math500"] = [math500_item(record) for _, _, record in read_source(raw_dir, "math500")]
    return items


def reference_hint(item: Mapping[str, Any]) -> str:
    """The `privileged_solution` of a row and the hint of the teacher prompt: the reference solution and answer."""
    return f"Reference solution:\n{item['solution']}\nReference final answer: {item['answer']}"


def eval_row(item: Mapping[str, Any]) -> dict[str, Any]:
    """An item with the prompt the model is asked, the row format of the test files."""
    return {**item, "messages": prompt_messages(item["problem"])}


def _whitespace_free(text: str) -> str:
    return "".join(text.split())


def math500_in_math_test(raw_dir: Path, math500: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many MATH-500 problems are a problem of the MATH test split, and of the train split (whitespace aside)."""
    counts = {}
    for split in ("test", "train"):
        problems = {_whitespace_free(str(record["problem"])) for _, _, record in read_source(raw_dir, f"math_{split}")}
        counts[f"in_math_{split}"] = sum(_whitespace_free(item["problem"]) in problems for item in math500)
    return counts


def jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """ASCII JSON lines: `str.splitlines`, which some readers here use, also breaks at U+2028 inside a string."""
    return "".join(json.dumps(r) + "\n" for r in rows).encode("ascii")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    raw_dir = args.data_dir / "raw"
    download(raw_dir)
    items = load_items(raw_dir)
    summary: dict[str, Any] = {"sources": {}, "items": {}}
    for name, src in SOURCES.items():
        hashes = {
            file: hashlib.sha256(raw_path(raw_dir, name, file).read_bytes()).hexdigest() for file in src["files"]
        }
        summary["sources"][name] = {**src, "sha256": hashes}
    for name in ITEM_SOURCES:
        data = jsonl_bytes(items[name])
        (args.data_dir / f"items_{name}.jsonl").write_bytes(data)
        strata = Counter(f"{item['subject']}/{item['level']}" for item in items[name])
        summary["items"][name] = {
            "count": len(items[name]),
            "sha256": hashlib.sha256(data).hexdigest(),
            "by_subject_level": dict(sorted(strata.items())),
        }
    summary["math_train_without_boxed_answer"] = SOURCES["math_train"]["rows"] - len(items["math_train"])
    summary["math500"] = math500_in_math_test(raw_dir, items["math500"])
    if summary["math500"] != {"in_math_test": 500, "in_math_train": 0}:
        raise ValueError(
            f"MATH-500 must lie inside the MATH test split and outside its train split: {summary['math500']}"
        )
    unboxed = [
        item["id"] for item in items["math500"] if not equal(last_boxed(item["solution"]) or "", item["answer"])
    ]
    if unboxed:
        raise ValueError(f"MATH-500 answers that differ from the last boxed answer of their solution: {unboxed}")
    (args.data_dir / "sources.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
