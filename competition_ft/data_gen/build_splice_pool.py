"""The stage-2 pool: questions on real schemas that stage 1 has not trained on. No gold SQL is written.

    PYTHONPATH=. python competition_ft/data_gen/build_splice_pool.py CURATED.jsonl [...] --training ROWS.jsonl --out POOL.jsonl

CURATED: files of competition_ft/prepare_sqale2.py. ROWS: the stage-1 training file
(diag_opsd_12dom_rehearse.jsonl of the dataset repo). Left out: every schema that a row of it uses,
every schema with a table name that a held-out or fresh domain has (fresh_v1 to fresh_v5), and prompts over 6,000
characters. At most 2 questions per schema, 3,000 in all, drawn with seed 60.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from competition_ft.data_gen.build_sql_data import build_items

PER_SCHEMA, POOL_SIZE, MAX_PROMPT_CHARS, SEED = 2, 3000, 6000, 60
_TABLE = re.compile(r"create\s+table\s+(?:if\s+not\s+exists\s+)?[\"`\[]?([\w$]+)", re.I)


def table_names(text: str) -> set[str]:
    return {name.lower() for name in _TABLE.findall(text)}


def scored_tables() -> set[str]:
    """Table names of the held-out set and of fresh_v1 to fresh_v5."""
    names = set()
    for item in build_items()["eval.jsonl"]:
        names |= table_names(item["prompt"][1]["content"])
    with tempfile.TemporaryDirectory() as folder:
        for version in ("", "_v2", "_v3", "_v4", "_v5"):
            out = Path(folder) / f"fresh{version}.jsonl"
            subprocess.run(
                [sys.executable, f"competition_ft/data_gen/build_fresh_items{version}.py", "--out", str(out)],
                check=True, capture_output=True,
            )  # fmt: skip
            for line in out.read_text(encoding="utf-8").splitlines():
                names |= table_names(json.loads(line)["prompt"][1]["content"])
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("curated", type=Path, nargs="+")
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trained = {
        re.search(r"schema_\d+", row["id"]).group(0)
        for row in map(json.loads, args.training.read_text(encoding="utf-8").splitlines())
        if row["id"].startswith("sqale2_")
    }
    scored, counts, by_schema = scored_tables(), Counter(), defaultdict(list)
    seen = set()
    for path in args.curated:
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
            counts["curated"] += 1
            if row["id"] in seen:
                counts["twice"] += 1
            elif row["schema_id"] in trained:
                counts["schema_in_training"] += 1
            elif table_names(row["ddl"]) & scored:
                counts["table_name_of_a_scored_domain"] += 1
            elif sum(len(turn["content"]) for turn in row["prompt"]) > MAX_PROMPT_CHARS:
                counts["prompt_too_long"] += 1
            else:
                by_schema[row["schema_id"]].append(row)
            seen.add(row["id"])
    rng = random.Random(SEED)
    pool = [row for schema in sorted(by_schema) for row in rng.sample(by_schema[schema], min(PER_SCHEMA, len(by_schema[schema])))]
    rng.shuffle(pool)
    pool = pool[:POOL_SIZE]
    args.out.write_text(
        "".join(json.dumps({"id": r["id"], "prompt": r["prompt"], "ddl": r["ddl"]}, ensure_ascii=False) + "\n" for r in pool),
        encoding="utf-8",
    )
    counts |= {"schemas_trained_on": len(trained), "scored_table_names": len(scored), "schemas_left": len(by_schema),
               "pool": len(pool), "pool_schemas": len({r["schema_id"] for r in pool})}  # fmt: skip
    print(json.dumps(dict(counts), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
