"""Score the model behind VLLM_SERVER_URL on DualDB-SQL items, with the settings of every reported DualDB number:
interactive mode, 4 turns, eval seeds 42, 123 and 456, temperature 0.2, 1,024 new tokens.

    VLLM_SERVER_URL=http://127.0.0.1:8000/v1 python competition_ft/eval_dualdb.py --model <served model name>

By default it scores the 312 held-out items, regenerated from code and checked against their sha256, so the
command needs no data file. `--dataset FILE` scores other items in the same JSONL format, for example new
items you write or `competition_ft/data_gen/build_fresh_items.py` builds. The score is
`multiseed.metrics.dual_db_exact` (mean and std over the three eval seeds) in the JSON report.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft import eval_vllm  # noqa: E402
from competition_ft.data_gen.build_sql_data import build_items, check_digest, jsonl_bytes  # noqa: E402

EVAL_ARGS = ["--mode", "interactive", "--max_turns", "4", "--seeds", "42,123,456", "--temperature", "0.2",
             "--max_tokens", "1024", "--max_workers", "32"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score a served model on DualDB-SQL items.")
    parser.add_argument("--model", required=True,
                        help="Name the server answers to: the base model id, the checkpoint path, or the adapter name.")
    parser.add_argument("--output", type=Path, default=None,
                        help="JSON report. Default: /tmp/dualdb_eval/<model, with / as __>.json")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N items: a rehearsal, not a result.")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Score the items in this JSONL file instead of the 312 held-out items.")
    args = parser.parse_args(argv)

    output = args.output or Path("/tmp/dualdb_eval") / (args.model.replace("/", "__") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset
    if dataset is None:
        dataset = output.with_name("eval.jsonl")
        data = jsonl_bytes(build_items()["eval.jsonl"])
        check_digest("eval.jsonl", data, dataset, check=True)
        dataset.write_bytes(data)

    limit = [] if args.limit is None else ["--limit", str(args.limit)]
    return eval_vllm.main(["--dataset", str(dataset), "--model", args.model, *EVAL_ARGS, *limit, "--output", str(output)])


if __name__ == "__main__":
    raise SystemExit(main())
