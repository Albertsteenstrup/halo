"""Score a model that a vLLM server serves on a math test file of 051 or a finance test file of 061; compare runs.

    python competition_ft/generality/math/eval_public.py --base-url http://127.0.0.1:8000/v1 --model <served name> \
        --items competition_ft/data/generality/math_public/math500_all.jsonl --output <run>.json
asks every item once per eval seed (42, 123, 456) at temperature 0.2 with 2,048 answer tokens, as modal_math.py does.
The output holds `correct` and the failure category per item and seed, and the mean and sd of the accuracy over seeds.
    python competition_ft/generality/math/eval_public.py --compare <base run>.json <model run>.json
prints the paired test of rule M3. Stdlib only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from math import comb
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.generality.finance import check as finance_check  # noqa: E402
from competition_ft.generality.math import check, check_math  # noqa: E402

EVAL_SEEDS = (42, 123, 456)
EVAL_TEMPERATURE = 0.2
MAX_TOKENS = 2048
CONCURRENCY = 64
RETRIES = 3

Complete = Callable[[list[dict[str, str]], int], dict[str, Any]]


def server_complete(
    base_url: str, model: str, max_tokens: int, timeout: float = 900.0, temperature: float = EVAL_TEMPERATURE
) -> Complete:
    """A function that sends one chat request with a seed and returns the reply's `text` and `finish_reason`."""
    url = base_url.rstrip("/") + "/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def complete(messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "n": 1,
            "temperature": temperature,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        for attempt in range(RETRIES):
            try:
                choice = json.loads(opener.open(request, timeout=timeout).read())["choices"][0]
                return {"text": choice["message"]["content"] or "", "finish_reason": choice["finish_reason"]}
            except OSError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(5)
        raise RuntimeError("unreachable")

    return complete


def score_item(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """`correct` and `category`: a finance item (`checker` is finance) by finance/check.py; a row of math500.py (it
    holds `decimals`) by the numeric checker, as experiment 046 scored it; any other item by check_math."""
    if item.get("checker") == "finance":
        result = finance_check.score(item, completion)
    elif "decimals" in item:
        result = check.score(item, completion)
    else:
        result = check_math.score(item, completion)
    return {"correct": bool(result["correct"]), "category": result["category"]}


def evaluate(
    items: Sequence[Mapping[str, Any]],
    complete: Complete,
    seeds: Sequence[int] = EVAL_SEEDS,
    concurrency: int = CONCURRENCY,
) -> list[dict[str, Any]]:
    """One record per seed and item, in that order: `id`, `seed`, `subject`, `level`, `correct`, `category`,
    `finish_reason`, the reference `answer` and the reply `text`."""
    jobs = [(seed, item) for seed in seeds for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        replies = list(pool.map(lambda job: complete(job[1]["messages"], job[0]), jobs))
    return [
        {
            "id": item["id"],
            "seed": seed,
            "subject": item.get("subject", item.get("family")),
            "level": item.get("level", item.get("difficulty")),
            **score_item(item, reply["text"]),
            "finish_reason": reply["finish_reason"],
            "answer": item["answer"],
            "text": reply["text"],
        }
        for (seed, item), reply in zip(jobs, replies, strict=True)
    ]


def _accuracy(records: Sequence[Mapping[str, Any]]) -> float:
    return round(sum(r["correct"] for r in records) / len(records), 4)


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accuracy per eval seed, its mean and sample sd over the seeds, and accuracy by subject and level over all
    seeds. The sd is None with one seed."""
    by_seed: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    groups: dict[str, dict[str, list[Mapping[str, Any]]]] = {"subject": defaultdict(list), "level": defaultdict(list)}
    for record in records:
        by_seed[record["seed"]].append(record)
        for key, group in groups.items():
            group[str(record[key])].append(record)
    per_seed = {
        str(seed): {
            "n": len(recs),
            "accuracy": _accuracy(recs),
            "no_answer": sum(r["category"] in ("no_answer", "unparsable") for r in recs),
            "truncated": sum(r["finish_reason"] == "length" for r in recs),
        }
        for seed, recs in sorted(by_seed.items())
    }
    accuracies = [s["accuracy"] for s in per_seed.values()]
    return {
        "items": len(records) // len(by_seed),
        "per_seed": per_seed,
        "accuracy_mean": round(statistics.mean(accuracies), 4),
        "accuracy_sd": round(statistics.stdev(accuracies), 4) if len(accuracies) > 1 else None,
        "categories": dict(Counter(r["category"] for r in records).most_common()),
        **{
            f"by_{key}": {name: _accuracy(recs) for name, recs in sorted(group.items())}
            for key, group in groups.items()
        },
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for `b` pairs only the first run got right and `c` only the second."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def paired_test(base: Sequence[Mapping[str, Any]], model: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare two runs of the same items and eval seeds.

    `pairs` tests every (item, seed) pair. `items` tests each item once, by which run got it right on more seeds:
    the three answers to one item are not independent, so this is the stricter reading. Raises when the runs do not
    hold the same (item, seed) pairs.
    """
    first = {(r["id"], r["seed"]): bool(r["correct"]) for r in base}
    second = {(r["id"], r["seed"]): bool(r["correct"]) for r in model}
    if first.keys() != second.keys():
        raise ValueError(f"the runs differ in {len(first.keys() ^ second.keys())} (item, seed) pairs")
    per_item: dict[str, int] = defaultdict(int)
    for key in first:
        per_item[key[0]] += second[key] - first[key]
    only_base = sum(first[k] and not second[k] for k in first)
    only_model = sum(second[k] and not first[k] for k in first)
    items_base = sum(diff < 0 for diff in per_item.values())
    items_model = sum(diff > 0 for diff in per_item.values())
    return {
        "items": len(per_item),
        "seeds": sorted({seed for _, seed in first}),
        "accuracy_base": round(sum(first.values()) / len(first), 4),
        "accuracy_model": round(sum(second.values()) / len(second), 4),
        "diff_pp": round(100 * (sum(second.values()) - sum(first.values())) / len(first), 2),
        "pairs": {
            "only_base_correct": only_base,
            "only_model_correct": only_model,
            "mcnemar_exact_p": mcnemar_exact(only_base, only_model),
        },
        "items_by_seeds_correct": {
            "base_better": items_base,
            "model_better": items_model,
            "mcnemar_exact_p": mcnemar_exact(items_base, items_model),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", help="the server's OpenAI address, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--model", help="served model name: the base model id or the adapter's name")
    parser.add_argument("--items", type=Path, help="a math or finance items file, e.g. gsm8k_test.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", default=",".join(str(s) for s in EVAL_SEEDS))
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="requests in flight at once")
    parser.add_argument("--temperature", type=float, default=EVAL_TEMPERATURE)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "MODEL"), help="two output files")
    args = parser.parse_args(argv)
    if args.compare:
        runs = [json.loads(path.read_text(encoding="utf-8"))["records"] for path in args.compare]
        print(json.dumps(paired_test(*runs), indent=1))  # noqa: T201
        return 0
    if not (args.base_url and args.model and args.items and args.output):
        parser.error("--base-url, --model, --items and --output are required for an eval run")
    data = args.items.read_bytes()
    items = [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    complete = server_complete(args.base_url, args.model, args.max_tokens, temperature=args.temperature)
    records = evaluate(items, complete, seeds, args.concurrency)
    result = {
        "model": args.model,
        "items_file": args.items.name,
        "items_sha256": hashlib.sha256(data).hexdigest(),
        "seeds": seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "summary": summarize(records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
