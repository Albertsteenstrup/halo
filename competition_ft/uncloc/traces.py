"""Step 1: sample episodes of every hint row from a vLLM server and score them, 3 per question and 3 more unless all
3 are correct. Each reply keeps its sampled token ids and their log-probs, which step 2 forces through the model.

    python -m competition_ft.uncloc.traces --out OUT                       # temperature 1.0, into OUT/traces/t1.0
    python -m competition_ft.uncloc.traces --out OUT --temperature 0.2     # the eval setting, into OUT/traces/t0.2
"""

import argparse
import concurrent.futures
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from competition_ft import eval_vllm
from competition_ft.uncloc.artifacts import LOG_FORMAT, Progress, question_path, write_json
from competition_ft.uncloc.domains import DOMAINS, Chat, Domain, add_arguments

logger = logging.getLogger(__name__)

FIRST_DRAW = 3
MAX_DRAW = 6
# A run stops when this many questions failed and none succeeded: the cause is the server or the request.
FAILURES_BEFORE_ABORT = 20
TOKEN_ID_PREFIX = "token_id:"


def default_seed(temperature: float) -> int:
    """The first sample seed of a temperature's set, so the two sets do not share their sampling noise."""
    return 51000 + round(temperature * 1000)


def sampled_tokens(choice: dict[str, Any]) -> tuple[list[int], list[float]]:
    """The ids and log-probs of the tokens the server sampled; raises when the reply does not carry them."""
    entries = (choice.get("logprobs") or {}).get("content")
    if entries is None or any(not entry["token"].startswith(TOKEN_ID_PREFIX) for entry in entries):
        raise RuntimeError(
            "The server's reply holds no sampled token ids. Step 2 needs them: serve with vLLM, which answers "
            "`logprobs` with `return_tokens_as_token_ids` by naming each token `token_id:<id>`."
        )
    ids = [int(entry["token"].removeprefix(TOKEN_ID_PREFIX)) for entry in entries]
    return ids, [round(float(entry["logprob"]), 4) for entry in entries]


def server_chat(base_url: str, model: str, temperature: float, max_tokens: int, timeout: float, retries: int) -> Chat:
    """A `Chat` on `base_url` that samples at `temperature` with no top-p or top-k."""
    url = f"{base_url}/chat/completions"

    def chat(messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "logprobs": True,
            "top_logprobs": 1,
            "return_tokens_as_token_ids": True,
        }
        response = eval_vllm._http_json(url, payload=payload, timeout=timeout, retries=retries)
        choice = response["choices"][0]
        token_ids, logprobs = sampled_tokens(choice)
        return {
            "text": eval_vllm._extract_completion_text(response),
            "token_ids": token_ids,
            "logprobs": logprobs,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": response["usage"]["prompt_tokens"],
            "request_seed": seed,
        }

    return chat


def draw_episodes(domain: Domain, row: dict[str, Any], seed: int, chat: Chat) -> list[dict[str, Any]]:
    """`FIRST_DRAW` episodes of `row`, and up to `MAX_DRAW` unless every one of the first scored 1.0."""
    episodes: list[dict[str, Any]] = []
    for sample in range(MAX_DRAW):
        if sample == FIRST_DRAW and all(episode["score"] == 1.0 for episode in episodes):
            break
        episodes.append({"sample": sample, "seed": seed + sample, **domain.run_episode(row, seed + sample, chat)})
    return episodes


def sample_question(
    domain: Domain, row: dict[str, Any], temperature: float, seed: int, chat: Chat, folder: Path
) -> None:
    """Draw the episodes of one question and write its file."""
    episodes = draw_episodes(domain, row, seed, chat)
    record = {
        "id": row["id"],
        "domain": row.get("domain", domain.name),
        "temperature": temperature,
        "n_drawn": len(episodes),
        "episodes": episodes,
    }
    write_json(question_path(folder, row["id"], ".json"), record)


def summarize(folder: Path) -> dict[str, Any]:
    """Counts over the question files of `folder`: how many episodes were drawn and how many were correct."""
    questions = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    scores = [episode["score"] for question in questions for episode in question["episodes"]]
    return {
        "questions": len(questions),
        "episodes": len(scores),
        "questions_by_episodes_drawn": dict(sorted(Counter(q["n_drawn"] for q in questions).items())),
        "correct_episodes": sum(score == 1.0 for score in scores),
        "mean_score": sum(scores) / len(scores) if scores else None,
        "questions_with_a_correct_episode": sum(any(e["score"] == 1.0 for e in q["episodes"]) for q in questions),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample and score episodes of every hint row from a vLLM server.")
    add_arguments(parser)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed of sample 0. Default: 51000 + 1000 x temperature."
    )
    parser.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=None, help="Served model name. Default: the server's first model.")
    parser.add_argument("--workers", type=int, default=48, help="Questions sampled at the same time.")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions: a smoke run.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    domain = DOMAINS[args.domain]
    rows = [row for row in domain.load_rows(args.data_dir, args.rows_file) if domain.has_hint(row)][: args.limit]
    folder = args.out / "traces" / f"t{args.temperature}"
    todo = [row for row in rows if not question_path(folder, row["id"], ".json").exists()]
    base_url = eval_vllm.normalize_base_url(args.base_url)
    model = args.model or eval_vllm.discover_model(base_url)
    seed = default_seed(args.temperature) if args.seed is None else args.seed
    chat = server_chat(base_url, model, args.temperature, domain.max_tokens, args.timeout, args.retries)
    logger.info(
        "%d questions, %d already done; model %s, temperature %s, sample seeds %d to %d",
        len(rows), len(rows) - len(todo), model, args.temperature, seed, seed + MAX_DRAW - 1,
    )  # fmt: skip

    progress = Progress("questions", len(rows), done=len(rows) - len(todo))
    failed: list[str] = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = {pool.submit(sample_question, domain, row, args.temperature, seed, chat, folder): row for row in todo}
    for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
        error = future.exception()
        if error is not None:
            failed.append(futures[future]["id"])
            logger.error("question %s failed and is left for the next run: %s", failed[-1], error)
            if len(failed) == done >= FAILURES_BEFORE_ABORT:
                pool.shutdown(cancel_futures=True)
                raise SystemExit(f"the first {done} questions all failed; last error: {error}")
        else:
            progress.step()
    pool.shutdown()

    summary = {**summarize(folder), "failed_this_run": sorted(failed)}
    write_json(folder.with_name(f"{folder.name}.summary.json"), summary)
    logger.info("%s", json.dumps(summary))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
