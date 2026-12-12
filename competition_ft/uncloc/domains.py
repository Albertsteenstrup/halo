"""What a domain gives the steps: its training rows, one episode run and scored against the server, and the hint
the teacher prompt carries. Standard library only."""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from competition_ft import eval_vllm
from competition_ft.generality.math import check_math
from competition_ft.sql_env import DEFAULT_MAX_TURNS, SYSTEM_PROMPT_INTERACTIVE, SQLiteDualDBCore
from competition_ft.uncloc.artifacts import data_file

# `sdpg_hint_template` of the 036 config, which a test compares.
HINT_TEMPLATE = "\n[Diagnostic Reference]\n{solution}\nDo not mention this hint.\n"

# Sends a message list with a request seed; returns the reply's `text`, `token_ids`, `logprobs`, `finish_reason`
# and `prompt_tokens`.
Chat = Callable[[list[dict[str, str]], int], dict[str, Any]]


class Domain:
    """A domain's rows, its episode and its hint. An episode's `score` lies in [0, 1], and 1.0 means correct; both
    domains here score 0 or 1."""

    name: str
    max_tokens: int
    rows_file: str | None = None
    hint_template = HINT_TEMPLATE
    answer_field = "answer"
    solution_field = "privileged_solution"

    def load_rows(self, data_dir: Path | None, rows_file: str | None = None) -> list[dict[str, Any]]:
        """Every row of the training file: the hint rows, which get traces, then the rehearsal rows."""
        name = rows_file or self.rows_file
        if name is None:
            raise ValueError(f"the {self.name} domain has no default rows file: pass --rows-file")
        return eval_vllm.load_dataset_rows(str(data_file(name, data_dir)))

    def has_hint(self, row: dict[str, Any]) -> bool:
        """Whether Halo injects a hint for `row`: its privileged solution is not blank."""
        return bool(str(row.get(self.solution_field) or "").strip())

    def run_episode(self, row: dict[str, Any], seed: int, chat: Chat) -> dict[str, Any]:
        """One episode of `row`: `messages` (the full list), `turns` (each reply with the `message_index` of its
        assistant message), `score` and the checker's `grade`."""
        raise NotImplementedError


class SqlDomain(Domain):
    """DualDB-SQL in the interactive mode of the eval: up to 4 turns of `<probe_sql>` and one `<final_sql>`."""

    name = "sql"
    max_tokens = 1024
    rows_file = "diag_opsd_12dom_rehearse.jsonl"
    items_file = "train.jsonl"

    def load_rows(self, data_dir: Path | None, rows_file: str | None = None) -> list[dict[str, Any]]:
        """Each hint row also holds its task `item` (schema, both databases, gold SQL), matched by id."""
        rows = super().load_rows(data_dir, rows_file)
        items = {item["id"]: item for item in eval_vllm.load_dataset_rows(str(data_file(self.items_file, data_dir)))}
        return [{**row, "item": items[row["id"]]} if self.has_hint(row) else row for row in rows]

    def run_episode(self, row: dict[str, Any], seed: int, chat: Chat) -> dict[str, Any]:
        item = row["item"]
        core = SQLiteDualDBCore(max_turns=DEFAULT_MAX_TURNS)
        state = core.init_state(eval_vllm._extract_row_context(item))
        messages = eval_vllm._build_initial_messages(item, SYSTEM_PROMPT_INTERACTIVE)
        turns = []
        for turn in range(1, DEFAULT_MAX_TURNS + 1):
            reply = chat(messages, eval_vllm.derive_request_seed(seed, row["id"], turn))
            turns.append({"message_index": len(messages), **reply})
            messages.append({"role": "assistant", "content": reply["text"]})
            outcome = core.step(state, reply["text"])
            if outcome.done:
                break
            messages.append({"role": "user", "content": outcome.observation})
        grade = core.grade(state).grade_dict
        return {"messages": messages, "turns": turns, "score": float(grade["dual_exact"]), "grade": grade}


class MathDomain(Domain):
    """One turn, scored by the checker of the public math items. A row holds `reference`, the mapping
    `check_math.score` reads: `{"answer": <the reference final answer>}`."""

    name = "math"
    max_tokens = 2048

    def run_episode(self, row: dict[str, Any], seed: int, chat: Chat) -> dict[str, Any]:
        messages = [dict(message) for message in row["messages"] if message["role"] != "assistant"]
        reply = chat(messages, eval_vllm.derive_request_seed(seed, row["id"], 1))
        turns = [{"message_index": len(messages), **reply}]
        messages.append({"role": "assistant", "content": reply["text"]})
        grade = check_math.score(row["reference"], reply["text"])
        return {"messages": messages, "turns": turns, "score": float(grade["correct"]), "grade": grade}


DOMAINS: dict[str, Domain] = {domain.name: domain for domain in (SqlDomain(), MathDomain())}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every step shares: the domain, where its data is and where results go."""
    parser.add_argument("--domain", choices=sorted(DOMAINS), default="sql")
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Folder with the data files. Default: the public dataset."
    )
    parser.add_argument("--rows-file", default=None, help="Training rows file, when it is not the domain's default.")
    parser.add_argument("--out", type=Path, required=True, help="Folder for this run's results.")
