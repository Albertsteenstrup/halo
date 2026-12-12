"""Experiment 060: rows of a second stage that splices compiling options into the model's own failed answers.

A failed answer is cut right before the first identifier SQLite rejects. A proposal model that reads a diagnosis of the
failure writes short options from there, and an option's value is the share of its finished answers that SQLite
compiles on an empty database built from the prompt's DDL (SPLICE, arXiv:2611.34777, with tokens for turns). No gold
answer is read.

    VLLM_SERVER_URL=http://127.0.0.1:8000/v1 python -m competition_ft.uncloc.splice POOL ROWS_OUT --model NAME \
        --config TRAINING_CONFIG [--seed N] [--limit N] [--output REPORT]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sqlite3
import statistics
import sys
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from competition_ft.sql_verifier import execute_readonly_sql, extract_final_sql, is_single_readonly_statement
from competition_ft.uncloc.routed import option_mark

GROUP_SIZE, OPTIONS, CONTINUATIONS = 8, 3, 3
OPTION_SHARE = 0.3
ANSWER_TEMPERATURE, OPTION_TEMPERATURE = 0.2, 0.8
MAX_TOKENS = 1024
MAX_ROW_CHARS = 9000
_MAX_FAILED_SQL_CHARS = 1200
_VALUE_FLOOR = 1e-6
_KEYWORD_ALIASES = ("as", "by", "do", "if", "in", "is", "no", "of", "on", "or", "to", "all", "and", "end", "for",
                    "key", "not", "row", "set")  # fmt: skip
_AGGREGATES = ("avg", "count", "group_concat", "max", "min", "sum", "total")
_SOURCE = re.compile(r"\b(?:from|join)\s+([\w$]+|\"[^\"]+\"|`[^`]+`|\[[^\]]+\])(?:\s+(?:as\s+)?([A-Za-z_]\w*))?", re.I)
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_NAMES_THE_HINT = re.compile(
    r"exist|instead|assum|hypothetical|\bnote\b|schema|should|\bfix|correct|adjust|hint|diagnos", re.IGNORECASE
)
_NOT_AN_ALIAS = frozenset({
    "on", "where", "join", "left", "right", "inner", "outer", "cross", "natural", "full", "group", "order", "having",
    "limit", "union", "except", "intersect", "using", "window", "as",
})  # fmt: skip


def compile_verdict(ddl: str, sql: str) -> tuple[str, str] | None:
    """None when `sql` is one read-only statement that SQLite runs on an empty database built from `ddl`, else
    (kind, SQLite's message). The kinds are those of the eval."""
    readonly, reason = is_single_readonly_statement(sql)
    if not readonly:
        return "non_readonly", reason or "non-readonly SQL rejected"
    result = execute_readonly_sql(ddl, "", sql)
    if result.ok:
        return None
    return result.error_type or "runtime_error", str(result.error_message)


def final_sql(text: str) -> tuple[str, int] | None:
    """(the SQL the eval reads from the answer, where it starts in `text`), or None when the eval reads none."""
    sql = extract_final_sql(text)
    start = -1 if sql is None else text.rfind(sql)
    return None if start < 0 else (sql, start)


def _name_pattern(name: str, bare: bool) -> re.Pattern[str]:
    parts = [r"[\"`\[]?" + re.escape(part) + r"[\"`\]]?" for part in name.split(".")]
    return re.compile((r"(?<![\w.])" if bare else r"(?<!\w)") + r"\s*\.\s*".join(parts) + r"(?!\w)", re.I)


def _nested_call(sql: str, function: str) -> int | None:
    """Start of the first call of `function` that sits inside the brackets of an aggregate call."""
    open_calls: list[str] = []
    for found in re.finditer(r"([A-Za-z_]\w*)?\s*\(|\)", sql):
        if found.group(0) == ")":
            if open_calls:
                open_calls.pop()
            continue
        name = (found.group(1) or "").lower()
        if name == function.lower() and any(call in _AGGREGATES for call in open_calls):
            return found.start()
        open_calls.append(name)
    return None


def keyword_alias(sql: str) -> str | None:
    """An SQL keyword that the query uses as a table alias (`on.night_id`), or None."""
    for keyword in _KEYWORD_ALIASES:
        if re.search(rf"(?<![\w.]){keyword}\.\s*[\w\"`\[]", sql, re.I):
            return keyword
    return None


def resume_point(ddl: str, sql: str, message: str) -> int | None:
    """Where in `sql` the first identifier starts that SQLite rejects with `message`, or None when the message names
    nothing that the text holds."""
    for start, bare in (("no such column: ", True), ("no such table: ", False), ("ambiguous column name: ", True)):
        if message.startswith(start):
            name = message[len(start) :].strip()
            found = _name_pattern(name, bare and "." not in name).search(sql)
            return found.start() if found else None
    function = re.match(r"(?:misuse of (?:aggregate|window) function|no such function:) (\w+)", message)
    if function:
        nested = _nested_call(sql, function.group(1)) if message.startswith("misuse of aggregate") else None
        if nested is not None:
            return nested
        found = re.search(rf"(?<![\w.]){re.escape(function.group(1))}\s*\(", sql, re.I)
        return found.start() if found else None
    near = re.match(r'near "(.+)": syntax error$', message)
    if near:
        token = near.group(1)
        edge = r"(?<!\w)" + re.escape(token) + r"(?!\w)" if token[0].isalnum() else re.escape(token)
        for found in re.finditer(edge, sql):
            verdict = compile_verdict(ddl, sql[: found.end()])
            if verdict is not None and verdict[1] == message:
                return found.start()
    return None


def _tables(ddl: str) -> dict[str, tuple[str, list[str]]]:
    """{lower-case table name: (name, columns)} of the schema, as SQLite reads the DDL."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(ddl)
        names = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {
            name.lower(): (name, [row[1] for row in connection.execute(f'PRAGMA table_info("{name}")')])
            for name in names
        }
    finally:
        connection.close()


def _aliases(sql: str) -> dict[str, str]:
    """{lower-case alias or table name: table name} of the query's FROM and JOIN clauses."""
    names = {}
    for table, alias in _SOURCE.findall(sql):
        table = table.strip('"`[]')
        names[table.lower()] = table
        if alias and alias.lower() not in _NOT_AN_ALIAS:
            names[alias.lower()] = table
    return names


def diagnosis(ddl: str, sql: str, message: str) -> list[str]:
    """What the schema says about SQLite's message, as short sentences. Read from the DDL and the failed query only."""
    tables, aliases, lines = _tables(ddl), _aliases(sql), []
    used = {table.lower(): alias for alias, table in aliases.items() if alias != table.lower()}

    def where(column: str) -> list[str]:
        owners = [name for name, columns in tables.values() if column.lower() in (c.lower() for c in columns)]
        if not owners:
            return [f"No table has a column named {column}."]
        told = []
        for owner in owners[:3]:
            if owner.lower() in used:
                told.append(f"Column {column} is in table {owner}, which has the alias {used[owner.lower()]} here.")
            elif owner.lower() in aliases:
                told.append(f"Column {column} is in table {owner}.")
            else:
                told.append(f"Column {column} is in table {owner}, which this query does not read.")
        return told

    if message.startswith("no such column: "):
        name = message[len("no such column: ") :].strip()
        qualifier, _, column = name.rpartition(".")
        if qualifier:
            table = aliases.get(qualifier.lower())
            if table is None:
                lines.append(f"{qualifier} is not a table or an alias of this query.")
            elif table.lower() not in tables:
                lines.append(
                    f"{qualifier} is {table}, a subquery of this query: it has only the columns its SELECT lists."
                )
            else:
                lines.append(f"Alias {qualifier} is table {table}. Table {table} has no column {column}.")
                if not any(column.lower() in (c.lower() for c in cols) for _, cols in tables.values()):
                    lines.append(f"Columns of {table}: {', '.join(tables[table.lower()][1][:25])}.")
        lines += where(column)
        if not qualifier and lines == [f"No table has a column named {column}."]:
            lines.append(f"If {column} is an output name of this query, repeat its expression instead of the name.")
    elif message.startswith("no such table: "):
        lines.append(f"Tables of this schema: {', '.join(name for name, _ in list(tables.values())[:40])}.")
    elif message.startswith("ambiguous column name: "):
        column = message[len("ambiguous column name: ") :].strip()
        lines += where(column) + [f"Write {column} with the alias of its table."]
    elif message.startswith("misuse of aggregate"):
        lines.append(
            "An aggregate function may not stand inside another aggregate or in WHERE. For the larger or smaller of "
            "two values in one row use MAX(a, b) or MIN(a, b) with two arguments, or a CASE expression."
        )
    elif message.startswith("no such function: "):
        lines.append(f"SQLite has no function {message[len('no such function: ') :].strip()}.")
    keyword = keyword_alias(sql) if "syntax error" in message else None
    if keyword:
        lines.append(f"{keyword} is an SQL keyword and cannot be a table alias. Use another alias.")
    return lines


def hint_of(ddl: str, sql: str, kind: str, message: str) -> str:
    """What the proposal model and the hint teacher are told about a failed answer. Nothing from a gold answer."""
    shown = " ".join(sql.split())
    shown = shown[:_MAX_FAILED_SQL_CHARS] + "..." if len(shown) > _MAX_FAILED_SQL_CHARS else shown
    lines = [f"Model failure mode: {kind}.", f"SQLite diagnosis: {message}.", f"Failed SQL: {shown}"]
    told = diagnosis(ddl, sql, message)
    if told:
        lines.append("What the schema says: " + " ".join(told))
    return "\n".join(lines)


def names_the_hint(option: str) -> bool:
    """An option written with the diagnosis in the prompt is no target when a comment of it talks about the
    diagnosis ("-- this table does not exist in the schema")."""
    return any(_NAMES_THE_HINT.search(comment) for comment in _COMMENT.findall(option))


def option_weights(values: Sequence[float]) -> list[float]:
    """The weight of each option from its value (SPLICE §4.2): 0 for a value of 0; the others are standardized
    among themselves and passed through a softmax, so the kept options of one failed answer sum to 1."""
    kept = [value for value in values if value > 0]
    if not kept:
        return [0.0] * len(values)
    mean, spread = statistics.fmean(kept), statistics.pstdev(kept)
    scores = {
        index: math.exp((value - mean) / (spread + _VALUE_FLOOR)) for index, value in enumerate(values) if value > 0
    }
    total = sum(scores.values())
    return [scores.get(index, 0.0) / total for index in range(len(values))]


def option_row(
    item: Mapping[str, Any], prefix: str, option: str, weight: float, hint: str, tag: str
) -> dict[str, Any]:
    """A training row: the question, then the model's own answer up to the resume point and the option. The mark at
    the end carries the option's length without outer blanks and its weight; only the option's tokens train."""
    system, user = item["prompt"]
    return {
        "id": f"{item['id']}#{tag}",
        "messages": [
            system,
            user,
            {"role": "assistant", "content": prefix + option + option_mark(len(option.strip()), weight)},
        ],
        "answer": option,
        "privileged_solution": hint,
        "confidence": 1.0,
        "pass_rate_base": 0.0,
        "difficulty_bucket": "option",
        "diagnosis_category": "option",
        "domain": str(item.get("domain") or "sqale2"),
        "difficulty": str(item.get("difficulty") or "unknown"),
        "category": str(item.get("category") or "unknown"),
    }


class Server:
    """Chat completions of one served model, several samples per request."""

    def __init__(self, url: str, model: str, workers: int = 48):
        self.url, self.model, self.workers = url.rstrip("/") + "/chat/completions", model, workers

    def _one(self, request: Mapping[str, Any]) -> list[str]:
        body = {"model": self.model, "max_tokens": MAX_TOKENS, **request}
        if body["messages"][-1]["role"] == "assistant":
            body |= {"continue_final_message": True, "add_generation_prompt": False}
        data = json.dumps(body).encode()
        for attempt in range(3):
            try:
                call = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(call, timeout=900) as response:
                    return [choice["message"]["content"] or "" for choice in json.load(response)["choices"]]
            except OSError:
                if attempt == 2:
                    raise
        return []

    def sample(self, requests: Sequence[Mapping[str, Any]]) -> list[list[str]]:
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, requests))


def _hinted(messages: Sequence[Mapping[str, str]], hint: str) -> list[dict[str, str]]:
    turns = [dict(turn) for turn in messages]
    turns[-1]["content"] += hint
    return turns


def build_rows(items: Sequence[Mapping[str, Any]], server: Server, hint_template: str, seed: int):
    """(rows, counts) for one model: sample answers, cut one failed answer per question, splice options, value them."""
    rng, counts = random.Random(seed), Counter(questions=len(items))
    answers = server.sample([
        {"messages": item["prompt"], "n": GROUP_SIZE, "temperature": ANSWER_TEMPERATURE, "seed": seed} for item in items
    ])  # fmt: skip
    cuts = []
    for item, group in zip(items, answers, strict=True):
        failed = []
        for text in group:
            block = final_sql(text)
            verdict = ("format_missing", "no final SQL") if block is None else compile_verdict(item["ddl"], block[0])
            counts["answers"] += 1
            if verdict is not None:
                counts["answers_failed"] += 1
                counts[f"failed:{verdict[0]}"] += 1
                failed.append((text, block, verdict))
        counts["groups_all_failed"] += len(failed) == len(group)
        if not failed:
            continue
        counts["groups_with_a_failure"] += 1
        text, block, (kind, message) = rng.choice(failed)
        at = None if block is None else resume_point(item["ddl"], block[0], message)
        if at is None:
            counts["no_resume_point"] += 1
            continue
        prefix = text[: block[1] + at].rstrip()
        hint = hint_of(item["ddl"], block[0], kind, message)
        cap = max(4, math.ceil(OPTION_SHARE * len(text) / 3.5))
        cuts.append((item, prefix, text[len(prefix) :], hint, cap))
    proposals = server.sample([
        {"messages": [*_hinted(item["prompt"], hint_template.format(solution=hint)),
                      {"role": "assistant", "content": prefix}],
         "n": OPTIONS, "temperature": OPTION_TEMPERATURE, "max_tokens": cap, "seed": seed}
        for item, prefix, _, hint, cap in cuts
    ])  # fmt: skip
    spliced = []
    for (item, prefix, was, hint, _), group in zip(cuts, proposals, strict=True):
        for option in dict.fromkeys(text.rstrip() for text in group):
            counts["options"] += 1
            if not option.strip() or option.lstrip().startswith("<final_sql>"):
                counts["options_restarted_or_empty"] += 1
                continue
            if names_the_hint(option):
                counts["options_that_name_the_hint"] += 1
                continue
            end = option.find("</final_sql>")
            spliced.append(
                (item, prefix, was, hint, option if end < 0 else option[: end + len("</final_sql>")], end >= 0)
            )
    finishes = server.sample([
        {"messages": [*item["prompt"], {"role": "assistant", "content": prefix + option}],
         "n": CONTINUATIONS, "temperature": ANSWER_TEMPERATURE, "seed": seed}
        for item, prefix, _, _, option, done in spliced if not done
    ])  # fmt: skip
    finishes = iter(finishes)
    by_cut: dict[tuple[str, str], list] = {}
    for item, prefix, was, hint, option, done in spliced:
        finished = [""] if done else next(finishes)
        passed = 0
        for more in finished:
            text = prefix + option + more
            block = final_sql(text)
            passed += (
                "<final_sql>" not in more  # the eval would read that second block, not the block of the option
                and block is not None
                and "</final_sql>" in text
                and compile_verdict(item["ddl"], block[0]) is None
            )
        by_cut.setdefault((str(item["id"]), prefix), []).append((item, was, hint, option, passed / len(finished)))
    rows = []
    for (_, prefix), options in by_cut.items():
        weights = option_weights([value for *_, value in options])
        counts["groups_with_a_kept_option"] += any(weights)
        for index, ((item, was, hint, option, value), weight) in enumerate(zip(options, weights, strict=True)):
            counts[f"value:{value:.2f}"] += 1
            if not weight:
                continue
            row = option_row(item, prefix, option, weight, hint, f"option{index}")
            if sum(len(turn["content"]) for turn in row["messages"]) + len(hint) > MAX_ROW_CHARS:
                counts["rows_too_long"] += 1
                continue
            counts["rows"] += 1
            counts["rows_that_leave_the_failed_path"] += option.split()[:1] != was.split()[:1]
            rows.append(row)
    return rows, counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pool", type=Path, help="JSONL of questions: id, prompt (system and user message), ddl.")
    parser.add_argument("rows_out", type=Path)
    parser.add_argument("--model", required=True, help="Served name of the stage-1 adapter.")
    parser.add_argument("--config", type=Path, required=True, help="Training config: its sdpg_hint_template is used.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Use the first N questions only.")
    parser.add_argument("--output", type=Path, default=None, help="Also write the counts here, as an eval report.")
    args = parser.parse_args(argv)
    items = [json.loads(line) for line in args.pool.read_text(encoding="utf-8").splitlines() if line.strip()]
    server = Server(os.environ["VLLM_SERVER_URL"], args.model)
    hint_template = yaml.safe_load(args.config.read_text(encoding="utf-8"))["sdpg_hint_template"]
    rows, counts = build_rows(items[: args.limit], server, hint_template, args.seed)
    args.rows_out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    args.rows_out.with_suffix(".counts.json").write_text(json.dumps(dict(sorted(counts.items())), indent=1) + "\n")
    for name, count in sorted(counts.items()):
        sys.stderr.write(f"[splice] {args.model} {name}: {count}\n")
    if args.output is not None:
        report = {"multiseed": {"metrics": {name: {"mean": count} for name, count in counts.items()}}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
