"""Deterministic generator of small Python function tasks for experiment 044 (stdlib only).

Each family draws its rules and constants from a seeded RNG, writes a plain-words spec, its own short gold solution
and 8-15 hidden tests whose expected outputs come from running that gold code. Training and held-out families are
disjoint in kind. `python items.py --out-dir DIR` writes `train_items.jsonl` and `heldout.jsonl`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Write a Python 3 function that meets the specification exactly, "
    "including every rule and edge case it states. Use only the standard library and do not read input or print. "
    "Reply with exactly one ```python code block that defines the function."
)
N_PER_FAMILY = 50
MIN_HIDDEN = 8
MAX_HIDDEN = 15
DIFFICULTY = {1: "easy", 2: "medium", 3: "hard"}


class Family(NamedTuple):
    name: str
    split: str
    twists: tuple[str, ...]
    params: Callable[[random.Random, set[str]], dict[str, Any]]
    spec: Callable[[dict[str, Any]], tuple[str, list[str]]]
    gold: Callable[[dict[str, Any]], str]
    inputs: Callable[[random.Random, dict[str, Any]], tuple[list[list[Any]], list[list[Any]]]]
    pitfall: str
    exclusive: tuple[tuple[str, str], ...] = ()
    raises: tuple[str, ...] = ()


def _code(*lines: str | None) -> str:
    return "\n".join(line for line in lines if line is not None)


def _if(flag: bool, *lines: str) -> list[str]:
    return list(lines) if flag else []


# ---------------------------------------------------------------- training families


def _rle_params(rng, tw):
    return {
        "entry": rng.choice(["encode_runs", "compress_runs", "pack_runs", "run_length_code"]),
        "max_run": rng.randint(3, 5) if "max_run" in tw else 0,
    }


def _rle_spec(p):
    tw, k = p["twists"], p["max_run"]
    rules = ["A run is a maximal block of consecutive equal characters; every character counts, spaces included."]
    if "case_fold" in tw:
        rules.append(
            "Letters are compared ignoring case, so 'aA' is one run of length 2; a run is written with the "
            "character that starts it."
        )
    else:
        rules.append("Characters are compared exactly, so 'a' and 'A' are different.")
    if "count_first" in tw:
        rules.append("Each run is written as its length followed by its character ('bbb' gives '3b').")
    else:
        rules.append("Each run is written as its character followed by its length ('bbb' gives 'b3').")
    if "omit_one" in tw:
        rules.append("A run of length 1 is written as the character alone, without a number.")
    if k:
        rules.append(
            f"A run longer than {k} is cut from left to right into pieces of {k} plus a shorter remainder, and "
            "each piece is written as a run of its own with the same character."
        )
    rules.append("The empty string gives the empty string.")
    return f"Write `{p['entry']}(s)`: compress the string `s` with run-length encoding and return the result.", rules


def _rle_gold(p):
    tw = p["twists"]
    eq = "s[j].lower() == s[i].lower()" if "case_fold" in tw else "s[j] == s[i]"
    count = '(str(k) if k > 1 else "")' if "omit_one" in tw else "str(k)"
    piece = f"{count} + s[i]" if "count_first" in tw else f"s[i] + {count}"
    if p["max_run"]:
        emit = [
            "        n = j - i",
            "        while n > 0:",
            f"            k = min(n, {p['max_run']})",
            f"            out.append({piece})",
            "            n -= k",
        ]
    else:
        emit = ["        k = j - i", f"        out.append({piece})"]
    return _code(
        f"def {p['entry']}(s):",
        "    out = []",
        "    i = 0",
        "    while i < len(s):",
        "        j = i",
        f"        while j < len(s) and {eq}:",
        "            j += 1",
        *emit,
        "        i = j",
        '    return "".join(out)',
    )


def _rle_inputs(rng, p):
    k = p["max_run"] or 4

    def text():
        out = ""
        for _ in range(rng.randint(3, 6)):
            c = rng.choice("abcxyz ")
            out += "".join(c.upper() if rng.random() < 0.3 else c for _ in range(rng.randint(1, k + 2)))
        return out

    typical = [[text()] for _ in range(8)]
    edge = [[""], ["q"], ["m" * k], ["m" * (k + 1)], ["z" * (2 * k + 1)], ["abab"], ["aAaAbB"], ["  xx y"], ["BBbbB c"]]
    return typical, edge


def _iv_params(rng, tw):
    return {
        "entry": rng.choice(["merge_slots", "merge_ranges", "combine_spans", "union_spans"]),
        "gap": rng.choice([-1, 1, 2]) if "join_rule" in tw else 0,
        "min_len": rng.randint(1, 3) if "min_length" in tw else 0,
    }


def _iv_spec(p):
    tw, g = p["twists"], p["gap"]
    rules = [
        "A pair may be given backwards, like [7, 2]; treat it as [2, 7]."
        if "reversed_pairs" in tw
        else "In every pair, start <= end.",
        "Sort the pairs by start, then by end, and walk through them keeping a current merged span.",
    ]
    if g == 0:
        rules.append(
            "A pair joins the current span when its start is less than or equal to the current end, so [1, 3] and "
            "[3, 5] become [1, 5]; otherwise it begins a new span."
        )
    elif g == -1:
        rules.append(
            "A pair joins the current span only when its start is strictly less than the current end, so [1, 3] "
            "and [3, 5] stay apart; otherwise it begins a new span."
        )
    else:
        rules.append(
            f"A pair joins the current span when its start is at most the current end plus {g}, so [1, 3] and "
            f"[{3 + g}, 9] become [1, 9]; otherwise it begins a new span."
        )
    rules.append("Joining sets the current end to the larger of the two ends.")
    if "with_count" in tw:
        rules.append(
            "Return each merged span as [start, end, count], where count is the number of input pairs it took in."
        )
    else:
        rules.append("Return each merged span as [start, end].")
    if p["min_len"]:
        rules.append(f"Leave out merged spans whose length (end - start) is less than {p['min_len']}.")
    rules.append("No pairs give an empty result.")
    intro = (
        f"Write `{p['entry']}(spans)`: `spans` is a list of [start, end] integer pairs in any order. Merge them "
        "and return the merged spans."
    )
    return intro, rules


def _iv_gold(p):
    tw, count = p["twists"], "with_count" in p["twists"]
    if "reversed_pairs" in tw:
        pairs = "sorted([min(a, b), max(a, b)] for a, b in spans)"
    else:
        pairs = "sorted([a, b] for a, b in spans)"
    cond = {0: "a <= merged[-1][1]", -1: "a < merged[-1][1]"}.get(p["gap"], f"a <= merged[-1][1] + {p['gap']}")
    ret = f"[m for m in merged if m[1] - m[0] >= {p['min_len']}]" if p["min_len"] else "merged"
    return _code(
        f"def {p['entry']}(spans):",
        f"    pairs = {pairs}",
        "    merged = []",
        "    for a, b in pairs:",
        f"        if merged and {cond}:",
        "            merged[-1][1] = max(merged[-1][1], b)",
        *_if(count, "            merged[-1][2] += 1"),
        "        else:",
        "            merged.append([a, b, 1])" if count else "            merged.append([a, b])",
        f"    return {ret}",
    )


def _iv_inputs(rng, p):
    rev = "reversed_pairs" in p["twists"]

    def pair():
        a = rng.randint(-5, 30)
        b = a + rng.randint(0, 6)
        return [b, a] if rev and a != b and rng.random() < 0.3 else [a, b]

    typical = [[[pair() for _ in range(rng.randint(3, 6))]] for _ in range(8)]
    edge = [
        [[]],
        [[[5, 5]]],
        [[[1, 3], [3, 5]]],
        [[[4, 6], [1, 3]]],
        [[[1, 3], [5, 8]]],
        [[[1, 10], [2, 3], [4, 5]]],
        [[[-5, -1], [-3, 2]]],
        [[[2, 4], [2, 4], [9, 9]]],
        [[[0, 2], [6, 7], [3, 4]]],
    ]
    if rev:
        edge.append([[[7, 2], [1, 3], [12, 9]]])
    return typical, edge


def _win_params(rng, tw):
    p = {"entry": rng.choice(["best_window", "peak_window", "max_block_sum", "busiest_stretch"])}
    if "return_index" in tw:
        p["tie"] = rng.choice(["first", "last"])
    if "short_input" in tw:
        p["sentinel"] = rng.choice([None, -1])
    if "cap" in tw:
        p["cap"] = rng.randint(5, 9)
    return p


def _win_spec(p):
    tw = p["twists"]
    rules = ["Values may be negative."]
    if "clamp_negatives" in tw:
        rules.append("When summing a block, a negative value counts as 0.")
    if "cap" in p:
        rules.append(f"When summing a block, a value above {p['cap']} counts as {p['cap']}.")
    if "return_index" in tw:
        which = "smallest" if p["tie"] == "first" else "largest"
        rules.append(
            "Return the start index of the block with the largest sum; if several blocks share the largest sum, "
            f"return the {which} of their start indexes."
        )
    else:
        rules.append("Return the largest block sum.")
    if "short_input" in tw:
        rules.append(f"If `values` has fewer than k elements, return {p['sentinel']!r}.")
    else:
        rules.append("`values` always has at least k elements.")
    intro = (
        f"Write `{p['entry']}(values, k)`: `values` is a list of integers and `k` is a positive integer. Look at "
        "every block of k consecutive elements of `values`."
    )
    return intro, rules


def _win_gold(p):
    tw = p["twists"]
    clamp, cap, index, short = "clamp_negatives" in tw, p.get("cap"), "return_index" in tw, "short_input" in tw
    if clamp and cap is not None:
        expr = f"min(max(v, 0), {cap})"
    elif clamp:
        expr = "max(v, 0)"
    elif cap is not None:
        expr = f"min(v, {cap})"
    else:
        expr = None
    seq = "vals" if expr else "values"
    better = "total >= best" if p.get("tie") == "last" else "total > best"
    return _code(
        f"def {p['entry']}(values, k):",
        *_if(short, "    if len(values) < k:", f"        return {p.get('sentinel')!r}"),
        *_if(expr is not None, f"    vals = [{expr} for v in values]"),
        "    best = None",
        *_if(index, "    best_i = None"),
        f"    for i in range(len({seq}) - k + 1):",
        f"        total = sum({seq}[i:i + k])",
        f"        if best is None or {better}:",
        "            best, best_i = total, i" if index else "            best = total",
        f"    return {'best_i' if index else 'best'}",
    )


def _win_inputs(rng, p):
    typical = []
    for _ in range(8):
        typical.append([[rng.randint(-9, 12) for _ in range(rng.randint(5, 10))], rng.randint(2, 4)])
    edge = [
        [[-3, -1, -2], 2],
        [[1, 2, 1, 2, 1], 2],
        [[4], 1],
        [[2, 7, 1], 3],
        [[-5, 4, -5, 4, -5], 3],
        [[0, 0, 0, 0], 2],
        [[15, -20, 15, 1], 1],
        [[3, 3, 3, 3], 3],
    ]
    if "short_input" in p["twists"]:
        edge += [[[], 1], [[5, 1], 3]]
    return typical, edge


_TW_VOCAB = ["apple", "beta", "cat", "dog", "echo", "fig", "go", "hat", "ink", "jam", "kit", "map", "net", "ox"]
_TW_STOP = ["the", "a", "of", "and", "to", "in"]


def _tw_params(rng, tw):
    p = {"entry": rng.choice(["top_words", "frequent_terms", "common_tokens", "hot_words"])}
    p["tie"] = rng.choice(["alpha", "first"])
    if "stopwords" in tw:
        p["stop"] = sorted(rng.sample(_TW_STOP, 3))
    if "min_len" in tw:
        p["min_len"] = rng.randint(3, 4)
    return p


def _tw_spec(p):
    tw = p["twists"]
    rules = ["Words are the pieces of `text` split on whitespace."]
    if "strip_punct" in tw:
        rules.append(
            "Remove any of the characters . , ; : ! ? from both ends of each word, and skip a word that becomes "
            "empty; other characters stay."
        )
    else:
        rules.append("Punctuation is part of a word, so 'cat' and 'cat,' are different words.")
    if "case_fold" in tw:
        rules.append("Words that differ only in letter case are the same word; report it in lowercase.")
    else:
        rules.append("Case matters, so 'Cat' and 'cat' are different words.")
    if "stop" in p:
        rules.append(f"Skip the words {', '.join(repr(w) for w in p['stop'])} (checked after the rules above).")
    if "min_len" in p:
        rules.append(f"Skip words shorter than {p['min_len']} characters (measured after the rules above).")
    if p["tie"] == "alpha":
        rules.append("Words with equal counts are ordered alphabetically by plain string comparison.")
    else:
        rules.append("Words with equal counts are ordered by where they first appear in `text`.")
    rules.append("If fewer than k distinct words are left, return them all; k may be 0.")
    intro = (
        f"Write `{p['entry']}(text, k)`: count the words in `text` and return the k most frequent as a list of "
        "[word, count] pairs, most frequent first."
    )
    return intro, rules


def _tw_gold(p):
    tw = p["twists"]
    skips = []
    if "strip_punct" in tw:
        skips.append("not word")
    if "stop" in p:
        skips.append(f"word in {tuple(p['stop'])!r}")
    if "min_len" in p:
        skips.append(f"len(word) < {p['min_len']}")
    key = "lambda w: (-counts[w], w)" if p["tie"] == "alpha" else "lambda w: -counts[w]"
    return _code(
        f"def {p['entry']}(text, k):",
        "    counts = {}",
        "    for word in text.split():",
        *_if("strip_punct" in tw, '        word = word.strip(".,;:!?")'),
        *_if("case_fold" in tw, "        word = word.lower()"),
        *_if(bool(skips), f"        if {' or '.join(skips)}:", "            continue"),
        "        counts[word] = counts.get(word, 0) + 1",
        f"    ranked = sorted(counts, key={key})",
        "    return [[w, counts[w]] for w in ranked[:k]]",
    )


def _tw_inputs(rng, p):
    words = rng.sample(_TW_VOCAB, 5) + (p.get("stop") or rng.sample(_TW_STOP, 2))

    def token():
        w = rng.choice(words)
        if rng.random() < 0.25:
            w = w.capitalize()
        if rng.random() < 0.2:
            w += rng.choice(",.!?;")
        return w

    typical = [[" ".join(token() for _ in range(rng.randint(8, 15))), rng.randint(1, 4)] for _ in range(8)]
    stop = (p.get("stop") or ["the"])[0]
    edge = [
        ["", 3],
        ["dog cat dog cat", 0],
        ["fig go fig", 10],
        ["Cat cat CAT dog", 2],
        ["ink, ink. ink! map map", 2],
        ["!!! ?? hat", 2],
        [f"{stop} {stop} {stop} jam jam kit", 2],
        ["ox ox ox apple apple", 2],
        ["echo beta echo beta net", 3],
        ["map ink map ink", 1],
        ["kit  jam\tkit\njam map", 3],
    ]
    return typical, edge


_GRP_KEYS = ["dept", "team", "region", "category", "owner", "city"]
_GRP_VALS = ["amount", "cost", "hours", "points", "units", "score"]
_GRP_GROUPS = ["north", "south", "east", "west", "core", "ops"]


def _grp_params(rng, tw):
    p = {
        "entry": rng.choice(["totals_by", "sum_by_group", "group_amounts", "rollup"]),
        "key": rng.choice(_GRP_KEYS),
        "val": rng.choice(_GRP_VALS),
    }
    if "min_count" in tw:
        p["min_count"] = rng.randint(2, 3)
    return p


def _grp_spec(p):
    tw, k, v = p["twists"], p["key"], p["val"]
    rules = []
    if "skip_missing" in tw:
        rules.append(f"Skip a record that has no '{k}' key, or whose '{v}' is missing or None.")
    else:
        rules.append(f"Every record has a string '{k}' and an integer '{v}'.")
    if "key_normalize" in tw:
        rules.append(
            f"'{k}' values are grouped ignoring case and surrounding spaces; report each group under its stripped "
            "lowercase form."
        )
    else:
        rules.append(f"'{k}' values are grouped exactly as written (case and spaces matter).")
    if "min_count" in p:
        rules.append(f"Leave out groups with fewer than {p['min_count']} records (after skipping).")
    if "mean" in tw:
        rules.append(f"Report each group's mean '{v}', rounded with round(x, 2), instead of its total.")
    rules.append(
        "Return a list of [group, value] pairs sorted by value from largest to smallest; equal values are ordered "
        "by group name in plain string order."
    )
    rules.append("No records give an empty result.")
    intro = (
        f"Write `{p['entry']}(records)`: `records` is a list of dicts. Add up the '{v}' field for each value of "
        f"the '{k}' field."
    )
    return intro, rules


def _grp_gold(p):
    tw, k, v = p["twists"], p["key"], p["val"]
    counted = "mean" in tw or "min_count" in p
    value = "round(totals[g] / counts[g], 2)" if "mean" in tw else "totals[g]"
    keep = f" if counts[g] >= {p['min_count']}" if "min_count" in p else ""
    return _code(
        f"def {p['entry']}(records):",
        "    totals = {}",
        *_if(counted, "    counts = {}"),
        "    for rec in records:",
        *_if("skip_missing" in tw, f'        if "{k}" not in rec or rec.get("{v}") is None:', "            continue"),
        f'        group = rec["{k}"].strip().lower()' if "key_normalize" in tw else f'        group = rec["{k}"]',
        f'        totals[group] = totals.get(group, 0) + rec["{v}"]',
        *_if(counted, "        counts[group] = counts.get(group, 0) + 1"),
        f"    rows = [[g, {value}] for g in totals{keep}]",
        "    rows.sort(key=lambda r: (-r[1], r[0]))",
        "    return rows",
    )


def _grp_inputs(rng, p):
    k, v, skip = p["key"], p["val"], "skip_missing" in p["twists"]
    groups = rng.sample(_GRP_GROUPS, 3)

    def rec():
        g = rng.choice(groups)
        roll = rng.random()
        if roll < 0.25:
            g = g.upper() if rng.random() < 0.5 else g.capitalize()
        elif roll < 0.35:
            g = f" {g} "
        d = {k: g, v: rng.randint(-5, 40)}
        if skip and rng.random() < 0.2:
            bad = rng.choice(["no_key", "no_val", "none_val"])
            if bad == "no_key":
                del d[k]
            elif bad == "no_val":
                del d[v]
            else:
                d[v] = None
        return d

    typical = [[[rec() for _ in range(rng.randint(4, 9))]] for _ in range(8)]
    edge = [
        [[]],
        [[{k: "a", v: 5}, {k: "b", v: 5}, {k: "c", v: 7}]],
        [[{k: "North", v: 3}, {k: "north", v: 4}, {k: " north", v: 1}]],
        [[{k: "x", v: -4}, {k: "y", v: 0}]],
        [[{k: "solo", v: 9}, {k: "pair", v: 2}, {k: "pair", v: 3}] + [{k: "trio", v: 1}] * 3],
        [[{k: "m", v: 1}, {k: "m", v: 2}]],
        [[{k: "p", v: 1}, {k: "p", v: 1}, {k: "p", v: 2}]],
    ]
    if skip:
        edge.append([[{k: "a", v: None}, {v: 3}, {k: "a"}, {k: "b", v: 2}, {k: "b", v: 2}]])
    return typical, edge


_BR_PAIRS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")]


def _br_params(rng, tw):
    return {
        "entry": rng.choice(["max_depth", "nesting_level", "bracket_depth", "deepest_nest"]),
        "pairs": [list(_BR_PAIRS[i]) for i in sorted(rng.sample(range(4), 2))],
        "sentinel": rng.choice([-1, None]),
    }


def _br_spec(p):
    tw, s = p["twists"], p["sentinel"]
    listed = " and ".join(f"'{o}' with '{c}'" for o, c in p["pairs"])
    others = [ch for pair in _BR_PAIRS if list(pair) not in p["pairs"] for ch in pair]
    rules = [
        f"Only {listed} count as brackets; every other character is ignored, including the symbols "
        f"{', '.join(repr(ch) for ch in others)}.",
        "An opening bracket raises the level by one and a closing bracket lowers it by one; return the highest "
        "level reached, or 0 if there are no brackets.",
    ]
    loose = "loose_types" in tw
    if loose:
        rules.append(
            "Bracket types need not match: a closing bracket closes whatever bracket was opened most recently."
        )
    else:
        rules.append(
            "A closing bracket must be of the same type as the most recently opened bracket that is still open."
        )
    mismatch = "" if loose else "a closing bracket of the wrong type, "
    rules.append(
        f"If the brackets are unbalanced (a closing bracket with nothing open, {mismatch}or a bracket still open at "
        f"the end), return {s!r}."
    )
    if "quotes" in tw:
        rules.append(
            'Everything between a pair of double quotes (") is ignored, brackets included; if a quote is never '
            "closed, the rest of the string is ignored (brackets opened before it are still open)."
        )
    if "escape" in tw:
        what = "a bracket or a quote, also inside quotes" if "quotes" in tw else "a bracket"
        rules.append(f"A backslash makes the next character ordinary: it is not {what}.")
    return f"Write `{p['entry']}(s)`: return the deepest nesting level of brackets in the string `s`.", rules


def _br_gold(p):
    tw, s = p["twists"], p["sentinel"]
    opens = "".join(o for o, _ in p["pairs"])
    closes = "".join(c for _, c in p["pairs"])
    match = {c: o for o, c in p["pairs"]}
    branches: list[tuple[str, list[str]]] = []
    if "escape" in tw:
        branches += [("escaped", ["escaped = False"]), ('c == "\\\\"', ["escaped = True"])]
    if "quotes" in tw:
        branches += [("c == '\"'", ["in_quote = not in_quote"]), ("in_quote", ["continue"])]
    branches.append((f"c in {opens!r}", ["stack.append(c)", "deepest = max(deepest, len(stack))"]))
    if "loose_types" in tw:
        branches.append((f"c in {closes!r}", ["if not stack:", f"    return {s!r}", "stack.pop()"]))
    else:
        branches.append(("c in match", ["if not stack or stack.pop() != match[c]:", f"    return {s!r}"]))
    body = []
    for i, (cond, lines) in enumerate(branches):
        body.append(f"        {'if' if i == 0 else 'elif'} {cond}:")
        body += [f"            {line}" for line in lines]
    return _code(
        f"def {p['entry']}(s):",
        *_if("loose_types" not in tw, f"    match = {match!r}"),
        "    stack = []",
        "    deepest = 0",
        *_if("quotes" in tw, "    in_quote = False"),
        *_if("escape" in tw, "    escaped = False"),
        "    for c in s:",
        *body,
        f"    return {s!r} if stack else deepest",
    )


def _br_inputs(rng, p):
    (o1, c1), (o2, c2) = p["pairs"]
    others = "".join(ch for pair in _BR_PAIRS if list(pair) not in p["pairs"] for ch in pair)

    def balanced(depth):
        if depth == 0 or rng.random() < 0.25:
            return rng.choice(["x", "ab", "1", " ", ""])
        o, c = rng.choice(p["pairs"])
        tail = balanced(depth - 1) if rng.random() < 0.4 else ""
        return o + balanced(depth - 1) + c + tail

    typical = []
    for i in range(8):
        s = balanced(rng.randint(1, 4))
        if rng.random() < 0.5:
            pos = rng.randint(0, len(s))
            s = s[:pos] + rng.choice(others) + s[pos:]
        if i % 4 == 3:
            s = s + rng.choice([c1, c2, o1])
        typical.append([s])
    edge = [
        [""],
        ["plain text"],
        [c1 + o1],
        [o1 + o1 + "x" + c1 + c1],
        [o1 + c2],
        [o1 + o1],
        [others],
        [o1 + o2 + c2 + c1 + o1 + c1],
        [f'{o1}"{o1}"{c1}'],
        [f'{o1}"{c1}'],
        [f"\\{o1}{o1}{c1}"],
        [f"{o1}\\{c1}{c1}"],
    ]
    return typical, edge


def _chunk_params(rng, tw):
    p = {"entry": rng.choice(["chunk", "batches", "split_every", "group_items"]), "last": "keep"}
    if "last_rule" in tw:
        p["last"] = rng.choice(["drop", "pad"])
        if p["last"] == "pad":
            p["fill"] = rng.choice([None, 0, "-"])
    if "stride" in tw:
        p["step"] = rng.randint(1, 4)
    return p


def _chunk_spec(p):
    tw = p["twists"]
    if "step" in p:
        s = p["step"]
        rules = [
            f"Chunks start at positions 0, {s}, {2 * s}, ... (every {s} elements) as long as the start is less than "
            "len(items), so chunks can overlap or skip elements."
        ]
    else:
        rules = ["Chunks start at positions 0, size, 2*size, ... and do not overlap."]
    rules.append(
        {
            "keep": "A chunk that runs past the end of `items` keeps only the elements that exist.",
            "drop": "A chunk that would run past the end of `items` is left out.",
            "pad": f"A chunk that runs past the end of `items` is filled up to `size` elements with {p.get('fill')!r}.",
        }[p["last"]]
    )
    rules.append("If size is less than 1, raise ValueError." if "invalid_size" in tw else "size is at least 1.")
    rules.append("An empty `items` gives [].")
    intro = (
        f"Write `{p['entry']}(items, size)`: split the list `items` into chunks of `size` elements, keeping order, "
        "and return the list of chunks."
    )
    return intro, rules


def _chunk_gold(p):
    return _code(
        f"def {p['entry']}(items, size):",
        *_if(
            "invalid_size" in p["twists"],
            "    if size < 1:",
            '        raise ValueError("size must be at least 1")',
        ),
        "    chunks = []",
        f"    for start in range(0, len(items), {p.get('step', 'size')}):",
        "        chunk = items[start:start + size]",
        *_if(p["last"] == "drop", "        if len(chunk) < size:", "            continue"),
        *_if(p["last"] == "pad", f"        chunk = chunk + [{p.get('fill')!r}] * (size - len(chunk))"),
        "        chunks.append(chunk)",
        "    return chunks",
    )


def _chunk_inputs(rng, p):
    typical = []
    for _ in range(8):
        n = rng.randint(3, 10)
        items = [rng.randint(0, 9) for _ in range(n)] if rng.random() < 0.6 else list("abcdefghij"[:n])
        typical.append([items, rng.randint(2, 4)])
    edge = [
        [[], 3],
        [[1, 2, 3], 5],
        [[1, 2, 3, 4], 2],
        [[1, 2, 3, 4, 5], 2],
        [["a", "b", "c"], 1],
        [[7, 8, 9], 3],
        [[1, 2, 3, 4, 5, 6, 7], 3],
    ]
    if "invalid_size" in p["twists"]:
        edge += [[[1, 2], 0], [[1, 2, 3], -2]]
    return typical, edge


def _dd_params(rng, tw):
    return {"entry": rng.choice(["dedupe", "unique_items", "drop_repeats", "distinct"])}


def _dd_spec(p):
    tw = p["twists"]
    rules = []
    if "skip_blank" in tw:
        rules.append("First drop every string that is empty or only whitespace; the rules below apply to the rest.")
    if "normalize" in tw:
        rules.append(
            "Two strings count as equal when they match after stripping surrounding spaces and lowercasing; kept "
            "strings are returned exactly as they appear in `words`."
        )
    else:
        rules.append("Two strings count as equal only when they are identical (case and spaces matter).")
    adjacent, last = "adjacent_only" in tw, "keep_last" in tw
    if adjacent:
        rules.append(
            "A string is a repeat only when it equals the string directly before it; an equal string that comes "
            "back later, after a different one, is not a repeat."
        )
        rules.append(f"From each block of consecutive equal strings keep the {'last' if last else 'first'} one.")
    elif last:
        rules.append(
            "From each group of equal strings keep the last one; the result is ordered by the positions of the "
            "kept strings."
        )
    else:
        rules.append("From each group of equal strings keep the first one, in the original order.")
    return f"Write `{p['entry']}(words)`: remove repeated strings from the list `words` and return a new list.", rules


def _dd_gold(p):
    tw = p["twists"]
    norm, last = "normalize" in tw, "keep_last" in tw
    key = "key" if norm else "w"
    key_line = ["        key = w.strip().lower()"] if norm else []
    head = [f"def {p['entry']}(words):", *_if("skip_blank" in tw, "    words = [w for w in words if w.strip()]")]
    if "adjacent_only" in tw:
        return _code(
            *head,
            "    out = []",
            "    last = None",
            "    for w in words:",
            *key_line,
            f"        if out and {key} == last:",
            *_if(last, "            out[-1] = w"),
            "            continue",
            "        out.append(w)",
            f"        last = {key}",
            "    return out",
        )
    return _code(
        *head,
        "    seen = set()",
        "    out = []",
        f"    for w in {'reversed(words)' if last else 'words'}:",
        *key_line,
        f"        if {key} not in seen:",
        f"            seen.add({key})",
        "            out.append(w)",
        f"    return {'out[::-1]' if last else 'out'}",
    )


def _dd_inputs(rng, p):
    vocab = ["red", "blue", "green", "gold", "teal"]

    def token():
        w = rng.choice(vocab)
        roll = rng.random()
        if roll < 0.2:
            w = w.capitalize()
        elif roll < 0.3:
            w = f" {w}"
        elif roll < 0.38:
            w = rng.choice(["", "  "])
        return w

    typical = [[[token() for _ in range(rng.randint(5, 10))]] for _ in range(8)]
    edge = [
        [[]],
        [["x", "x", "x"]],
        [["a", "A", " a "]],
        [["", "  ", "x", ""]],
        [["x", "y", "x"]],
        [["b", "a", "b", "a"]],
        [["Red", "red", "blue", "RED"]],
        [["one"]],
    ]
    return typical, edge


def _cz_params(rng, tw):
    return {"entry": rng.choice(["rotate_text", "shift_letters", "caesar", "cipher_shift"])}


def _cz_spec(p):
    tw = p["twists"]
    rules = [
        "Only the ASCII letters a-z and A-Z change, and they keep their case; every other character, accented "
        "letters included, stays as it is.",
        "A letter moves forward by `shift` places, wrapping from z back to a; `shift` may be negative or larger "
        "than 26.",
    ]
    prog, alt = "progressive" in tw, "alternate" in tw
    if prog and alt:
        rules.append(
            "Number the letters of `text` from 0, counting letters only. Letter number i moves by shift + i places, "
            "forward when i is even and backward when i is odd."
        )
    elif prog:
        rules.append(
            "Number the letters of `text` from 0, counting letters only: letter number i moves by shift + i places."
        )
    elif alt:
        rules.append(
            "Number the letters of `text` from 0, counting letters only: a letter with an odd number moves backward "
            "by `shift` places instead of forward."
        )
    if "digits" in tw:
        rules.append(
            "Digits 0-9 also move forward by `shift` places, wrapping from 9 back to 0; digits are not counted as "
            "letters."
        )
    return f"Write `{p['entry']}(text, shift)`: return `text` with its letters rotated through the alphabet.", rules


def _cz_gold(p):
    tw = p["twists"]
    prog, alt = "progressive" in tw, "alternate" in tw
    counted = prog or alt
    step = "step" if counted else "shift"
    return _code(
        f"def {p['entry']}(text, shift):",
        "    out = []",
        *_if(counted, "    n = 0"),
        "    for c in text:",
        '        if "a" <= c <= "z" or "A" <= c <= "Z":',
        '            base = ord("a") if c.islower() else ord("A")',
        *_if(counted, f"            step = {'shift + n' if prog else 'shift'}"),
        *_if(alt, "            if n % 2 == 1:", "                step = -step"),
        f"            out.append(chr(base + (ord(c) - base + {step}) % 26))",
        *_if(counted, "            n += 1"),
        *_if("digits" in tw, '        elif "0" <= c <= "9":', "            out.append(str((int(c) + shift) % 10))"),
        "        else:",
        "            out.append(c)",
        '    return "".join(out)',
    )


def _cz_inputs(rng, p):
    words = ["Hello", "world", "abc", "xyz", "Zebra", "quiz", "Python3", "a1b2", "Mixed-Case"]
    typical = []
    for _ in range(8):
        text = " ".join(rng.sample(words, rng.randint(2, 3))) + rng.choice(["", "!", "?", "."])
        typical.append([text, rng.randint(-30, 30)])
    edge = [
        ["", 5],
        ["Zz", 1],
        ["abc", 26],
        ["a", -1],
        ["Hello, World!", 53],
        ["héllo wörld", 3],
        ["a1b9", 2],
        ["Mix 0 9", -12],
    ]
    return typical, edge


def _fl_params(rng, tw):
    p = {"entry": rng.choice(["flatten", "unnest", "flat_list", "spread_out"])}
    if "max_depth" in tw:
        p["depth"] = rng.randint(1, 2)
    return p


def _fl_spec(p):
    tw = p["twists"]
    rules = ["Elements are integers, strings, None or lists; a string is one element and is never split."]
    if "depth" in p:
        d = p["depth"]
        rules.append(
            "A list directly inside `items` is at depth 1, a list inside that at depth 2, and so on. Only lists at "
            f"depth {d} or less are opened; a deeper list is copied into the result unchanged, as one element."
        )
    else:
        rules.append("Lists at every depth are opened.")
    if "skip_none" in tw:
        note = " (a list copied unchanged keeps its None values)" if "depth" in p else ""
        rules.append(f"Drop None values met while flattening{note}.")
    else:
        rules.append("None values are kept like any other element.")
    if "empty_zero" in tw:
        rules.append("An empty list that is opened adds a single 0 to the result.")
    else:
        rules.append("An empty list adds nothing.")
    intro = (
        f"Write `{p['entry']}(items)`: flatten the nested list `items` into a single list, keeping left-to-right "
        "order."
    )
    return intro, rules


def _fl_gold(p):
    tw, depth = p["twists"], "depth" in p
    return _code(
        f"def {p['entry']}(items):",
        "    out = []",
        "",
        "    def walk(xs, depth):" if depth else "    def walk(xs):",
        "        for x in xs:",
        *_if("skip_none" in tw, "            if x is None:", "                continue"),
        f"            if isinstance(x, list) and depth <= {p['depth']}:" if depth else "            if isinstance(x, list):",
        *_if("empty_zero" in tw, "                if not x:", "                    out.append(0)"),
        "                walk(x, depth + 1)" if depth else "                walk(x)",
        "            else:",
        "                out.append(x)",
        "",
        "    walk(items, 1)" if depth else "    walk(items)",
        "    return out",
    )


def _fl_inputs(rng, p):
    def nested(level):
        out = []
        for _ in range(rng.randint(0 if level else 2, 4)):
            roll = rng.random()
            if roll < 0.3 and level < 3:
                out.append(nested(level + 1))
            elif roll < 0.4:
                out.append(None)
            elif roll < 0.47:
                out.append(rng.choice(["ab", "z"]))
            elif roll < 0.52:
                out.append([])
            else:
                out.append(rng.randint(0, 9))
        return out

    typical = [[nested(0)] for _ in range(8)]
    edge = [
        [[]],
        [[[]]],
        [[1, [2, [3, [4]]]]],
        [[None, [None, 5]]],
        [[["ab"], "cd", []]],
        [[[[[]]]]],
        [[1, [], [2, [None, []]]]],
    ]
    return typical, edge


def _kv_params(rng, tw):
    return {
        "entry": rng.choice(["parse_config", "parse_pairs", "read_settings", "kv_parse"]),
        "ps": rng.choice([";", ",", "&", "|"]),
        "kv": rng.choice(["=", ":"]),
    }


def _kv_spec(p):
    tw, ps, kv = p["twists"], p["ps"], p["kv"]
    rules = [
        f"Split `s` into parts at every '{ps}'. Split each part into key and value at its first '{kv}'; the value "
        f"keeps any later '{kv}'."
    ]
    strip = "strip" in tw
    if strip:
        rules.append("Remove surrounding spaces from each key and value.")
    else:
        rules.append("Spaces are kept as part of keys and values.")
    if "malformed" in tw:
        after = " after stripping" if strip else ""
        rules.append(
            f"Skip a part that has no '{kv}' or whose key is empty{after}; this includes empty parts, such as the "
            f"one after a trailing '{ps}'."
        )
    else:
        rules.append(f"Every part holds a '{kv}' and a non-empty key.")
    if "first_wins" in tw:
        rules.append("If a key appears more than once, keep its first value.")
    else:
        rules.append("If a key appears more than once, its last value wins.")
    if "typed" in tw:
        rules.append(
            "A value made of one or more digits 0-9, optionally after a single leading '-', becomes an int ('-12' "
            "gives -12, '007' gives 7); every other value stays a string, even '+3', '1.5', '-' or ''."
        )
    else:
        rules.append("Values stay strings.")
    rules.append("An empty string gives an empty dict.")
    intro = (
        f"Write `{p['entry']}(s)`: parse a settings string such as 'a{kv}1{ps}b{kv}2' into a dict that maps each "
        "key to its value."
    )
    return intro, rules


def _kv_gold(p):
    tw = p["twists"]
    return _code(
        f"def {p['entry']}(s):",
        "    result = {}",
        *_if("malformed" not in tw, "    if not s:", "        return result"),
        f"    for part in s.split({p['ps']!r}):",
        f"        key, sep, value = part.partition({p['kv']!r})",
        *_if("strip" in tw, "        key, value = key.strip(), value.strip()"),
        *_if("malformed" in tw, "        if not sep or not key:", "            continue"),
        *_if(
            "typed" in tw,
            '        if value.isdigit() or (value[:1] == "-" and value[1:].isdigit()):',
            "            value = int(value)",
        ),
        *(
            ["        if key not in result:", "            result[key] = value"]
            if "first_wins" in tw
            else ["        result[key] = value"]
        ),
        "    return result",
    )


def _kv_inputs(rng, p):
    tw, ps, kv = p["twists"], p["ps"], p["kv"]
    keys = rng.sample(["mode", "level", "user", "port", "tag", "path", "retry", "zone"], 4)
    values = ["on", "7", "-3", "007", "x1", "", "off", f"a{kv}b", "12"]

    def part():
        k, v = rng.choice(keys), rng.choice(values)
        if "strip" in tw and rng.random() < 0.4:
            k, v = f" {k}", f"{v} "
        return f"{k}{kv}{v}"

    typical = []
    for _ in range(8):
        parts = [part() for _ in range(rng.randint(2, 4))]
        if "malformed" in tw and rng.random() < 0.5:
            parts.insert(rng.randint(0, len(parts)), rng.choice(["", "junk", f"{kv}x"]))
        typical.append([ps.join(parts)])
    edge = [
        [""],
        [f"a{kv}1"],
        [f"url{kv}x{kv}y"],
        [f"x{kv}1{ps}x{kv}2"],
        [f" k {kv} v {ps}m{kv}2"],
        [f"n{kv}-5{ps}z{kv}007{ps}q{kv}-{ps}w{kv}+3{ps}f{kv}1.5"],
        [f"e{kv}{ps}g{kv}0"],
    ]
    if "malformed" in tw:
        edge += [[f"a{kv}1{ps}{ps}b{ps}{kv}3{ps}c{kv}4{ps}"], [f"{ps}lone{ps} {kv}9"]]
    return typical, edge


_LEDGER_OPS = [("deposit", "withdraw"), ("credit", "debit"), ("in", "out"), ("add", "take")]


def _lg_params(rng, tw):
    dep, wd = rng.choice(_LEDGER_OPS)
    p = {
        "entry": rng.choice(["final_balance", "apply_transactions", "run_ledger", "account_balance"]),
        "dep": dep,
        "wd": wd,
        "start": rng.choice([0, 10, 25, 50, 100]),
    }
    if "overdraft" in tw:
        p["limit"] = rng.choice([0, 20, 50])
    if "fee" in tw:
        p["fee"] = rng.choice([1, 2, 5])
    return p


def _lg_spec(p):
    tw, dep, wd = p["twists"], p["dep"], p["wd"]
    rules = [f"'{dep}' adds the amount to the balance and '{wd}' subtracts it."]
    if "fee" in p:
        rules.append(f"Every '{wd}' that is applied also subtracts a fee of {p['fee']}.")
    if "limit" in p:
        lim = p["limit"]
        fee_note = " (fee included)" if "fee" in p else ""
        if lim == 0:
            rules.append(
                f"A '{wd}' that would make the balance negative{fee_note} is rejected and changes nothing; "
                "reaching exactly 0 is allowed."
            )
        else:
            rules.append(
                f"A '{wd}' that would take the balance below -{lim}{fee_note} is rejected and changes nothing; "
                f"reaching exactly -{lim} is allowed."
            )
    else:
        rules.append("Every transaction is applied, even when the balance goes negative.")
    if "ignore_bad" in tw:
        rules.append(
            f"Skip a transaction whose kind is not '{dep}' or '{wd}', or whose amount is zero or negative."
        )
    else:
        rules.append(f"Every kind is '{dep}' or '{wd}' and every amount is positive.")
    if "report_applied" in tw:
        rules.append(
            "Return [balance, applied], where applied is the number of transactions that changed the balance."
        )
    else:
        rules.append("Return the final balance.")
    intro = (
        f"Write `{p['entry']}(transactions)`: each transaction is a pair [kind, amount]. Start from a balance of "
        f"{p['start']} and apply the transactions in order."
    )
    return intro, rules


def _lg_gold(p):
    tw, dep, wd = p["twists"], p["dep"], p["wd"]
    report, fee = "report_applied" in tw, "fee" in p
    withdraw = []
    if fee:
        withdraw.append(f"            cost = amount + {p['fee']}")
    cost = "cost" if fee else "amount"
    if "limit" in p:
        withdraw += [f"            if balance - {cost} < {-p['limit']}:", "                continue"]
    withdraw.append(f"            balance -= {cost}")
    return _code(
        f"def {p['entry']}(transactions):",
        f"    balance = {p['start']}",
        *_if(report, "    applied = 0"),
        "    for kind, amount in transactions:",
        *_if("ignore_bad" in tw, f"        if kind not in ({dep!r}, {wd!r}) or amount <= 0:", "            continue"),
        f"        if kind == {dep!r}:",
        "            balance += amount",
        "        else:",
        *withdraw,
        *_if(report, "        applied += 1"),
        f"    return {'[balance, applied]' if report else 'balance'}",
    )


def _lg_inputs(rng, p):
    tw, dep, wd = p["twists"], p["dep"], p["wd"]
    bad = "ignore_bad" in tw

    def txn():
        if bad and rng.random() < 0.15:
            return [rng.choice(["refund", "bonus", dep.upper()]), rng.randint(1, 30)]
        if bad and rng.random() < 0.1:
            return [rng.choice([dep, wd]), rng.choice([0, -5])]
        return [dep if rng.random() < 0.5 else wd, rng.randint(1, 60)]

    typical = [[[txn() for _ in range(rng.randint(4, 8))]] for _ in range(8)]
    exact = p["start"] + 10 + p.get("limit", 0) - p.get("fee", 0)
    edge = [
        [[]],
        [[[dep, 10], [wd, exact]]],
        [[[dep, 10], [wd, exact + 1]]],
        [[[wd, 30], [dep, 5]]],
        [[[dep, 7], [dep, 3], [wd, 1]]],
        [[[wd, 200], [wd, 1]]],
    ]
    if bad:
        edge.append([[[dep, 0], [wd, -4], ["bonus", 9], [dep, 2]]])
    return typical, edge


# ---------------------------------------------------------------- held-out families


def _ver_params(rng, tw):
    lt, eq, gt = rng.choice([(-1, 0, 1), ("older", "same", "newer"), ("<", "=", ">")])
    return {"entry": rng.choice(["compare_versions", "version_cmp", "cmp_release", "order_versions"]), "out": [lt, eq, gt]}


def _ver_spec(p):
    tw = p["twists"]
    lt, eq, gt = p["out"]
    rules = [
        "A version is a series of non-negative whole numbers separated by dots, like '2.10.3'. Compare the numbers "
        "pairwise from the left as integers: '2.10' is newer than '2.9', and '1.01' equals '1.1'."
    ]
    if "shorter_rule" in tw:
        rules.append(
            "If all numbers present in both are equal but one version has more numbers, the shorter version is "
            "older: '1.2' is older than '1.2.0'."
        )
    else:
        rules.append("A version with fewer numbers is padded with zeros: '1.2' equals '1.2.0'.")
    if "v_prefix" in tw:
        rules.append("Either version may begin with 'v' or 'V', which is not part of the number.")
    if "prerelease" in tw:
        rules.append(
            "Either version may end with '-' and a lowercase label, like '3.1-rc'. If the numbers are equal, a "
            "version with a label is older than one without, and two labels are compared alphabetically."
        )
    rules.append(f"Return {lt!r} when a is older than b, {gt!r} when a is newer, and {eq!r} when they are equal.")
    return f"Write `{p['entry']}(a, b)`: compare the version strings a and b.", rules


def _ver_gold(p):
    tw = p["twists"]
    lt, eq, gt = p["out"]
    pre = "prerelease" in tw
    nums = '[int(x) for x in v.split(".")]'
    return _code(
        f"def {p['entry']}(a, b):",
        "    def parse(v):",
        *_if("v_prefix" in tw, '        if v[:1] in ("v", "V"):', "            v = v[1:]"),
        *_if(pre, '        v, _, label = v.partition("-")'),
        f"        return {nums}, label" if pre else f"        return {nums}",
        "",
        "    (na, la), (nb, lb) = parse(a), parse(b)" if pre else "    na, nb = parse(a), parse(b)",
        *_if(
            "shorter_rule" not in tw,
            "    width = max(len(na), len(nb))",
            "    na += [0] * (width - len(na))",
            "    nb += [0] * (width - len(nb))",
        ),
        "    if na != nb:",
        f"        return {lt!r} if na < nb else {gt!r}",
        *_if(
            pre,
            "    if la != lb:",
            "        if not la or (lb and la > lb):",
            f"            return {gt!r}",
            f"        return {lt!r}",
        ),
        f"    return {eq!r}",
    )


def _ver_inputs(rng, p):
    tw = p["twists"]

    def ver():
        nums = [str(rng.randint(0, 12)) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.15:
            nums[0] = "0" + nums[0]
        v = ".".join(nums)
        if "v_prefix" in tw and rng.random() < 0.4:
            v = rng.choice("vV") + v
        if "prerelease" in tw and rng.random() < 0.4:
            v += "-" + rng.choice(["alpha", "beta", "rc"])
        return v

    typical = []
    for _ in range(8):
        a = ver()
        b = a if rng.random() < 0.2 else (a + ".0" if "-" not in a and rng.random() < 0.25 else ver())
        typical.append([a, b])
    edge = [
        ["1.0", "1.0"],
        ["1.10", "1.9"],
        ["1.2", "1.2.0"],
        ["1.2.0", "1.2"],
        ["01.1", "1.1"],
        ["2", "10"],
        ["0.0.1", "0.1"],
        ["3.0.0", "3"],
    ]
    if "v_prefix" in tw:
        edge += [["v1.2", "1.2"], ["V2.0", "v1.9.9"]]
    if "prerelease" in tw:
        edge += [["1.0-alpha", "1.0"], ["1.0-alpha", "1.0-beta"], ["2.0-rc", "1.9"]]
    return typical, edge


def _rank_params(rng, tw):
    p = {
        "entry": rng.choice(["rank_scores", "assign_ranks", "leaderboard_ranks", "place_players"]),
        "tie": rng.choice(["competition", "dense", "ordinal"]),
    }
    if "top_n" in tw:
        p["top"] = rng.randint(2, 3)
    return p


def _rank_spec(p):
    tw = p["twists"]
    rules = [
        "A lower score is better; the lowest score gets rank 1."
        if "ascending" in tw
        else "A higher score is better; the highest score gets rank 1.",
        {
            "competition": "Equal scores share a rank, and the next rank skips the shared places (ranks 1, 2, 2, 4).",
            "dense": "Equal scores share a rank, and the next rank follows without a gap (ranks 1, 2, 2, 3).",
            "ordinal": "Equal scores get different ranks: the one appearing earlier in `scores` ranks better "
            "(ranks 1, 2, 3, 4).",
        }[p["tie"]],
    ]
    if "none_entries" in tw:
        rules.append(
            "An entry of None has no score: its rank is None and it does not take part in ranking the others."
        )
    if "top" in p:
        rules.append(f"Ranks greater than {p['top']} are reported as 0.")
    rules.append("Scores are numbers and may be negative or fractional; an empty list gives [].")
    return f"Write `{p['entry']}(scores)`: return the rank of each score as a list in the same order as `scores`.", rules


def _rank_gold(p):
    tw = p["twists"]
    asc, none = "ascending" in tw, "none_entries" in tw
    result = f"rank if rank <= {p['top']} else 0" if "top" in p else "rank"
    if p["tie"] == "ordinal":
        return _code(
            f"def {p['entry']}(scores):",
            "    ranks = [None] * len(scores)",
            "    order = [i for i, s in enumerate(scores) if s is not None]"
            if none
            else "    order = list(range(len(scores)))",
            "    order.sort(key=lambda i: scores[i])" if asc else "    order.sort(key=lambda i: -scores[i])",
            "    for rank, i in enumerate(order, 1):",
            f"        ranks[i] = {result}",
            "    return ranks",
        )
    src = "valid" if none else "scores"
    pool = f"set({src})" if p["tie"] == "dense" else src
    return _code(
        f"def {p['entry']}(scores):",
        *_if(none, "    valid = [s for s in scores if s is not None]"),
        f"    order = sorted({pool})" if asc else f"    order = sorted({pool}, reverse=True)",
        "    ranks = []",
        "    for s in scores:",
        *_if(none, "        if s is None:", "            ranks.append(None)", "            continue"),
        "        rank = order.index(s) + 1",
        f"        ranks.append({result})",
        "    return ranks",
    )


def _rank_inputs(rng, p):
    none = "none_entries" in p["twists"]

    def score():
        if none and rng.random() < 0.15:
            return None
        return rng.choice([rng.randint(-5, 20), rng.randint(0, 8), round(rng.uniform(-3, 9), 1)])

    typical = [[[score() for _ in range(rng.randint(4, 8))]] for _ in range(8)]
    edge = [[[]], [[7]], [[5, 5, 5]], [[3, 1, 3, 2]], [[-1.5, 2, -1.5, 0]], [[10, 20, 20, 30, 10]]]
    if none:
        edge += [[[None, 4, None, 4]], [[None]]]
    return typical, edge


_WRAP_WORDS = ["a", "to", "the", "word", "quick", "brown", "lazy", "jumps", "over", "wrapped", "lines", "of", "text"]


def _wrap_params(rng, tw):
    p = {"entry": rng.choice(["wrap_text", "wrap_lines", "fill_lines", "break_lines"])}
    if "max_lines" in tw:
        p["max_lines"] = rng.randint(2, 3)
    return p


def _wrap_spec(p):
    tw = p["twists"]
    rules = []
    if "paragraphs" in tw:
        rules.append(
            "A line of `text` that is empty or holds only spaces separates paragraphs (several such lines in a row "
            "count as one separator). Inside a paragraph, words are the pieces separated by spaces or line breaks."
        )
    else:
        rules.append("Words are the pieces of `text` separated by any whitespace, line breaks included.")
    rules.append(
        "Fill lines greedily: the next word goes on the current line, after one space, if the line stays within "
        "`width`; otherwise it starts a new line. A line always takes at least one word."
    )
    if "split_long" in tw:
        rules.append(
            "A word longer than `width` is first cut into pieces of exactly `width` characters (the last piece may "
            "be shorter), which are then placed like words."
        )
    else:
        rules.append(
            "A word longer than `width` is not cut; it sits on a line of its own that is longer than `width`."
        )
    if "paragraphs" in tw:
        rules.append(
            "Each paragraph starts on a new line, and the result holds one empty string between consecutive "
            "paragraphs."
        )
    if "max_lines" in p:
        counted = ", counting those empty strings" if "paragraphs" in tw else ""
        rules.append(f"Return only the first {p['max_lines']} lines{counted}, or all lines if there are fewer.")
    rules.append("Text without words gives an empty list.")
    intro = (
        f"Write `{p['entry']}(text, width)`: wrap `text` into lines of at most `width` characters and return the "
        "lines as a list of strings."
    )
    return intro, rules


def _wrap_gold(p):
    tw = p["twists"]
    cut = "[w[i:i + width] for w in words for i in range(0, len(w), width)]"
    ret = f"lines[:{p['max_lines']}]" if "max_lines" in p else "lines"
    if "paragraphs" in tw:
        return _code(
            f"def {p['entry']}(text, width):",
            "    paragraphs = [[]]",
            '    for raw in text.split("\\n"):',
            "        if raw.strip():",
            "            paragraphs[-1].extend(raw.split())",
            "        elif paragraphs[-1]:",
            "            paragraphs.append([])",
            "    lines = []",
            "    for words in paragraphs:",
            "        if not words:",
            "            continue",
            "        if lines:",
            '            lines.append("")',
            *_if("split_long" in tw, f"        words = {cut}"),
            "        line = None",
            "        for w in words:",
            "            if line is None:",
            "                line = w",
            "            elif len(line) + 1 + len(w) <= width:",
            '                line += " " + w',
            "            else:",
            "                lines.append(line)",
            "                line = w",
            "        lines.append(line)",
            f"    return {ret}",
        )
    return _code(
        f"def {p['entry']}(text, width):",
        "    words = text.split()",
        *_if("split_long" in tw, f"    words = {cut}"),
        "    lines = []",
        "    line = None",
        "    for w in words:",
        "        if line is None:",
        "            line = w",
        "        elif len(line) + 1 + len(w) <= width:",
        '            line += " " + w',
        "        else:",
        "            lines.append(line)",
        "            line = w",
        "    if line is not None:",
        "        lines.append(line)",
        f"    return {ret}",
    )


def _wrap_inputs(rng, p):
    paras = "paragraphs" in p["twists"]
    typical = []
    for _ in range(8):
        words = [rng.choice(_WRAP_WORDS + ["extraordinarily"]) for _ in range(rng.randint(6, 14))]
        text = ""
        for i, w in enumerate(words):
            sep = " "
            if i and paras and rng.random() < 0.15:
                sep = rng.choice(["\n\n", "\n \n", "\n"])
            text += (sep if i else "") + w
        typical.append([text, rng.randint(8, 16)])
    edge = [
        ["", 10],
        ["   ", 5],
        ["exactly ten", 11],
        ["abc def", 7],
        ["abc def", 6],
        ["supercalifragilistic is long", 8],
        ["a  b   c", 3],
        ["one\ntwo three", 9],
        ["x\n\n\ny z\n \nw", 5],
        ["hi", 1],
        ["a b c d e f", 1],
    ]
    return typical, edge


def _hist_params(rng, tw):
    return {
        "entry": rng.choice(["bin_counts", "histogram", "bucket_counts", "tally_bins"]),
        "start": rng.randint(-10, 10),
        "width": rng.randint(2, 5),
        "bins": rng.randint(3, 6),
    }


def _hist_spec(p):
    tw, a, w, n = p["twists"], p["start"], p["width"], p["bins"]
    right = "right_closed" in tw
    if right:
        span = f"excluding its lower end and including its upper end; for example the first bin holds {a + 1} to {a + w}"
    else:
        span = f"including its lower end and excluding its upper end; for example the first bin holds {a} to {a + w - 1}"
    rules = [f"Bin i (counting from 0) spans from {a} + {w}*i to {a} + {w}*(i+1), {span}."]
    if "closed_outer" in tw:
        if right:
            rules.append(f"The first bin also includes its lower end, {a}.")
        else:
            rules.append(f"The last bin also includes its upper end, {a + n * w}.")
    if "overflow" in tw:
        rules.append(
            f"Return {n + 2} numbers: the count of values below every bin, then the {n} bin counts, then the count of "
            "values above every bin."
        )
    else:
        rules.append(f"Return the {n} bin counts as a list; values outside every bin are not counted.")
    intro = (
        f"Write `{p['entry']}(values)`: `values` is a list of integers. Count how many fall into each of {n} bins "
        f"of width {w}, the first bin starting at {a}."
    )
    return intro, rules


def _offset(var: str, k: int) -> str:
    if k == 0:
        return var
    return f"({var} - {k})" if k > 0 else f"({var} + {-k})"


def _hist_gold(p):
    tw, a, w, n = p["twists"], p["start"], p["width"], p["bins"]
    right = "right_closed" in tw
    index = f"{_offset('v', a + 1 if right else a)} // {w}"
    edge_fix = []
    if "closed_outer" in tw:
        edge_fix = [f"        if v == {a}:", "            i = 0"] if right else [
            f"        if v == {a + n * w}:",
            f"            i = {n - 1}",
        ]
    if "overflow" in tw:
        tail = [
            "        if i < 0:",
            "            below += 1",
            f"        elif i >= {n}:",
            "            above += 1",
            "        else:",
            "            counts[i] += 1",
            "    return [below] + counts + [above]",
        ]
    else:
        tail = [f"        if 0 <= i < {n}:", "            counts[i] += 1", "    return counts"]
    return _code(
        f"def {p['entry']}(values):",
        f"    counts = [0] * {n}",
        *_if("overflow" in tw, "    below = above = 0"),
        "    for v in values:",
        f"        i = {index}",
        *edge_fix,
        *tail,
    )


def _hist_inputs(rng, p):
    a, w, n = p["start"], p["width"], p["bins"]
    top = a + n * w
    typical = [[[rng.randint(a - 4, top + 4) for _ in range(rng.randint(6, 12))]] for _ in range(8)]
    edge = [
        [[]],
        [[a]],
        [[top]],
        [[a - 1, a + w, top - 1, top + 1]],
        [[a + w - 1, a + w, a + w + 1]],
        [[a, a, top, top]],
        [[a - 100, top + 100]],
    ]
    return typical, edge


def _grid_params(rng, tw):
    p = {
        "entry": rng.choice(["count_regions", "count_islands", "region_count", "blob_count"]),
        "land": rng.choice(["#", "X", "@", "*"]),
    }
    if "min_size" in tw:
        p["min_size"] = rng.randint(2, 3)
    return p


def _grid_spec(p):
    tw = p["twists"]
    rules = [
        "Filled cells are in the same region when they touch along a side or at a corner (eight neighbours)."
        if "diagonal" in tw
        else "Filled cells are in the same region when they touch along a side; touching only at a corner does not "
        "connect them."
    ]
    if "wrap_columns" in tw:
        rules.append(
            "The grid wraps around sideways: the first and the last cell of a row are neighbours. It does not wrap "
            "from top to bottom."
        )
    if "ragged" in tw:
        rules.append("Rows can have different lengths; a cell beyond the end of a row is empty.")
    else:
        rules.append("All rows have the same length.")
    if "min_size" in p:
        rules.append(f"Only regions of at least {p['min_size']} cells are counted.")
    rules.append("A grid with no rows has 0 regions.")
    intro = (
        f"Write `{p['entry']}(grid)`: `grid` is a list of strings, one per row. Each '{p['land']}' marks a filled "
        "cell; any other character is an empty cell. Return the number of separate regions of filled cells."
    )
    return intro, rules


def _grid_gold(p):
    tw = p["twists"]
    wrap, sized = "wrap_columns" in tw, "min_size" in p
    if "diagonal" in tw:
        steps = "[(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]"
    else:
        steps = "((1, 0), (-1, 0), (0, 1), (0, -1))"
    return _code(
        f"def {p['entry']}(grid):",
        f"    cells = {{(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == {p['land']!r}}}",
        *_if(wrap, "    width = len(grid[0]) if grid else 0"),
        f"    steps = {steps}",
        "    seen = set()",
        "    regions = 0",
        "    for start in cells:",
        "        if start in seen:",
        "            continue",
        "        seen.add(start)",
        "        stack = [start]",
        *_if(sized, "        size = 0"),
        "        while stack:",
        "            r, c = stack.pop()",
        *_if(sized, "            size += 1"),
        "            for dr, dc in steps:",
        "                nb = (r + dr, (c + dc) % width)" if wrap else "                nb = (r + dr, c + dc)",
        "                if nb in cells and nb not in seen:",
        "                    seen.add(nb)",
        "                    stack.append(nb)",
        *(
            [f"        if size >= {p['min_size']}:", "            regions += 1"]
            if sized
            else ["        regions += 1"]
        ),
        "    return regions",
    )


def _grid_inputs(rng, p):
    land, ragged = p["land"], "ragged" in p["twists"]

    def grid():
        rows, cols, density = rng.randint(3, 6), rng.randint(3, 7), rng.uniform(0.3, 0.5)
        out = []
        for _ in range(rows):
            width = rng.randint(1, cols) if ragged else cols
            out.append("".join(land if rng.random() < density else "." for _ in range(width)))
        return out

    typical = [[grid()] for _ in range(8)]
    L = land
    edge = [
        [[]],
        [[".."]],
        [[L]],
        [[L + ".", "." + L]],
        [[L + ".." + L]],
        [[L + L + ".", "...", ".." + L]],
        [[L * 3, L + "." + L, L * 3]],
        [["." + L + ".", L + "." + L, "." + L + "."]],
    ]
    if ragged:
        edge += [[[L, L + L + "." + L, L]], [["", L, L + "."]]]
    return typical, edge


_CASE_PARTS = ["user", "id", "http", "json", "parse", "item", "data", "get", "url", "v2", "html", "count"]


def _case_params(rng, tw):
    style = rng.choice(["snake", "kebab", "camel", "pascal"])
    names = {"snake": "to_snake", "kebab": "to_kebab", "camel": "to_camel", "pascal": "to_pascal"}
    return {"entry": rng.choice([names[style], f"convert_{style}", f"{style}_name"]), "style": style}


def _case_spec(p):
    tw = p["twists"]
    target = {
        "snake": "snake_case: lowercase words joined by '_'",
        "kebab": "kebab-case: lowercase words joined by '-'",
        "camel": "camelCase: the first word all lowercase, each later word with an uppercase first letter and the "
        "rest lowercase, joined with nothing",
        "pascal": "PascalCase: every word with an uppercase first letter and the rest lowercase, joined with nothing",
    }[p["style"]]
    rules = [
        "`name` may use any mix of styles. Break it into words at '_', '-' and spaces, and before an uppercase "
        "letter that directly follows a lowercase letter or a digit."
    ]
    if "acronyms" in tw:
        rules.append(
            "`name` may hold runs of uppercase letters. Inside such a run, the last capital starts a new word when a "
            "lowercase letter follows it: 'parseHTTPResponse' is 'parse', 'HTTP', 'Response', and 'ID' is one word."
        )
    else:
        rules.append("`name` never holds two uppercase letters in a row.")
    if "digit_words" in tw:
        rules.append("A run of digits is always a word of its own: 'item2go' is 'item', '2', 'go'.")
    else:
        rules.append("Digits stay inside the word they touch: 'item2go' is one word and 'item2Go' is 'item2', 'Go'.")
    if "messy_separators" in tw:
        rules.append(
            "Separators may repeat or appear at the start or end ('__a--b_'); they never produce empty words."
        )
    else:
        rules.append("Separators never repeat and never appear at the start or end.")
    rules.append("A name without words gives an empty string.")
    return f"Write `{p['entry']}(name)`: convert the identifier `name` to {target}.", rules


def _case_gold(p):
    tw = p["twists"]
    bounds = ["(?<=[a-z0-9])(?=[A-Z])"]
    if "acronyms" in tw:
        bounds.append("(?<=[A-Z])(?=[A-Z][a-z])")
    if "digit_words" in tw:
        bounds += ["(?<=[0-9])(?=[A-Za-z])", "(?<=[A-Za-z])(?=[0-9])"]
    join = {
        "snake": '"_".join(words)',
        "kebab": '"-".join(words)',
        "camel": '"".join(w if i == 0 else w.capitalize() for i, w in enumerate(words))',
        "pascal": '"".join(w.capitalize() for w in words)',
    }[p["style"]]
    return _code(
        "import re",
        "",
        "",
        f"def {p['entry']}(name):",
        f'    spaced = re.sub(r"{"|".join(bounds)}", " ", name)',
        '    words = [w.lower() for w in re.split(r"[_\\- ]+", spaced) if w]',
        f"    return {join}",
    )


def _case_inputs(rng, p):
    messy, acronyms = "messy_separators" in p["twists"], "acronyms" in p["twists"]

    def ident():
        parts = rng.sample(_CASE_PARTS, rng.randint(2, 4))
        if acronyms and rng.random() < 0.5:
            i = rng.randrange(len(parts))
            parts[i] = parts[i].upper()
        style = rng.choice(["snake", "kebab", "camel", "pascal", "space"])
        if style in ("snake", "kebab", "space"):
            sep = {"snake": "_", "kebab": "-", "space": " "}[style]
            if messy and rng.random() < 0.5:
                return sep + (sep * 2).join(parts) + rng.choice(["", sep])
            return sep.join(parts)
        cap = [w if w.isupper() else w.capitalize() for w in parts]
        if style == "camel":
            cap[0] = parts[0].lower()
        return "".join(cap)

    typical = [[ident()] for _ in range(8)]
    edge = [
        [""],
        ["already_snake"],
        ["item2go"],
        ["item2Go"],
        ["getX"],
        ["userIdCount"],
        ["Kebab-Case-Name"],
        ["two words"],
    ]
    if acronyms:
        edge += [["HTTPServer"], ["parseHTTPResponse"], ["ID"], ["XMLHttpRequest"]]
    if messy:
        edge += [["__a--b_"], ["  lead trail  "], ["--"]]
    return typical, edge


FAMILIES: tuple[Family, ...] = (
    Family(
        "rle_encode", "train", ("case_fold", "omit_one", "max_run", "count_first"),
        _rle_params, _rle_spec, _rle_gold, _rle_inputs,
        "Find each maximal run first, comparing characters exactly as the rules say, then write it in the required "
        "count format; split long runs and drop the count of 1 only when the rules say so.",
    ),
    Family(
        "interval_merge", "train", ("join_rule", "reversed_pairs", "min_length", "with_count"),
        _iv_params, _iv_spec, _iv_gold, _iv_inputs,
        "Sort by start then end before merging, apply the join test exactly as stated (strict, inclusive or with a "
        "gap), extend the end with max(), and filter or count only after merging.",
    ),
    Family(
        "window_sum", "train", ("return_index", "short_input", "clamp_negatives", "cap"),
        _win_params, _win_spec, _win_gold, _win_inputs,
        "Start the best sum from the first block, not from 0, because sums can be negative; transform values before "
        "summing, and apply the stated tie rule and short-input value.",
    ),
    Family(
        "top_words", "train", ("case_fold", "strip_punct", "stopwords", "min_len"),
        _tw_params, _tw_spec, _tw_gold, _tw_inputs,
        "Normalize each word in the stated order (strip, case, then the skip rules) before counting, sort by count "
        "descending with the exact tie rule, and slice to k last.",
    ),
    Family(
        "group_totals", "train", ("skip_missing", "key_normalize", "min_count", "mean"),
        _grp_params, _grp_spec, _grp_gold, _grp_inputs,
        "Skip bad records before grouping, normalize the group key only when told to, count records per group for "
        "minimum-count and mean rules, then sort by value descending and name ascending.",
    ),
    Family(
        "bracket_depth", "train", ("quotes", "escape", "loose_types"),
        _br_params, _br_spec, _br_gold, _br_inputs,
        "Use a stack, count only the listed bracket pairs, handle escapes and quotes before brackets, and return the "
        "unbalanced value for an early close, a type mismatch when types must match, or a leftover opener.",
    ),
    Family(
        "chunk_list", "train", ("last_rule", "stride", "invalid_size"),
        _chunk_params, _chunk_spec, _chunk_gold, _chunk_inputs,
        "Validate size first, step the start position by the stated stride, and treat the last short chunk exactly "
        "as stated (keep, drop or pad).",
        raises=("ValueError",),
    ),
    Family(
        "dedupe_keep", "train", ("keep_last", "normalize", "skip_blank", "adjacent_only"),
        _dd_params, _dd_spec, _dd_gold, _dd_inputs,
        "Compare by the stated key but return the original strings; keep-last orders the result by the last "
        "occurrences, and adjacent-only compares each string with the one before it only.",
    ),
    Family(
        "caesar_rotate", "train", ("digits", "alternate", "progressive"),
        _cz_params, _cz_spec, _cz_gold, _cz_inputs,
        "Rotate only ASCII letters with modulo 26 so negative and large shifts work, keep case, count positions over "
        "letters only, and leave accented letters and other characters alone.",
    ),
    Family(
        "flatten_nested", "train", ("max_depth", "skip_none", "empty_zero"),
        _fl_params, _fl_spec, _fl_gold, _fl_inputs,
        "Recurse with a depth counter, treat strings as single elements, drop None only where flattening reaches it, "
        "and handle an opened empty list as the rules say.",
    ),
    Family(
        "parse_pairs", "train", ("strip", "first_wins", "malformed", "typed"),
        _kv_params, _kv_spec, _kv_gold, _kv_inputs,
        "Split on the part separator, then on the first key-value separator only; strip, validate and convert in the "
        "stated order, handle the empty string, and apply the duplicate-key rule.",
    ),
    Family(
        "ledger_balance", "train", ("overdraft", "fee", "ignore_bad", "report_applied"),
        _lg_params, _lg_spec, _lg_gold, _lg_inputs,
        "Check the overdraft limit with the fee included before applying a withdrawal, allow landing exactly on the "
        "limit, skip invalid transactions when told to, and return the stated shape.",
    ),
    Family(
        "version_compare", "heldout", ("shorter_rule", "v_prefix", "prerelease"),
        _ver_params, _ver_spec, _ver_gold, _ver_inputs,
        "Compare the numeric parts as integers, pad or not as stated, strip the 'v' prefix, and order a labelled "
        "version below the same plain version.",
    ),
    Family(
        "rank_ties", "heldout", ("ascending", "none_entries", "top_n"),
        _rank_params, _rank_spec, _rank_gold, _rank_inputs,
        "Rank in the stated direction with the exact tie scheme (competition, dense, or ordinal by input position), "
        "give None entries no rank, and zero out ranks past the cutoff.",
    ),
    Family(
        "word_wrap", "heldout", ("split_long", "max_lines", "paragraphs"),
        _wrap_params, _wrap_spec, _wrap_gold, _wrap_inputs,
        "Wrap greedily counting the joining space, keep at least one word per line, cut long words only when told "
        "to, handle paragraph breaks as stated, and cut the result to the line limit last.",
    ),
    Family(
        "histogram_bins", "heldout", ("right_closed", "closed_outer", "overflow"),
        _hist_params, _hist_spec, _hist_gold, _hist_inputs,
        "Use floor division with the stated closed side, include the outer edge only where stated, and treat values "
        "outside the range (dropped or counted) exactly as written.",
    ),
    Family(
        "grid_regions", "heldout", ("diagonal", "min_size", "wrap_columns", "ragged"),
        _grid_params, _grid_spec, _grid_gold, _grid_inputs,
        "Flood-fill with an explicit stack over the stated neighbourhood, handle wrapping and ragged rows without "
        "index errors, and count only regions at or above the minimum size.",
        exclusive=(("wrap_columns", "ragged"),),
    ),
    Family(
        "case_convert", "heldout", ("acronyms", "digit_words", "messy_separators"),
        _case_params, _case_spec, _case_gold, _case_inputs,
        "Split into words at the separators and the stated case and digit boundaries first, drop empty words, then "
        "lowercase and join in the target style.",
    ),
)
FAMILY_BY_NAME = {f.name: f for f in FAMILIES}


def load_function(code: str, entry: str) -> Callable[..., Any]:
    """Exec trusted gold code (never model output) and return its entry point."""
    namespace: dict[str, Any] = {"__name__": "__gold__"}
    exec(compile(code, f"<gold {entry}>", "exec"), namespace)
    return namespace[entry]


def _draw_twists(rng: random.Random, fam: Family, n: int) -> list[str]:
    while True:
        picked = set(rng.sample(fam.twists, n))
        if not any(a in picked and b in picked for a, b in fam.exclusive):
            return sorted(picked)


def _render_prompt(intro: str, rules: list[str], entry: str, examples: list[tuple[list[Any], Any]]) -> str:
    shown = "\n".join(
        f">>> {entry}({', '.join(repr(a) for a in args)})\n{expected!r}" for args, expected in examples
    )
    return intro + "\n\nRules:\n" + "\n".join(f"- {r}" for r in rules) + "\n\nExamples:\n" + shown


def _expected(fn: Callable[..., Any], args: list[Any], fam: Family) -> dict[str, Any]:
    try:
        value = fn(*copy.deepcopy(args))
    except Exception as exc:
        if type(exc).__name__ in fam.raises:
            return {"raises": type(exc).__name__}
        raise
    if json.loads(json.dumps(value)) != value:  # catches tuples, non-string keys and NaN
        raise ValueError(f"{fam.name}: gold output {value!r} for {args!r} is not JSON-safe")
    return {"expected": value}


def build_item(fam: Family, idx: int) -> dict[str, Any]:
    rng = random.Random(f"044-python:{fam.name}:{idx}")
    n_twists = 1 + idx % 3
    twists = _draw_twists(rng, fam, n_twists)
    params = fam.params(rng, set(twists))
    params["twists"] = twists
    gold = fam.gold(params)
    fn = load_function(gold, params["entry"])
    typical, edge = fam.inputs(rng, params)
    seen: set[str] = set()
    unique = []
    for args in typical[:2] + edge + typical[2:]:
        key = json.dumps(args)
        if key not in seen:
            seen.add(key)
            unique.append(args)
    visible, hidden = unique[:2], unique[2 : 2 + MAX_HIDDEN]
    if len(hidden) < MIN_HIDDEN:
        raise ValueError(f"{fam.name}#{idx}: only {len(hidden)} hidden tests")
    examples = [(args, fn(*copy.deepcopy(args))) for args in visible]
    intro, rules = fam.spec(params)
    return {
        "id": f"py_{fam.name}_{idx:03d}",
        "family": fam.name,
        "split": fam.split,
        "difficulty": DIFFICULTY[n_twists],
        "twists": twists,
        "params": params,
        "prompt": _render_prompt(intro, rules, params["entry"], examples),
        "entry_point": params["entry"],
        "tests": [{"args": args, **_expected(fn, args, fam)} for args in hidden],
        "solution": gold,
        "pitfall": fam.pitfall,
    }


def build_items(split: str | None = None, n_per_family: int = N_PER_FAMILY) -> list[dict[str, Any]]:
    return [
        build_item(fam, idx)
        for fam in FAMILIES
        if split is None or fam.split == split
        for idx in range(n_per_family)
    ]


def dump_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write rows and return the sha256 of the bytes written."""
    data = dump_jsonl(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for name, split in (("train_items.jsonl", "train"), ("heldout.jsonl", "heldout")):
        rows = build_items(split)
        print(f"{args.out_dir / name}: {len(rows)} items, sha256 {write_jsonl(args.out_dir / name, rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
