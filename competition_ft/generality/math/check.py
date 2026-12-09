"""Score a completion against a math item: exact correctness, the graded score and a failure category.

Stdlib only: the Modal eval container imports this file on its own.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+")
FRACTION_RE = re.compile(r"^\s*\$?\s*(-?\d+)\s*/\s*(\d+)\s*$")
TOLERANCE = Fraction(1, 10**6)
NEAR_MISS = Fraction(1, 100)
# Lower is more informative when picking the failed rollout a hint is built from.
FAILURE_PRIORITY = {"intermediate_value": 0, "near_miss": 1, "wrong_value": 2, "unparsable": 3, "no_answer": 4}


def to_number(token: str) -> Fraction:
    return Fraction(token.replace(",", ""))


def numbers_in(text: str) -> list[Fraction]:
    """Every number written in `text`, thousands separators removed."""
    return [to_number(t) for t in NUMBER_RE.findall(text or "")]


def extract_answer(completion: str) -> str | None:
    """The text of the last `<answer>` tag, or None."""
    tags = ANSWER_RE.findall(completion or "")
    return tags[-1] if tags else None


def parse_number(text: str) -> Fraction | None:
    """A plain fraction `a/b`, else the first number in `text` (`$1,200.50`, `12.0`, `75%`), else None."""
    frac = FRACTION_RE.match(text)
    if frac and int(frac.group(2)):
        return Fraction(int(frac.group(1)), int(frac.group(2)))
    match = NUMBER_RE.search(text)
    return to_number(match.group()) if match else None


def round_half_up(value: Fraction, decimals: int) -> Fraction:
    scale = 10**decimals
    magnitude = Fraction(math.floor(abs(value) * scale + Fraction(1, 2)), scale)
    return magnitude if value >= 0 else -magnitude


def matches(value: Fraction, gold: Fraction, decimals: int) -> bool:
    """Equal within 1e-6 for an integer answer; equal after rounding half up to `decimals` places otherwise."""
    if decimals:
        return round_half_up(value, decimals) == gold
    return abs(value - gold) <= TOLERANCE


def score(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """`correct`, `graded` = max(0, 1 - |pred - gold| / max(|gold|, 1)), `parsed` (float or None) and `category`."""
    gold = Fraction(item["answer"])
    raw = extract_answer(completion)
    pred = None if raw is None else parse_number(raw)
    if pred is None:
        category = "no_answer" if raw is None else "unparsable"
        return {"correct": False, "graded": 0.0, "parsed": None, "category": category}
    correct = matches(pred, gold, int(item["decimals"]))
    error = abs(pred - gold)
    if correct:
        category = "correct"
    elif any(abs(pred - Fraction(value)) <= TOLERANCE for _, value in item["intermediates"]):
        category = "intermediate_value"
    elif error <= NEAR_MISS * max(abs(gold), 1):
        category = "near_miss"
    else:
        category = "wrong_value"
    graded = max(Fraction(0), 1 - error / max(abs(gold), 1))
    return {"correct": correct, "graded": float(graded), "parsed": float(pred), "category": category}
