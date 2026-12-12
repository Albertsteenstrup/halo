"""Score a reply to a finance item of experiment 061 (TAT-QA, FinQA): correct or not, the answer read, a category.

A number is correct within 1% of a reference value: the reference as given, times its scale (thousand, million,
billion), or times one of the item's `percent_forms`: a TAT-QA percent item is in percent units, so 17.7, 17.7% and
0.177 match 17.7 percent and 1770 does not; a FinQA item has two references, the result of its program (often a
fraction) and the annotators' rounded answer ("14%"), so it admits 100 times a reference and a hundredth of it.
A span item is correct when the reply's answers equal the reference answers as a set, compared after lower case,
without $ , % and articles, or as numbers when both sides are one number. Stdlib only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
NUMBER_RE = re.compile(
    r"(?P<open>\()?\s*(?P<sign>[-\u2212])?\s*\$?\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*(?P<close>\))?"
    r"\s*(?P<scale>%|percent\b|thousand\b|million\b|billion\b)?",
    re.IGNORECASE,
)
SCALES = {"": 1.0, "%": 1.0, "percent": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9}
RELATIVE_TOLERANCE = 0.01
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_RE = re.compile(r"[^\w\s.\-]")


def extract_answer(completion: str) -> str | None:
    """The text of the last `<answer>` tag, or None."""
    tags = ANSWER_RE.findall(completion or "")
    return tags[-1].strip() if tags else None


def read_numbers(text: str) -> list[tuple[float, float, bool]]:
    """Every number in `text` as (value, scale factor of the word after it, written as a percent)."""
    numbers = []
    for match in NUMBER_RE.finditer(text or ""):
        value = float(match["num"].replace(",", ""))
        negative = bool(match["sign"]) or bool(match["open"] and match["close"])
        scale = (match["scale"] or "").lower()
        numbers.append((-value if negative else value, SCALES[scale], scale in ("%", "percent")))
    return numbers


def _close(value: float, reference: float) -> bool:
    if reference == 0:
        return abs(value) < 1e-9
    return abs(value - reference) <= RELATIVE_TOLERANCE * abs(reference)


def number_matches(
    prediction: tuple[float, float, bool], reference: float, scale: float, forms: Sequence[float] = ()
) -> bool:
    """`prediction` from read_numbers against one reference value, its scale factor and the item's percent forms; a
    prediction written with % also admits 100 times the reference (a ratio given as a percent)."""
    value, factor, written_percent = prediction
    predicted = {value, value * factor}
    references = {reference, reference * scale, *(reference * form for form in forms)}
    if written_percent:
        references.add(reference * 100)
    return any(_close(p, r) for p in predicted for r in references)


def normalize_text(text: str) -> str:
    text = (text or "").lower().replace("−", "-").replace("–", "-").replace("—", "-")
    text = _PUNCT_RE.sub(" ", text.replace(",", "").replace("$", "").replace("%", ""))
    return " ".join(_ARTICLES_RE.sub(" ", text).split()).strip(" .")


def one_number(text: str) -> tuple[float, float, bool] | None:
    """The number of `text` when it holds exactly one number and nothing else but a currency, scale or unit sign."""
    numbers = read_numbers(text)
    if len(numbers) != 1:
        return None
    rest = NUMBER_RE.sub(" ", text, count=1)
    return numbers[0] if not normalize_text(rest) else None


def span_matches(predicted: str, reference: str, scale: float) -> bool:
    gold_number = one_number(reference)
    pred_number = one_number(predicted)
    if gold_number is not None and pred_number is not None:
        value, factor, percent = gold_number
        return number_matches(pred_number, value, factor if factor != 1.0 else scale, (0.01,) if percent else ())
    return normalize_text(predicted) == normalize_text(reference)


def split_answers(answer: str, expected: int) -> list[str]:
    """The reply's answers: the whole answer when the reference has one; else split at `|`, else `;`, else line
    breaks, else at `, ` (not a thousands comma) or ` and `."""
    if expected == 1:
        return [answer.strip()]
    for separator in (r"\|", r";", r"\n"):
        parts = [p.strip() for p in re.split(separator, answer) if p.strip()]
        if len(parts) > 1:
            return parts
    parts = [p.strip() for p in re.split(r",\s+|\s+and\s+", answer) if p.strip()]
    return parts if len(parts) > 1 else [answer.strip()]


def spans_match(answer: str, references: Sequence[str], scale: float) -> bool:
    """Each reference matched by a different part of the reply, and no part left over."""
    parts = split_answers(answer, len(references))
    if len(parts) != len(references):
        return False
    unmatched = list(parts)
    for reference in references:
        hit = next((p for p in unmatched if span_matches(p, reference, scale)), None)
        if hit is None:
            return False
        unmatched.remove(hit)
    return True


def score(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """`correct`, `answer` (the text of the last `<answer>` tag or None) and `category`: correct, no_answer,
    unparsable (a number item whose answer holds no number), wrong_value or wrong_span."""
    answer = extract_answer(completion)
    if answer is None:
        return {"correct": False, "answer": None, "category": "no_answer"}
    scale = SCALES[item.get("scale") or ""]
    if item["kind"] == "number":
        numbers = read_numbers(answer)
        if not numbers:
            return {"correct": False, "answer": answer, "category": "unparsable"}
        correct = any(
            number_matches(numbers[0], reference, scale, item.get("percent_forms", ()))
            for reference in item["answer_values"]
        )
        return {"correct": correct, "answer": answer, "category": "correct" if correct else "wrong_value"}
    correct = spans_match(answer, item["answer"], scale)
    return {"correct": correct, "answer": answer, "category": "correct" if correct else "wrong_span"}
