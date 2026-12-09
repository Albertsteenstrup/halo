"""Build the privileged teacher hint for a math training row from one failed base rollout.

Five parts, in the order of the SQL hint: failure mode and base pass rate, where the answer differs, the failed
solution, the family's pitfall rule and the verified gold worked solution.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from competition_ft.generality.math.check import TOLERANCE, numbers_in

MAX_FAILED_CHARS = 360
_WS_RE = re.compile(r"\s+")


def truncate(text: str, max_chars: int = MAX_FAILED_CHARS) -> str:
    collapsed = _WS_RE.sub(" ", text or "").strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def first_missing_intermediate(item: Mapping[str, Any], completion: str) -> tuple[str, str] | None:
    """The first (name, value) of the item's intermediates that no number in `completion` equals, or None.

    A value with no exact 4-place decimal form (such as 1/12) also counts as written when a number within 0.005 of it
    appears.
    """
    written = numbers_in(completion)
    for name, value in item["intermediates"]:
        target = Fraction(value)
        close = TOLERANCE if (target * 10**4).denominator == 1 else Fraction(1, 200)
        if not any(abs(x - target) <= close for x in written):
            return name, value
    return None


def build_hint(
    item: Mapping[str, Any], failed_completion: str, check_result: Mapping[str, Any], pass_rate: tuple[int, int]
) -> str:
    """The `privileged_solution` text; `pass_rate` is (base rollouts correct, base rollouts)."""
    n_pass, n_total = pass_rate
    parsed, gold = check_result["parsed"], item["answer"]
    if parsed is None:
        differs = f"no number in an <answer> tag; the verified answer is {gold}"
    else:
        differs = f"the failed answer is {parsed:.12g} but the verified answer is {gold}"
    missing = first_missing_intermediate(item, failed_completion)
    if missing is None:
        differs += "; every intermediate value of the gold solution appears in the failed solution"
    else:
        differs += f"; the first intermediate value missing from the failed solution is {missing[0]} = {missing[1]}"
    return "\n".join(
        [
            f"Base model failure mode: {check_result['category']} (base pass rate: {n_pass}/{n_total}).",
            f"Where the answer differs: {differs}.",
            f"Base model failed solution: {truncate(failed_completion) or '(empty)'}",
            f"Family pitfall rule: {item['pitfall']}",
            f"Verified gold solution:\n{item['solution']}",
        ]
    )
