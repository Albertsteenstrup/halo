"""Teacher hint (`privileged_solution`) for one Python item, built from one failed base rollout.

Five parts in the order of the SQL hints: failure mode with base pass rate, where the answer differs (the first
failing hidden test), the failed code, the family pitfall rule and the verified gold solution.
"""

from __future__ import annotations

from typing import Any

from competition_ft.build_diag_opsd_data import _compact_sql_snippet
from competition_ft.generality.python.check import extract_code


def _where(result: dict[str, Any]) -> str:
    failure = result["first_failure"]
    if result["category"] == "no_code":
        return "the answer holds no ```python code block (it may have been cut off at the token limit)."
    if failure["stage"] != "test":
        return f"the code fails before any test runs: {failure['error']}."
    outcome = f"got {failure['got']}" if failure["got"] is not None else failure["error"]
    return (
        f"passes {result['n_passed']}/{result['n_tests']} hidden tests; first failing test {failure['call']}: "
        f"expected {failure['expected']}, {outcome}."
    )


def build_hint(
    item: dict[str, Any], failed_completion: str, check_result: dict[str, Any], pass_rate: tuple[int, int]
) -> str:
    """`pass_rate` is (rollouts passed, rollouts run), shown as 'n/k' like the SQL hints."""
    if check_result["passed_all"]:
        raise ValueError(f"{item['id']}: a hint needs a failed rollout")
    n_pass, n_total = pass_rate
    code = extract_code(failed_completion, item["entry_point"])
    failed = _compact_sql_snippet(code) if code else "no ```python block extracted."
    return "\n".join(
        [
            f"Base model failure mode: {check_result['category']} (base pass rate: {n_pass}/{n_total}).",
            f"Hidden-test diagnosis: {_where(check_result)}",
            f"Base model failed code: {failed}",
            f"Family pitfall rule: {item['pitfall']}",
            f"Verified gold Python:\n{item['solution']}",
        ]
    )
