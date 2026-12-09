"""CPU-only tests for the Diag-OPSD counterfactual row-level execution diff."""

from __future__ import annotations

import fnmatch
import unittest
from pathlib import Path

import yaml

from competition_ft import build_diag_opsd_data as builder

DDL = """
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer TEXT NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL
);
"""

PRIMARY_INSERTS = """
INSERT INTO orders VALUES (1, 'Alice', 100.0, 'paid');
INSERT INTO orders VALUES (2, 'Alice', 50.0, 'paid');
INSERT INTO orders VALUES (3, 'Bob', 80.0, 'void');
INSERT INTO orders VALUES (4, 'Cara', 200.0, 'paid');
"""

SHADOW_INSERTS = """
INSERT INTO orders VALUES (10, 'Dan', 300.0, 'paid');
INSERT INTO orders VALUES (11, 'Eva', 40.0, 'void');
INSERT INTO orders VALUES (12, 'Eva', 60.0, 'paid');
INSERT INTO orders VALUES (13, 'Frank', 120.0, 'paid');
"""

GOLD_SQL = (
    "SELECT customer, ROUND(SUM(amount), 2) AS total_paid "
    "FROM orders WHERE status = 'paid' GROUP BY customer ORDER BY customer;"
)

OVERFIT_SQL = (
    "SELECT 'Alice' AS customer, 150.0 AS total_paid "
    "UNION ALL SELECT 'Cara', 200.0;"
)

WRONG_VALUE_SQL = (
    "SELECT customer, ROUND(SUM(amount), 2) AS total_paid "
    "FROM orders GROUP BY customer ORDER BY customer;"
)

ALIASED_MATCH_SQL = (
    "SELECT customer, ROUND(SUM(amount), 2) AS total "
    "FROM orders WHERE status = 'paid' GROUP BY customer ORDER BY customer;"
)

ALIASED_WRONG_VALUE_SQL = (
    "SELECT customer AS person, ROUND(SUM(amount), 2) AS total "
    "FROM orders GROUP BY customer ORDER BY customer;"
)

EMPTY_SQL = (
    "SELECT customer, ROUND(SUM(amount), 2) AS total_paid "
    "FROM orders WHERE status = 'missing' GROUP BY customer;"
)

REVERSED_SQL = (
    "SELECT customer, ROUND(SUM(amount), 2) AS total_paid "
    "FROM orders WHERE status = 'paid' GROUP BY customer ORDER BY customer DESC;"
)

SHAPE_MISMATCH_SQL = "SELECT customer FROM orders WHERE status = 'paid';"
SCHEMA_ERROR_SQL = "SELECT customer, nonexistent_col FROM orders;"


def _row(order_sensitive: bool) -> dict:
    return {
        "id": "row_1",
        "ddl": DDL,
        "primary_inserts": PRIMARY_INSERTS,
        "shadow_inserts": SHADOW_INSERTS,
        "gold_sql": GOLD_SQL,
        "question": "Total paid amount per customer.",
        "order_sensitive": order_sensitive,
    }


def _rollout(sql: str, error_category: str) -> dict:
    return {
        "seed": 0,
        "dual_db_exact": False,
        "error_category": error_category,
        "messages": [
            {"role": "assistant", "content": f"<final_sql>\n{sql}\n</final_sql>"},
        ],
    }


class TestExecutionDiff(unittest.TestCase):
    def _diff(self, failed_sql: str, *, order_sensitive: bool = False, **kwargs) -> str | None:
        return builder.build_failed_sql_execution_diff(
            failed_sql,
            GOLD_SQL,
            ddl=DDL,
            primary_inserts=PRIMARY_INSERTS,
            shadow_inserts=SHADOW_INSERTS,
            order_sensitive=order_sensitive,
            **kwargs,
        )

    def test_primary_only_overfit_reports_shadow_difference_only(self) -> None:
        diff = self._diff(OVERFIT_SQL, order_sensitive=True)
        self.assertIsNotNone(diff)
        self.assertNotIn("primary:", diff)
        self.assertIn("shadow:", diff)
        self.assertIn("row 0", diff)

    def test_value_mismatch_reports_first_differing_cell_per_database(self) -> None:
        diff = self._diff(WRONG_VALUE_SQL)
        self.assertIsNotNone(diff)
        self.assertIn("primary: row 1 col `customer` pred 'Bob' vs gold 'Cara'", diff)
        self.assertIn("shadow: row 1", diff)

    def test_order_sensitive_controls_row_order_difference(self) -> None:
        sensitive = self._diff(REVERSED_SQL, order_sensitive=True)
        self.assertIsNotNone(sensitive)
        self.assertIn("primary: row 0", sensitive)
        self.assertIn("shadow: row 0", sensitive)

        insensitive = self._diff(REVERSED_SQL, order_sensitive=False)
        self.assertIsNone(insensitive)

    def test_differing_aliases_with_matching_values_return_none(self) -> None:
        self.assertIsNone(self._diff(ALIASED_MATCH_SQL))

    def test_differing_aliases_with_value_mismatch_report_the_cell(self) -> None:
        diff = self._diff(ALIASED_WRONG_VALUE_SQL)
        self.assertIsNotNone(diff)
        self.assertNotIn("columns differ", diff)
        self.assertIn("primary: row 1 col `person` pred 'Bob' vs gold 'Cara'", diff)
        self.assertIn("shadow: row 1", diff)

    def test_shape_mismatch_reports_columns(self) -> None:
        diff = self._diff(SHAPE_MISMATCH_SQL)
        self.assertIsNotNone(diff)
        self.assertIn("columns differ", diff)
        self.assertIn("gold [customer, total_paid]", diff)

    def test_empty_result_reports_row_count_difference(self) -> None:
        diff = self._diff(EMPTY_SQL)
        self.assertIsNotNone(diff)
        self.assertIn("primary: row count differs (pred 0 vs gold 2)", diff)
        self.assertIn("shadow: row count differs (pred 0 vs gold 3)", diff)

    def test_execution_error_returns_none(self) -> None:
        self.assertIsNone(self._diff(SCHEMA_ERROR_SQL))

    def test_identical_results_return_none(self) -> None:
        diff = builder.build_failed_sql_execution_diff(
            EMPTY_SQL,
            EMPTY_SQL,
            ddl=DDL,
            primary_inserts=PRIMARY_INSERTS,
            shadow_inserts=SHADOW_INSERTS,
        )
        self.assertIsNone(diff)

    def test_matching_gold_returns_none(self) -> None:
        self.assertIsNone(self._diff(GOLD_SQL))

    def test_long_values_are_truncated_and_text_is_bounded(self) -> None:
        long_pred = "SELECT '" + "a" * 200 + "' AS v;"
        long_gold = "SELECT '" + "b" * 200 + "' AS v;"
        diff = builder.build_failed_sql_execution_diff(
            long_pred,
            long_gold,
            ddl=DDL,
            primary_inserts=PRIMARY_INSERTS,
            shadow_inserts=SHADOW_INSERTS,
            max_cell_chars=12,
            max_total_chars=80,
        )
        self.assertIsNotNone(diff)
        self.assertLessEqual(len(diff), 80)
        self.assertIn("...", diff)


class TestDiagnosisIntegration(unittest.TestCase):
    def test_overfit_diagnosis_details_carry_row_level_diff(self) -> None:
        diagnosis = builder.diagnose_failed_rollout(
            _row(order_sensitive=True), _rollout(OVERFIT_SQL, "primary_only_overfit")
        )
        self.assertEqual(diagnosis["error_category"], "primary_only_overfit")
        self.assertIn("row-level diff:", diagnosis["details"])
        self.assertIn("shadow:", diagnosis["details"])

    def test_execution_failure_keeps_details_unchanged(self) -> None:
        diagnosis = builder.diagnose_failed_rollout(
            _row(order_sensitive=False), _rollout(SCHEMA_ERROR_SQL, "schema_error")
        )
        self.assertEqual(diagnosis["error_category"], "schema_error")
        self.assertNotIn("row-level diff:", diagnosis["details"])
        self.assertIn("no such column", diagnosis["details"])

    def test_privileged_context_includes_row_level_diff(self) -> None:
        row = _row(order_sensitive=True)
        diagnosis = builder.diagnose_failed_rollout(
            row, _rollout(OVERFIT_SQL, "primary_only_overfit")
        )
        privileged = builder.build_privileged_diagnostic_context(
            row, n_pass=0, n_total=1, failure_diagnosis=diagnosis
        )
        self.assertIn("row-level diff:", privileged)
        self.assertIn("shadow:", privileged)


class TestSelectiveUnfreezeConfig(unittest.TestCase):
    CONFIG_PATH = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "diag-opsd-ministral3-8b-top8-unfreeze.yaml"
    )
    LANGUAGE_LAYER_COUNT = 34

    def test_patterns_select_exactly_language_layers_26_through_33(self) -> None:
        config = yaml.safe_load(self.CONFIG_PATH.read_text(encoding="utf-8"))
        patterns = config["unfreeze_layers_patterns"]
        self.assertEqual(len(patterns), 8)

        language_modules = [
            f"model.language_model.layers.{index}.self_attn.q_proj"
            for index in range(self.LANGUAGE_LAYER_COUNT)
        ]
        vision_modules = [
            "model.vision_tower.encoder.layers.32.self_attn.q_proj",
            "model.vision_tower.patch_conv",
            "model.multi_modal_projector.linear_1",
        ]
        modules = language_modules + vision_modules

        selected = {
            name
            for name in modules
            if any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
        }
        expected = {language_modules[index] for index in range(26, 34)}
        self.assertEqual(selected, expected)
        self.assertFalse(selected.intersection(vision_modules))


if __name__ == "__main__":
    unittest.main()
