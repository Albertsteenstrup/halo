"""Unit tests for competition_ft.sql_verifier."""

from __future__ import annotations

import time
import unittest

from competition_ft.sql_verifier import (
    DualDBGrade,
    ExecResult,
    compare_results,
    execute_readonly_sql,
    extract_final_sql,
    extract_probe_sql,
    is_single_readonly_statement,
    verify_dual_db,
)


SAMPLE_DDL = """
CREATE TABLE departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dept_id INTEGER NOT NULL,
    salary REAL NOT NULL,
    bonus REAL
);
CREATE VIEW high_earners AS
SELECT name, salary FROM employees WHERE salary >= 100.0;
"""

PRIMARY_INSERTS = """
INSERT INTO departments VALUES (1, 'Eng'), (2, 'Sales');
INSERT INTO employees VALUES
    (1, 'Alice', 1, 120.0, 10.0),
    (2, 'Bob', 1, 100.0, NULL),
    (3, 'Carol', 2, 80.0, 5.0);
"""

SHADOW_INSERTS = """
INSERT INTO departments VALUES (1, 'Ops'), (2, 'HR'), (3, 'Eng');
INSERT INTO employees VALUES
    (10, 'Dan', 1, 200.0, 20.0),
    (11, 'Eve', 2, 150.0, NULL),
    (12, 'Frank', 3, 95.0, 15.0),
    (13, 'Grace', 3, 110.0, 0.0);
"""


class TestExtraction(unittest.TestCase):
    def test_extract_final_sql_basic_and_case_insensitive(self) -> None:
        text = "Reasoning...\n<FINAL_SQL>\nSELECT id, name FROM employees;\n</FINAL_SQL>"
        self.assertEqual(extract_final_sql(text), "SELECT id, name FROM employees;")

    def test_extract_final_sql_prefers_last_tag(self) -> None:
        text = (
            "<final_sql>SELECT 1</final_sql>\n"
            "Wait, let me fix that.\n"
            "<final_sql>SELECT 2</final_sql>"
        )
        self.assertEqual(extract_final_sql(text), "SELECT 2")

    def test_extract_final_sql_strips_inner_markdown_fence(self) -> None:
        text = "<final_sql>\n```sql\nSELECT COUNT(*) FROM employees;\n```\n</final_sql>"
        self.assertEqual(extract_final_sql(text), "SELECT COUNT(*) FROM employees;")

        text_plain_fence = "<final_sql>\n```\nSELECT 1\n```\n</final_sql>"
        self.assertEqual(extract_final_sql(text_plain_fence), "SELECT 1")

    def test_extract_final_sql_fallback_to_last_fenced_sql(self) -> None:
        text = (
            "First attempt:\n```sql\nSELECT 1;\n```\n"
            "Better query:\n```SQL\nSELECT 2;\n```\n"
            "Notes:\n```python\nprint('hi')\n```"
        )
        self.assertEqual(extract_final_sql(text), "SELECT 2;")

    def test_extract_final_sql_no_fallback_when_probe_tag_present(self) -> None:
        text = (
            "Draft:\n```sql\nSELECT 1;\n```\n"
            "<probe_sql>SELECT * FROM employees LIMIT 3;</probe_sql>"
        )
        self.assertIsNone(extract_final_sql(text))
        self.assertEqual(extract_probe_sql(text), "SELECT * FROM employees LIMIT 3;")

    def test_extract_probe_sql_suppressed_when_final_sql_present(self) -> None:
        text = (
            "<probe_sql>SELECT * FROM employees LIMIT 2;</probe_sql>\n"
            "<final_sql>SELECT COUNT(*) FROM employees;</final_sql>"
        )
        self.assertEqual(extract_final_sql(text), "SELECT COUNT(*) FROM employees;")
        self.assertIsNone(extract_probe_sql(text))

    def test_extract_probe_sql_strips_inner_fence_and_takes_last(self) -> None:
        text = (
            "<probe_sql>SELECT 1;</probe_sql>\n"
            "<probe_sql>\n```sql\nSELECT name FROM departments LIMIT 5;\n```\n</probe_sql>"
        )
        self.assertEqual(extract_probe_sql(text), "SELECT name FROM departments LIMIT 5;")

    def test_extract_missing_or_empty(self) -> None:
        self.assertIsNone(extract_final_sql(""))
        self.assertIsNone(extract_final_sql("No SQL here at all."))
        self.assertIsNone(extract_final_sql("```python\nx = 1\n```"))
        self.assertIsNone(extract_final_sql("<final_sql>   </final_sql>"))
        self.assertIsNone(extract_probe_sql("<probe_sql>  </probe_sql>"))


class TestReadOnlyValidation(unittest.TestCase):
    def test_valid_single_statements(self) -> None:
        valid_queries = [
            "SELECT 1",
            "SELECT * FROM employees;",
            "  -- leading comment\n/* block ; comment */\nSELECT name FROM employees; -- trailing",
            "SELECT 'a;b;c', 'escaped''; DROP TABLE employees;' FROM employees;",
            'SELECT "col;1", `col;2`, [col;3] FROM employees',
            "SELECT REPLACE(name, 'A', 'Z') FROM employees",
            "WITH cte AS (SELECT id FROM employees) SELECT * FROM cte;",
            (
                "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5), "
                "extra(y) AS (SELECT x * 2 FROM cnt) SELECT * FROM extra;"
            ),
        ]
        for q in valid_queries:
            ok, reason = is_single_readonly_statement(q)
            self.assertTrue(ok, f"Expected valid for {q!r}, got reason={reason!r}")
            self.assertIsNone(reason)

    def test_rejects_multi_statement_injection(self) -> None:
        bad_queries = [
            "SELECT 1; DROP TABLE employees;",
            "SELECT 1; SELECT 2",
            "SELECT 1; -- comment\nDELETE FROM employees;",
            "; SELECT 1",
            "SELECT 1;;",
            "SELECT 1; ATTACH DATABASE '/tmp/pwn.db' AS pwn;",
        ]
        for q in bad_queries:
            ok, reason = is_single_readonly_statement(q)
            self.assertFalse(ok, f"Expected rejection for {q!r}")
            self.assertIsNotNone(reason)

    def test_rejects_non_select_and_dml_cte(self) -> None:
        bad_queries = [
            "",
            "   -- only comment",
            ";",
            "INSERT INTO departments VALUES (9, 'Evil')",
            "UPDATE employees SET salary = 0",
            "DELETE FROM employees",
            "DROP TABLE employees",
            "ALTER TABLE employees ADD COLUMN x INT",
            "CREATE TABLE hack (x INT)",
            "ATTACH DATABASE ':memory:' AS hack",
            "DETACH DATABASE main",
            "PRAGMA table_info(employees)",
            "VACUUM",
            "REINDEX",
            "VALUES (1, 2)",
            "WITH c AS (SELECT 1) DELETE FROM employees WHERE id IN (SELECT * FROM c)",
            "WITH c(id) AS (SELECT 99) INSERT INTO departments VALUES (99, 'X')",
            "WITH c AS (SELECT 1) UPDATE employees SET salary = 1",
            "WITH c AS (SELECT 1) REPLACE INTO departments VALUES (1, 'X')",
        ]
        for q in bad_queries:
            ok, reason = is_single_readonly_statement(q)
            self.assertFalse(ok, f"Expected rejection for {q!r}")
            self.assertIsNotNone(reason)


class TestExecuteReadOnlySQL(unittest.TestCase):
    def test_basic_select_and_view_and_window_and_cte(self) -> None:
        res = execute_readonly_sql(
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            (
                "WITH dept_avg AS (SELECT dept_id, AVG(salary) AS avg_sal FROM employees GROUP BY dept_id) "
                "SELECT d.name, da.avg_sal, ROW_NUMBER() OVER (ORDER BY da.avg_sal DESC) AS rn "
                "FROM departments d JOIN dept_avg da ON d.id = da.dept_id ORDER BY rn"
            ),
        )
        self.assertTrue(res.ok, res.error_message)
        self.assertEqual(res.columns, ["name", "avg_sal", "rn"])
        self.assertEqual(res.rows, [("Eng", 110.0, 1), ("Sales", 80.0, 2)])
        self.assertIsNone(res.error_type)
        self.assertGreaterEqual(res.elapsed_ms, 0.0)

        view_res = execute_readonly_sql(
            SAMPLE_DDL, PRIMARY_INSERTS, "SELECT name FROM high_earners ORDER BY name"
        )
        self.assertTrue(view_res.ok)
        self.assertEqual(view_res.rows, [("Alice",), ("Bob",)])

    def test_max_rows_limit(self) -> None:
        res = execute_readonly_sql(
            "",
            "",
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r WHERE x < 100) SELECT x FROM r",
            max_rows=10,
        )
        self.assertTrue(res.ok)
        self.assertEqual(len(res.rows), 10)
        self.assertEqual(res.rows[0], (1,))
        self.assertEqual(res.rows[-1], (10,))

    def test_authorizer_blocks_pragma_table_valued_function_and_load_extension(self) -> None:
        res_pragma = execute_readonly_sql(
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            "SELECT * FROM pragma_table_info('employees')",
        )
        self.assertFalse(res_pragma.ok)
        self.assertEqual(res_pragma.error_type, "non_readonly")

        res_dblist = execute_readonly_sql(
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            "SELECT * FROM pragma_database_list",
        )
        self.assertFalse(res_dblist.ok)
        self.assertEqual(res_dblist.error_type, "non_readonly")

        res_ext = execute_readonly_sql(
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            "SELECT load_extension('/tmp/fake.so')",
        )
        self.assertFalse(res_ext.ok)
        self.assertIn(res_ext.error_type, ("non_readonly", "runtime_error"))

    def test_infinite_recursive_cte_timeout(self) -> None:
        t0 = time.monotonic()
        res = execute_readonly_sql(
            "",
            "",
            "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) SELECT COUNT(*) FROM inf",
            timeout_ms=80,
        )
        elapsed = (time.monotonic() - t0) * 1000.0
        self.assertFalse(res.ok)
        self.assertEqual(res.error_type, "timeout")
        self.assertLess(elapsed, 2000.0)

    def test_error_classification(self) -> None:
        syn = execute_readonly_sql(SAMPLE_DDL, PRIMARY_INSERTS, "SELECT * FORM employees")
        self.assertFalse(syn.ok)
        self.assertEqual(syn.error_type, "syntax_error")

        unterm = execute_readonly_sql(SAMPLE_DDL, PRIMARY_INSERTS, "SELECT 'unterminated")
        self.assertFalse(unterm.ok)
        self.assertEqual(unterm.error_type, "syntax_error")

        no_tbl = execute_readonly_sql(SAMPLE_DDL, PRIMARY_INSERTS, "SELECT * FROM ghosts")
        self.assertFalse(no_tbl.ok)
        self.assertEqual(no_tbl.error_type, "schema_error")

        no_col = execute_readonly_sql(SAMPLE_DDL, PRIMARY_INSERTS, "SELECT nonexistent FROM employees")
        self.assertFalse(no_col.ok)
        self.assertEqual(no_col.error_type, "schema_error")

        ambig = execute_readonly_sql(
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            "SELECT id FROM employees e JOIN departments d ON e.dept_id = d.id",
        )
        self.assertFalse(ambig.ok)
        self.assertEqual(ambig.error_type, "schema_error")

        runtime = execute_readonly_sql(
            SAMPLE_DDL, PRIMARY_INSERTS, "SELECT COUNT(COUNT(*)) FROM employees"
        )
        self.assertFalse(runtime.ok)
        self.assertEqual(runtime.error_type, "runtime_error")


class TestCompareResults(unittest.TestCase):
    @staticmethod
    def _res(cols: list[str], rows: list[tuple], ok: bool = True) -> ExecResult:
        return ExecResult(
            ok=ok,
            columns=cols,
            rows=rows,
            error_type=None if ok else "runtime_error",
            error_message=None if ok else "err",
            elapsed_ms=1.0,
        )

    def test_null_handling(self) -> None:
        a = self._res(["x", "y"], [(1, None), (2, "ok")])
        b = self._res(["x", "y"], [(2, "ok"), (1, None)])
        self.assertTrue(compare_results(a, b, order_sensitive=False))
        self.assertFalse(compare_results(a, b, order_sensitive=True))

        c = self._res(["x", "y"], [(1, ""), (2, "ok")])
        self.assertFalse(compare_results(a, c))
        d = self._res(["x", "y"], [(1, 0), (2, "ok")])
        self.assertFalse(compare_results(a, d))

    def test_float_precision_and_int_float_equivalence(self) -> None:
        pred = self._res(["a", "b"], [(5, 33.3333), (10000.5, -0.0)])
        gold = self._res(["a", "b"], [(5.0, 33.33333), (10000.0, 0.0)])
        self.assertTrue(compare_results(pred, gold, order_sensitive=True))

        off = self._res(["a", "b"], [(5, 33.35), (10000.5, 0.0)])
        self.assertFalse(compare_results(off, gold, order_sensitive=True))

    def test_bool_not_confused_with_int(self) -> None:
        pred = self._res(["x"], [(True,)])
        gold = self._res(["x"], [(1,)])
        self.assertFalse(compare_results(pred, gold))

    def test_string_comparison_exact_except_trailing_crlf(self) -> None:
        self.assertTrue(
            compare_results(
                self._res(["s"], [("hello\r\n",)]),
                self._res(["s"], [("hello",)]),
            )
        )
        self.assertFalse(
            compare_results(
                self._res(["s"], [("hello ",)]),
                self._res(["s"], [("hello",)]),
            )
        )
        self.assertFalse(
            compare_results(
                self._res(["s"], [("5",)]),
                self._res(["s"], [(5,)]),
            )
        )

    def test_order_sensitive_vs_unordered_multiset(self) -> None:
        pred = self._res(["n"], [(2,), (1,), (1,)])
        gold = self._res(["n"], [(1,), (2,), (1,)])
        self.assertTrue(compare_results(pred, gold, order_sensitive=False))
        self.assertFalse(compare_results(pred, gold, order_sensitive=True))

        wrong_mult = self._res(["n"], [(2,), (2,), (1,)])
        self.assertFalse(compare_results(wrong_mult, gold, order_sensitive=False))

    def test_unordered_float_boundary_rounding_and_bipartite_matching(self) -> None:
        # Crosses 4-decimal rounding boundary (0.000049 -> 0.0000, 0.000051 -> 0.0001)
        pred_1d = self._res(["k", "v"], [("a", 0.000051), ("b", 1.0)])
        gold_1d = self._res(["k", "v"], [("b", 1.0), ("a", 0.000049)])
        self.assertTrue(compare_results(pred_1d, gold_1d, order_sensitive=False))

        # 1D interval overlap where naive exact-first cancellation would fail
        pred_overlap = self._res(["v"], [(0.00008,), (0.00015,)])
        gold_overlap = self._res(["v"], [(0.0,), (0.00008,)])
        self.assertTrue(compare_results(pred_overlap, gold_overlap, order_sensitive=False))

        # 2D multi-float greedy trap: (0.00005, 0.0) matches both gold rows,
        # while (0.00015, 0.0) only matches (0.00008, 0.0)
        pred_2d = self._res(["x", "y"], [(0.00005, 0.0), (0.00015, 0.0)])
        gold_2d = self._res(["x", "y"], [(0.00008, 0.0), (0.0, 0.0)])
        self.assertTrue(compare_results(pred_2d, gold_2d, order_sensitive=False))

        # Large numbers relative tolerance unordered
        pred_big = self._res(["k", "v"], [("b", 20001.5), ("a", 10000.8)])
        gold_big = self._res(["k", "v"], [("a", 10000.0), ("b", 20000.0)])
        self.assertTrue(compare_results(pred_big, gold_big, order_sensitive=False))

    def test_mismatched_ok_columns_or_rows(self) -> None:
        ok_res = self._res(["a"], [(1,)])
        bad_res = self._res(["a"], [(1,)], ok=False)
        self.assertFalse(compare_results(ok_res, bad_res))
        self.assertFalse(compare_results(bad_res, ok_res))
        self.assertFalse(compare_results(self._res(["a", "b"], [(1, 2)]), ok_res))
        self.assertFalse(compare_results(self._res(["a"], [(1,), (2,)]), ok_res))
        self.assertTrue(compare_results(self._res(["a"], []), self._res(["x"], [])))


class TestVerifyDualDB(unittest.TestCase):
    def test_exact_match(self) -> None:
        gold = "SELECT d.name, SUM(e.salary) FROM departments d JOIN employees e ON d.id = e.dept_id GROUP BY d.name"
        pred = f"Let me compute the totals.\n<final_sql>\n{gold};\n</final_sql>"
        grade = verify_dual_db(pred, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
        self.assertIsInstance(grade, DualDBGrade)
        self.assertTrue(grade.dual_exact)
        self.assertTrue(grade.primary_exact)
        self.assertTrue(grade.shadow_exact)
        self.assertTrue(grade.primary_exec_ok)
        self.assertTrue(grade.shadow_exec_ok)
        self.assertTrue(grade.format_valid)
        self.assertTrue(grade.column_count_match)
        self.assertEqual(grade.error_category, "exact_match")
        self.assertEqual(grade.reward, 1.0)

    def test_primary_only_overfit_hardcoded_constant(self) -> None:
        # Primary total salary = 120 + 100 + 80 = 300; Shadow total = 550
        gold = "SELECT SUM(salary) FROM employees"
        hardcoded = "<final_sql>SELECT 300.0</final_sql>"
        grade = verify_dual_db(hardcoded, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
        self.assertFalse(grade.dual_exact)
        self.assertTrue(grade.primary_exact)
        self.assertFalse(grade.shadow_exact)
        self.assertTrue(grade.primary_exec_ok)
        self.assertTrue(grade.shadow_exec_ok)
        self.assertTrue(grade.column_count_match)
        self.assertEqual(grade.error_category, "primary_only_overfit")
        self.assertEqual(grade.reward, 0.15)

    def test_primary_only_overfit_wrong_filter_matching_primary(self) -> None:
        # On primary, dept_id = 1 is 'Eng' (salary sum 220). On shadow, 'Eng' is dept_id = 3 (sum 205), while dept_id = 1 is 'Ops' (200)!
        gold = (
            "SELECT SUM(e.salary) FROM employees e "
            "JOIN departments d ON e.dept_id = d.id WHERE d.name = 'Eng'"
        )
        overfit = "<final_sql>SELECT SUM(salary) FROM employees WHERE dept_id = 1</final_sql>"
        grade = verify_dual_db(overfit, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
        self.assertFalse(grade.dual_exact)
        self.assertTrue(grade.primary_exact)
        self.assertFalse(grade.shadow_exact)
        self.assertEqual(grade.error_category, "primary_only_overfit")
        self.assertEqual(grade.reward, 0.15)

    def test_format_missing(self) -> None:
        gold = "SELECT COUNT(*) FROM employees"
        grade = verify_dual_db(
            "I think the answer is 3.",
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
        )
        self.assertFalse(grade.format_valid)
        self.assertEqual(grade.error_category, "format_missing")
        self.assertEqual(grade.reward, 0.0)

        grade_raw = verify_dual_db(
            "   ", SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold, raw_sql=True
        )
        self.assertFalse(grade_raw.format_valid)
        self.assertEqual(grade_raw.error_category, "format_missing")
        self.assertEqual(grade_raw.reward, 0.0)

    def test_non_readonly_categories(self) -> None:
        gold = "SELECT COUNT(*) FROM employees"
        for bad in [
            "<final_sql>DROP TABLE employees;</final_sql>",
            "<final_sql>SELECT 1; DELETE FROM employees;</final_sql>",
            "<final_sql>PRAGMA table_info(employees)</final_sql>",
            "<final_sql>SELECT * FROM pragma_table_info('employees')</final_sql>",
        ]:
            grade = verify_dual_db(bad, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
            self.assertTrue(grade.format_valid)
            self.assertFalse(grade.primary_exec_ok)
            self.assertEqual(grade.error_category, "non_readonly")
            self.assertEqual(grade.reward, 0.0)

    def test_syntax_schema_runtime_timeout_errors(self) -> None:
        gold = "SELECT COUNT(*) FROM employees"

        g_syn = verify_dual_db(
            "<final_sql>SELECT FROM employees</final_sql>",
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
        )
        self.assertEqual(g_syn.error_category, "syntax_error")
        self.assertEqual(g_syn.reward, 0.0)

        g_sch = verify_dual_db(
            "<final_sql>SELECT bogus FROM employees</final_sql>",
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
        )
        self.assertEqual(g_sch.error_category, "schema_error")
        self.assertEqual(g_sch.reward, 0.0)

        g_run = verify_dual_db(
            "<final_sql>SELECT COUNT(COUNT(*)) FROM employees</final_sql>",
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
        )
        self.assertEqual(g_run.error_category, "runtime_error")
        self.assertEqual(g_run.reward, 0.0)

        g_to = verify_dual_db(
            "<final_sql>WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT COUNT(*) FROM r</final_sql>",
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
        )
        self.assertEqual(g_to.error_category, "timeout")
        self.assertEqual(g_to.reward, 0.0)

    def test_wrong_columns(self) -> None:
        gold = "SELECT name FROM employees"
        pred = "<final_sql>SELECT id, name FROM employees</final_sql>"
        grade = verify_dual_db(pred, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
        self.assertTrue(grade.primary_exec_ok)
        self.assertTrue(grade.shadow_exec_ok)
        self.assertFalse(grade.column_count_match)
        self.assertEqual(grade.error_category, "wrong_columns")
        self.assertEqual(grade.reward, 0.0)

    def test_empty_result(self) -> None:
        gold = "SELECT name FROM employees WHERE salary >= 100"
        pred = "<final_sql>SELECT name FROM employees WHERE salary > 99999</final_sql>"
        grade = verify_dual_db(pred, SAMPLE_DDL, PRIMARY_INSERTS, SHADOW_INSERTS, gold)
        self.assertTrue(grade.primary_exec_ok)
        self.assertTrue(grade.shadow_exec_ok)
        self.assertTrue(grade.column_count_match)
        self.assertEqual(grade.error_category, "empty_result")
        self.assertEqual(grade.reward, 0.15)

    def test_value_mismatch_and_order_sensitivity(self) -> None:
        gold = "SELECT name FROM employees ORDER BY salary DESC"
        pred_asc = "SELECT name FROM employees ORDER BY salary ASC"

        grade_unordered = verify_dual_db(
            pred_asc,
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
            order_sensitive=False,
            raw_sql=True,
        )
        self.assertTrue(grade_unordered.dual_exact)
        self.assertEqual(grade_unordered.error_category, "exact_match")
        self.assertEqual(grade_unordered.reward, 1.0)

        grade_ordered = verify_dual_db(
            pred_asc,
            SAMPLE_DDL,
            PRIMARY_INSERTS,
            SHADOW_INSERTS,
            gold,
            order_sensitive=True,
            raw_sql=True,
        )
        self.assertFalse(grade_ordered.dual_exact)
        self.assertEqual(grade_ordered.error_category, "value_mismatch")
        self.assertEqual(grade_ordered.reward, 0.15)


if __name__ == "__main__":
    unittest.main()
