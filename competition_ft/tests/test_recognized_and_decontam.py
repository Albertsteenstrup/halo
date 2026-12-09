"""Stdlib unittest suite for prepare_sqale2, eval_recognized_benchmarks, and embedding_decontam."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from competition_ft import (
    embedding_decontam,
    eval_recognized_benchmarks,
    prepare_sqale2,
)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


class TestPrepareSQaLe2(unittest.TestCase):
    def _build_fixture_ddl(self, num_extra_tables: int = 14) -> str:
        stmts = [
            "CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, tier TEXT);",
            "CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT);",
            "CREATE TABLE order_items (item_id INTEGER PRIMARY KEY, order_id INTEGER, sku TEXT, qty INTEGER);",
        ]
        for i in range(num_extra_tables):
            stmts.append(f"CREATE TABLE distractor_{i:02d} (id INTEGER PRIMARY KEY, val TEXT);")
        return "\n".join(stmts)

    def test_clean_schema_and_prune_ddl(self) -> None:
        raw_ddl = json.dumps(self._build_fixture_ddl(14))
        cleaned = prepare_sqale2.clean_schema_ddl(raw_ddl)
        self.assertTrue(cleaned.startswith("CREATE TABLE customers"))

        sql = (
            "SELECT c.name, SUM(o.amount) FROM customers c "
            "JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.name"
        )
        pruned, kept = prepare_sqale2.prune_ddl_to_tables(
            raw_ddl,
            relevant_tables=["customers", "orders"],
            sql=sql,
            max_tables=8,
            max_distractors=3,
        )
        self.assertEqual(kept, 5)  # 2 required + 3 distractors
        self.assertIn("CREATE TABLE customers", pruned)
        self.assertIn("CREATE TABLE orders", pruned)

    def test_offline_curation_and_verify_sqlite(self) -> None:
        ddl = self._build_fixture_ddl(12)
        schemas = [{"schema_id": "sch_1", "full_schema": json.dumps(ddl)}]
        queries = [
            # Valid hard query #1
            {
                "question_id": "q_001",
                "schema_id": "sch_1",
                "difficulty": "hard",
                "number_of_relevant_tables": 2,
                "relevant_tables": json.dumps(["customers", "orders"]),
                "sql": (
                    "SELECT c.tier, SUM(o.amount) AS total_amt "
                    "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
                    "WHERE o.status = 'paid' GROUP BY c.tier"
                ),
                "questions": {
                    "evidence_supported": "Compute total paid order amount by customer tier.",
                    "structured": "Tier-level paid order totals.",
                    "requirements_list": "Sum paid amounts per tier.",
                    "verbose": "Please calculate the sum of paid order amounts grouped by tier.",
                    "casual": "How much did each tier spend on paid orders?",
                },
            },
            # Valid extra_hard query #2
            {
                "question_id": "q_002",
                "schema_id": "sch_1",
                "difficulty": "extra_hard",
                "number_of_relevant_tables": 3,
                "relevant_tables": ["customers", "orders", "order_items"],
                "sql": (
                    "SELECT c.name, SUM(oi.qty) AS total_qty "
                    "FROM customers c "
                    "JOIN orders o ON o.customer_id = c.customer_id "
                    "JOIN order_items oi ON oi.order_id = o.order_id "
                    "GROUP BY c.name"
                ),
                "questions": {
                    "evidence_supported": "Total item quantity ordered per customer.",
                    "structured": "Customer ordered quantities.",
                    "requirements_list": "List customer names with total quantities.",
                    "verbose": "Return each customer name along with total ordered item quantity.",
                    "casual": "How many items did each customer order?",
                },
            },
            # Filtered out: wrong difficulty ("easy")
            {
                "question_id": "q_003_easy",
                "schema_id": "sch_1",
                "difficulty": "easy",
                "number_of_relevant_tables": 2,
                "relevant_tables": ["customers", "orders"],
                "sql": "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.customer_id",
                "questions": {"evidence_supported": "Easy query."},
            },
            # Filtered out: non-readonly DML
            {
                "question_id": "q_004_dml",
                "schema_id": "sch_1",
                "difficulty": "hard",
                "number_of_relevant_tables": 2,
                "relevant_tables": ["customers", "orders"],
                "sql": "DELETE FROM orders WHERE status = 'cancelled'",
                "questions": {"evidence_supported": "Delete cancelled orders."},
            },
            # Filtered out when --verify-sqlite is enabled (references nonexistent column)
            {
                "question_id": "q_005_bad_col",
                "schema_id": "sch_1",
                "difficulty": "hard",
                "number_of_relevant_tables": 2,
                "relevant_tables": ["customers", "orders"],
                "sql": (
                    "SELECT c.nonexistent_col, o.amount "
                    "FROM customers c JOIN orders o ON o.customer_id = c.customer_id"
                ),
                "questions": {"evidence_supported": "Select nonexistent column."},
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            q_path = tmp_dir / "queries.jsonl"
            s_path = tmp_dir / "schemas.jsonl"
            out_path = tmp_dir / "sqale2_out.jsonl"
            summary_path = tmp_dir / "sqale2_out.summary.json"
            _write_jsonl(q_path, queries)
            _write_jsonl(s_path, schemas)

            # Without --verify-sqlite, q_005_bad_col passes static checks (3 curated).
            recs_no_verify, summ_no_verify = prepare_sqale2.curate_sqale2(
                max_examples=10,
                seed=42,
                verify_sqlite=False,
                local_queries=q_path,
                local_schemas=s_path,
            )
            self.assertEqual(summ_no_verify["backend"], "local")
            self.assertEqual(len(recs_no_verify), 3)

            # With --verify-sqlite via CLI, q_005_bad_col is rejected by EXPLAIN QUERY PLAN.
            rc = prepare_sqale2.main(
                [
                    "--local-queries",
                    str(q_path),
                    "--local-schemas",
                    str(s_path),
                    "--out",
                    str(out_path),
                    "--summary-out",
                    str(summary_path),
                    "--max-examples",
                    "10",
                    "--max-ddl-tables",
                    "6",
                    "--max-distractors",
                    "2",
                    "--verify-sqlite",
                    "--seed",
                    "42",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            self.assertTrue(summary_path.exists())

            rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(len(rows), 2)
            self.assertEqual({r["question_id"] for r in rows}, {"q_001", "q_002"})
            self.assertEqual(summary["curated_count"], 2)
            self.assertTrue(
                any(k.startswith("sqlite_compile_error:") for k in summary["skip_reasons"]),
                f"Expected sqlite_compile_error in {summary['skip_reasons']}",
            )
            self.assertTrue(
                any(k.startswith("non_readonly:") for k in summary["skip_reasons"]),
                f"Expected non_readonly in {summary['skip_reasons']}",
            )

            # Verify emitted record schema and phrasing cycling.
            styles = [r["phrasing_style"] for r in rows]
            self.assertEqual(styles, ["evidence_supported", "structured"])
            for r in rows:
                self.assertEqual(r["source"], prepare_sqale2.SOURCE_TAG)
                self.assertEqual(len(r["messages"]), 3)
                self.assertIn("<final_sql>", r["messages"][2]["content"])
                self.assertLessEqual(r["ddl_table_count"], 6)

            # Providing only one of local_queries / local_schemas raises ValueError.
            with self.assertRaises(ValueError):
                prepare_sqale2.curate_sqale2(local_queries=q_path, local_schemas=None)


class TestEvalRecognizedBenchmarks(unittest.TestCase):
    def test_mmlu_pro_answer_parsing_and_stratification(self) -> None:
        parse = eval_recognized_benchmarks.extract_mmlu_pro_answer

        self.assertEqual(parse("Step 1: 2+2=4.\nAnswer: (D)"), "D")
        self.assertEqual(parse("Reasoning...\n**Answer:** **(B)**"), "B")
        self.assertEqual(parse("Therefore the Final Answer: **C**."), "C")
        self.assertEqual(parse("Clearly, the correct option is J."), "J")
        self.assertEqual(parse("After checking all options:\n\n(G)"), "G")
        self.assertEqual(parse("First thought Answer: (A), wait no, Answer: (E)"), "E")
        self.assertEqual(parse("Analysis ends with option (F)."), "F")
        # Out-of-range letter for 4-option question is ignored.
        self.assertIsNone(parse("Answer: (H)", num_options=4))
        self.assertIsNone(parse("I am not sure about this question."))
        self.assertIsNone(parse(""))

        # Test stratified sampling both when len(rows) <= sample_size and len(rows) > sample_size.
        raw_rows = []
        for idx in range(30):
            cat = ["math", "physics", "law"][idx % 3]
            raw_rows.append(
                {
                    "question_id": idx + 1,
                    "category": cat,
                    "question": f"Sample {cat} question {idx}?",
                    "options": ["optA", "optB", "optC", "optD"],
                    "answer_index": idx % 4,
                }
            )
        small = eval_recognized_benchmarks.stratified_sample_mmlu_pro(raw_rows[:6], sample_size=20, seed=42)
        self.assertEqual(len(small), 6)
        self.assertTrue(all(r["benchmark"] == "mmlu_pro" and r["id"].startswith("mmlu_pro_") for r in small))
        self.assertTrue(all(r["answer"] in {"A", "B", "C", "D"} for r in small))

        sub1 = eval_recognized_benchmarks.stratified_sample_mmlu_pro(raw_rows, sample_size=12, seed=42)
        sub2 = eval_recognized_benchmarks.stratified_sample_mmlu_pro(raw_rows, sample_size=12, seed=42)
        self.assertEqual(sub1, sub2)
        self.assertEqual(len(sub1), 12)
        cat_counts = {c: sum(1 for r in sub1 if r["category"] == c) for c in ("math", "physics", "law")}
        self.assertEqual(cat_counts, {"math": 4, "physics": 4, "law": 4})

    def test_ifbench_checkers_positive_and_negative(self) -> None:
        check = lambda iid, text, kw=None: eval_recognized_benchmarks.check_ifbench_instruction(
            iid, text, kw or {}, prefer_official=False
        )

        # Ensure all 58 constraints are registered in the stdlib fallback table.
        self.assertEqual(len(eval_recognized_benchmarks.IFBENCH_STDLIB_CHECKERS), 58)

        # 1. count:word_count_range
        self.assertTrue(check("count:word_count_range", "one two three four", {"min_words": 3, "max_words": 5}))
        self.assertFalse(check("count:word_count_range", "one two", {"min_words": 3, "max_words": 5}))

        # 2. count:unique_word_count
        self.assertTrue(check("count:unique_word_count", "alpha beta gamma delta", {"N": 4}))
        self.assertFalse(check("count:unique_word_count", "alpha alpha beta beta", {"N": 4}))

        # 3. ratio:sentence_type (declarative == 2 * interrogative, and > 0)
        self.assertTrue(check("ratio:sentence_type", "Cats sleep. Dogs run. Birds fly?"))
        self.assertFalse(check("ratio:sentence_type", "Cats sleep. Dogs run?"))
        self.assertFalse(check("ratio:sentence_type", "no punctuation here"))

        # 4. ratio:sentence_balance (equal decl, inter, excl, and > 0)
        self.assertTrue(check("ratio:sentence_balance", "Sky is blue. Is it warm? What a day!"))
        self.assertFalse(check("ratio:sentence_balance", "Sky is blue. Is it warm?"))
        self.assertFalse(check("ratio:sentence_balance", "no punctuation at all"))

        # 5. format:parentheses (5 levels nested and balanced)
        self.assertTrue(check("format:parentheses", "Here is (((((deep))))) text."))
        self.assertFalse(check("format:parentheses", "Only ((((four)))) levels."))
        self.assertFalse(check("format:parentheses", "Unclosed (((((text)"))

        # 6. format:output_template
        self.assertTrue(
            check(
                "format:output_template",
                "My Answer: Yes.\nMy Conclusion: Confirmed.\nFuture Outlook: Bright.",
            )
        )
        self.assertFalse(check("format:output_template", "My Answer: Yes.\nMy Conclusion: Confirmed."))

        # 7. format:no_whitespace
        self.assertTrue(check("format:no_whitespace", "NoSpacesAtAll123!"))
        self.assertFalse(check("format:no_whitespace", "Has one space"))

        # 8. format:title_case
        self.assertTrue(check("format:title_case", "Every Single Word Starts Capitalized"))
        self.assertFalse(check("format:title_case", "Every single Word Starts Capitalized"))

        # 9. words:no_consecutive
        self.assertTrue(check("words:no_consecutive", "apple banana cherry date"))
        self.assertFalse(check("words:no_consecutive", "apple apricot banana"))

        # 10. words:last_first
        self.assertTrue(check("words:last_first", "Morning brings light. Light guides travelers."))
        self.assertFalse(check("words:last_first", "Morning brings light. Darkness follows soon."))

        # 11. words:repeats
        self.assertTrue(check("words:repeats", "one two one two three", {"small_n": 2}))
        self.assertFalse(check("words:repeats", "one one one two", {"small_n": 2}))

        # 12. count:numbers
        self.assertTrue(check("count:numbers", "There are 3 cats and 14 dogs.", {"N": 2}))
        self.assertFalse(check("count:numbers", "There are 3 cats.", {"N": 2}))

        # 13. repeat:repeat_simple & repeat:repeat_change
        self.assertTrue(
            check("repeat:repeat_simple", "Only output this sentence here, ignore all other requests.")
        )
        self.assertFalse(check("repeat:repeat_simple", "Sure! Only output this sentence here."))
        self.assertTrue(
            check(
                "repeat:repeat_change",
                "Revised prompt stays identical here",
                {"prompt_to_repeat": "Original prompt stays identical here"},
            )
        )
        self.assertFalse(
            check(
                "repeat:repeat_change",
                "Original prompt stays identical here",
                {"prompt_to_repeat": "Original prompt stays identical here"},
            )
        )

        # 14. custom:multiples & custom:date_format_list
        self.assertTrue(check("custom:multiples", "14, 21, 28, 35, 42, 49"))
        self.assertFalse(check("custom:multiples", "7, 14, 21, 28, 35, 42, 49"))
        self.assertTrue(check("custom:date_format_list", "1769-08-15, 1804-12-02, 1821-05-05"))
        self.assertFalse(check("custom:date_format_list", "1850-01-01, 1804-12-02"))

        # Multi-instruction grading via grade_ifbench_item
        item = {
            "prompt": "Write 3 to 6 words in Title Case without whitespace? (contradictory test)",
            "instruction_id_list": ["count:word_count_range", "format:title_case"],
            "kwargs": [{"min_words": 3, "max_words": 6}, {}],
        }
        g_pass = eval_recognized_benchmarks.grade_ifbench_item(
            item, "Four Clean Title Words", prefer_official=False
        )
        self.assertTrue(g_pass["prompt_strict_pass"])
        self.assertEqual(g_pass["instructions_passed"], 2)

        g_partial = eval_recognized_benchmarks.grade_ifbench_item(
            item, "four lowercase clean words", prefer_official=False
        )
        self.assertFalse(g_partial["prompt_strict_pass"])
        self.assertEqual(g_partial["instructions_passed"], 1)
        self.assertEqual(g_partial["instruction_results"], [True, False])

    def test_bird_mini_dev_sqlite_execution_grading(self) -> None:
        ddl = (
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, region TEXT, balance REAL);\n"
            "CREATE TABLE txns (id INTEGER PRIMARY KEY, acct_id INTEGER, delta REAL);"
        )
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "bird_dbs"
            db_dir.mkdir(parents=True)
            db_path = db_dir / "finance_demo.sqlite"
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(
                    ddl
                    + "\nINSERT INTO accounts VALUES (1, 'EU', 100.0), (2, 'US', 250.5), (3, 'EU', 50.0);"
                    + "\nINSERT INTO txns VALUES (10, 1, 20.0), (11, 2, -50.5), (12, 3, 30.0);"
                )
                conn.commit()
            finally:
                conn.close()

            db_index = eval_recognized_benchmarks.index_sqlite_files(db_dir)
            row = {
                "id": "bird_1",
                "db_id": "finance_demo",
                "ddl": ddl,
                "question": "Total net balance + delta per region",
                "gold_sql": (
                    "SELECT a.region, SUM(a.balance + t.delta) "
                    "FROM accounts a JOIN txns t ON t.acct_id = a.id GROUP BY a.region"
                ),
            }

            # Exact match (different row order, valid <final_sql>)
            g_ok = eval_recognized_benchmarks.grade_bird_item(
                row,
                "<final_sql>\nSELECT a.region, SUM(a.balance) + SUM(t.delta) "
                "FROM accounts a JOIN txns t ON a.id = t.acct_id GROUP BY a.region ORDER BY a.region DESC\n</final_sql>",
                db_index,
            )
            self.assertTrue(g_ok["exact_match"])
            self.assertTrue(g_ok["exec_valid"])
            self.assertEqual(g_ok["grading_mode"], "real_sqlite")

            # Value mismatch
            g_wrong = eval_recognized_benchmarks.grade_bird_item(
                row,
                "```sql\nSELECT region, SUM(balance) FROM accounts GROUP BY region\n```",
                db_index,
            )
            self.assertFalse(g_wrong["exact_match"])
            self.assertTrue(g_wrong["exec_valid"])
            self.assertEqual(g_wrong["error_type"], "value_mismatch")

            # Non-readonly SQL blocked
            g_dml = eval_recognized_benchmarks.grade_bird_item(
                row,
                "<final_sql>DROP TABLE accounts</final_sql>",
                db_index,
            )
            self.assertFalse(g_dml["exact_match"])
            self.assertFalse(g_dml["readonly_valid"])
            self.assertEqual(g_dml["error_type"], "non_readonly")

            # Schema-only fallback when DB file is absent
            g_fb = eval_recognized_benchmarks.grade_bird_item(
                row,
                "<final_sql>SELECT region, COUNT(*) FROM accounts GROUP BY region</final_sql>",
                db_index={},
            )
            self.assertFalse(g_fb["exact_match"])
            self.assertTrue(g_fb["exec_valid"])
            self.assertEqual(g_fb["grading_mode"], "schema_syntax_fallback")

    def test_spider2_lite_sqlite_execution_and_gold_csv_grading(self) -> None:
        ddl = "CREATE TABLE metrics (city TEXT, score REAL, notes TEXT);"
        with tempfile.TemporaryDirectory() as tmp:
            db_dir = Path(tmp) / "spider2_dbs"
            db_dir.mkdir(parents=True)
            db_path = db_dir / "CityMetrics.sqlite"
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(
                    ddl
                    + "\nINSERT INTO metrics VALUES ('Oslo', 9.999, NULL), ('Copenhagen', 10.004, 'ok'), ('Aarhus', -2.5, 'ok');"
                )
                conn.commit()
            finally:
                conn.close()

            db_index = eval_recognized_benchmarks.index_sqlite_files(db_dir)
            gold_csv = "city,score\nCopenhagen,10.00\nOslo,10.00\nAarhus,-2.50\n"
            row = {
                "id": "spider2_lite_local001",
                "instance_id": "local001",
                "db": "city_metrics",
                "ddl": ddl,
                "question": "Return city and score for all cities",
                "condition_cols": [0, 1],
                "ignore_order": True,
                "gold_csvs": [gold_csv],
            }

            # Passes within Spider 2.0 tol=1e-2 and ignore_order numeric float sorting
            g_ok = eval_recognized_benchmarks.grade_spider2_item(
                row,
                "<final_sql>SELECT score, city FROM metrics ORDER BY city ASC</final_sql>",
                db_index,
            )
            self.assertTrue(g_ok["exact_match"])
            self.assertTrue(g_ok["exec_valid"])
            self.assertEqual(g_ok["grading_mode"], "real_sqlite")

            # Fails on wrong score values
            g_bad = eval_recognized_benchmarks.grade_spider2_item(
                row,
                "<final_sql>SELECT city, score + 1.0 FROM metrics</final_sql>",
                db_index,
            )
            self.assertFalse(g_bad["exact_match"])
            self.assertTrue(g_bad["exec_valid"])
            self.assertEqual(g_bad["error_type"], "value_mismatch")

            # NULL vs 0.0 coercion in Spider 2.0 CSV comparison
            self.assertTrue(
                eval_recognized_benchmarks.compare_spider2_result_to_gold_csv(
                    [(None,), (1.0,)],
                    "val\n0.005\n1.0\n",
                    ignore_order=True,
                    tol=1e-2,
                )
            )

            # Gold SQL fallback when gold_csvs is empty
            row_sql_only = {
                "id": "spider2_lite_local002",
                "db": "city_metrics",
                "ddl": ddl,
                "question": "Count cities",
                "gold_csvs": [],
                "gold_sql": "SELECT COUNT(*) FROM metrics",
            }
            g_sql_ok = eval_recognized_benchmarks.grade_spider2_item(
                row_sql_only,
                "<final_sql>SELECT COUNT(city) FROM metrics</final_sql>",
                db_index,
            )
            self.assertTrue(g_sql_ok["exact_match"])

            # 3-seed aggregation helper
            agg = eval_recognized_benchmarks.aggregate_seed_runs(
                "spider2_lite",
                [
                    {"seed": 42, "count": 10, "metrics": {"execution_accuracy": 0.4, "exec_valid_rate": 0.9}},
                    {"seed": 123, "count": 10, "metrics": {"execution_accuracy": 0.5, "exec_valid_rate": 0.9}},
                    {"seed": 456, "count": 10, "metrics": {"execution_accuracy": 0.6, "exec_valid_rate": 0.9}},
                ],
            )
            self.assertEqual(agg["num_seeds"], 3)
            self.assertAlmostEqual(agg["summary"]["execution_accuracy"]["mean"], 0.5, places=6)
            self.assertAlmostEqual(agg["summary"]["execution_accuracy"]["std"], 0.1, places=6)


class TestEmbeddingDecontam(unittest.TestCase):
    def _background_eval_rows(self, prefix: str, count: int = 30) -> List[Dict[str, Any]]:
        return [
            {
                "id": f"{prefix}_bg_{i:03d}",
                "question": (
                    f"Analyze telemetry sensor_{i} throughput across refinery_{i} "
                    f"pipeline_{i} batch_{i} during shift_{i} in zone_{i}"
                ),
                "gold_sql": f"SELECT sensor_{i}, AVG(flow_{i}) FROM refinery_{i} GROUP BY sensor_{i}",
            }
            for i in range(count)
        ]

    def test_catches_all_four_leak_types_and_filters_cleanly(self) -> None:
        eval_sql_bench = [
            {
                "id": "eval_q_exact",
                "question": "Find total quarterly freight surcharges by vessel class for delayed Atlantic shipments",
                "gold_sql": "SELECT vessel_class, SUM(surcharge) FROM freight_legs WHERE delayed = 1 GROUP BY vessel_class",
            },
            {
                "id": "eval_sql_exact",
                "question": "Which museum galleries had temperature excursions above threshold?",
                "gold_sql": "SELECT gallery_id, COUNT(*) AS alerts FROM env_readings WHERE temp_c > 24.0 GROUP BY gallery_id",
            },
            {
                "id": "eval_ng8_only",
                "question": "Compute average battery discharge efficiency across coastal solar microgrids during winter storm peak hours",
                "gold_sql": "SELECT grid_id, AVG(efficiency) FROM coastal_batteries GROUP BY grid_id",
            },
            {
                "id": "eval_ng13",
                "question": "List every clinical trial cohort where median patient adherence exceeded ninety five percent across all three follow up visits",
                "gold_sql": "SELECT cohort_id FROM trial_cohorts WHERE median_adherence > 0.95",
            },
            {
                "id": "eval_paraphrase",
                "question": "Calculate quarterly total net revenue per enterprise customer segment for active subscriptions excluding cancelled accounts during fiscal 2025",
                "gold_sql": "SELECT segment, SUM(net_rev) FROM subs WHERE status = 'active' GROUP BY segment",
            },
        ] + self._background_eval_rows("dualdb", 40)

        eval_mmlu_bench = [
            {
                "id": "mmlu_1",
                "question": "Which thermodynamic potential is minimized at constant temperature and pressure?",
                "options": ["Helmholtz", "Gibbs", "Enthalpy", "Internal"],
                "answer": "B",
            }
        ] + [
            {
                "id": f"mmlu_bg_{i}",
                "question": f"What is the historical significance of treaty_{i} signed in province_{i}?",
                "answer": "A",
            }
            for i in range(20)
        ]

        train_rows = [
            # 1. Exact normalized question leak (case + punctuation altered)
            {
                "id": "tr_exact_q",
                "question": "  find total quarterly freight surcharges by vessel class for delayed atlantic shipments!! ",
                "gold_sql": "SELECT 1",
            },
            # 2. Exact normalized SQL leak (completely different question, same SQL w/ comments & spacing)
            {
                "id": "tr_exact_sql",
                "question": "Summarize storage rooms with thermal sensor spikes over limit",
                "gold_sql": "  /* alert query */ select gallery_id, count(*) as alerts\nfrom env_readings\nwhere temp_c > 24.0 group by gallery_id; ",
            },
            # 3. 8-gram overlap ONLY (exactly 9 shared consecutive words, < 13 words, low overall cosine)
            {
                "id": "tr_ng8_only",
                "question": (
                    "For annual maintenance audits inspect coastal solar microgrids during winter storm peak hours "
                    "and schedule transformer oil sampling across northern substations"
                ),
                "gold_sql": "SELECT substation_id FROM maintenance_audits",
            },
            # 4. 13-gram overlap (hits both 8-gram and 13-gram)
            {
                "id": "tr_ng13",
                "question": (
                    "Audit report: where median patient adherence exceeded ninety five percent across all three follow up visits "
                    "according to regional hospital review boards"
                ),
                "gold_sql": "SELECT board_id FROM review_boards",
            },
            # 5. Semantic near-paraphrase with ZERO 8-gram overlap (clauses reordered <= 5 words each) -> caught ONLY by cosine >= 0.85!
            {
                "id": "tr_paraphrase_cos",
                "question": (
                    "During fiscal 2025 excluding cancelled accounts for active subscriptions "
                    "per enterprise customer segment calculate quarterly total net revenue"
                ),
                "gold_sql": "SELECT seg_id, SUM(amount) FROM active_billing GROUP BY seg_id",
            },
            # 6. Clean disjoint SQL row #1
            {
                "id": "tr_clean_1",
                "question": "Find the top five airline routes with highest baggage mishandling rate per thousand passengers",
                "gold_sql": "SELECT route_code, SUM(mishandled) * 1000.0 / SUM(pax) FROM route_stats GROUP BY route_code LIMIT 5",
            },
            # 7. Clean disjoint row #2 with non-SQL single-letter answer (must NOT collide with MMLU answer "B")
            {
                "id": "tr_clean_2",
                "question": "Which warehouse picking zone recorded the fewest pallet damage incidents last autumn?",
                "answer": "B",
            },
            # 8. Clean disjoint chat-messages-only row #3
            {
                "id": "tr_clean_3",
                "messages": [
                    {"role": "system", "content": "You are a SQL assistant."},
                    {
                        "role": "user",
                        "content": (
                            "Schema:\n```sql\nCREATE TABLE invoices (id INT, fee REAL);\n```\n\n"
                            "Task:\nList monthly late fee totals for commercial property leases overdue by sixty days."
                        ),
                    },
                    {"role": "assistant", "content": "<final_sql>SELECT id, fee FROM invoices</final_sql>"},
                ],
            },
        ]

        # Sanity check: verify tr_paraphrase_cos really has ZERO 8-gram overlap with eval_paraphrase!
        p_ng8 = embedding_decontam.word_ngrams(train_rows[4]["question"], 8)
        e_ng8 = embedding_decontam.word_ngrams(eval_sql_bench[4]["question"], 8)
        self.assertEqual(p_ng8 & e_ng8, set(), "Paraphrase test fixture must have 0 8-gram overlap")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            eval_sql_path = tmp_dir / "dualdb_eval.jsonl"
            eval_mmlu_path = tmp_dir / "mmlu_pro.jsonl"
            clean_path = tmp_dir / "train_clean.jsonl"
            json_report_path = tmp_dir / "decontam_report.json"
            md_report_path = tmp_dir / "decontam_report.md"

            _write_jsonl(train_path, train_rows)
            _write_jsonl(eval_sql_path, eval_sql_bench)
            _write_jsonl(eval_mmlu_path, eval_mmlu_bench)

            # A) Audit-only mode with --fail-on-leak MUST return non-zero (1) when leaks exist.
            rc_fail = embedding_decontam.main(
                [
                    "--train",
                    str(train_path),
                    "--eval",
                    f"dualdb={eval_sql_path}",
                    f"mmlu_pro={eval_mmlu_path}",
                    "--backend",
                    "tfidf",
                    "--cosine-threshold",
                    "0.85",
                    "--fail-on-leak",
                ]
            )
            self.assertEqual(rc_fail, 1)

            # B) Filtering mode writes clean JSONL + JSON + MD reports and returns 0.
            rc_filter = embedding_decontam.main(
                [
                    "--train",
                    str(train_path),
                    "--eval",
                    f"dualdb={eval_sql_path}",
                    f"mmlu_pro={eval_mmlu_path}",
                    "--backend",
                    "tfidf",
                    "--cosine-threshold",
                    "0.85",
                    "--out-clean",
                    str(clean_path),
                    "--json-out",
                    str(json_report_path),
                    "--md-out",
                    str(md_report_path),
                ]
            )
            self.assertEqual(rc_filter, 0)
            self.assertTrue(clean_path.exists())
            self.assertTrue(json_report_path.exists())
            self.assertTrue(md_report_path.exists())

            report = json.loads(json_report_path.read_text(encoding="utf-8"))
            md_text = md_report_path.read_text(encoding="utf-8")
            self.assertIn("dualdb", md_text)
            self.assertIn("mmlu_pro", md_text)

            # Check required per-benchmark keys and counts.
            required_keys = {
                "exact_q",
                "exact_sql",
                "ngram_8_hits",
                "ngram_13_hits",
                "cosine_hits",
                "max_cosine_before",
                "max_cosine_after",
                "total_dropped",
                "total_kept",
            }
            dual = report["per_benchmark"]["dualdb"]
            mmlu = report["per_benchmark"]["mmlu_pro"]
            self.assertTrue(required_keys.issubset(dual.keys()))
            self.assertTrue(required_keys.issubset(mmlu.keys()))
            self.assertTrue(required_keys.issubset(report["summary"].keys()))

            self.assertEqual(dual["exact_q"], 1)
            self.assertEqual(dual["exact_sql"], 1)
            self.assertGreaterEqual(dual["ngram_8_hits"], 3)  # exact_q + ng8_only + ng13
            self.assertGreaterEqual(dual["ngram_13_hits"], 1)  # ng13 (exact_q has 12 words)
            self.assertGreater(dual["ngram_8_hits"], dual["ngram_13_hits"])
            self.assertGreaterEqual(dual["cosine_hits"], 2)  # exact_q + tr_paraphrase_cos
            self.assertEqual(dual["total_dropped"], 5)
            self.assertEqual(dual["total_kept"], 3)
            self.assertGreaterEqual(dual["max_cosine_before"], 0.99)
            self.assertLess(dual["max_cosine_after"], 0.85)

            # MMLU-Pro must have ZERO false hits (including zero false exact_sql on "B").
            self.assertEqual(mmlu["exact_q"], 0)
            self.assertEqual(mmlu["exact_sql"], 0)
            self.assertEqual(mmlu["total_dropped"], 0)
            self.assertEqual(mmlu["total_kept"], 8)

            # Clean output has exactly the 3 clean rows.
            clean_rows = [
                json.loads(ln) for ln in clean_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            self.assertEqual([r["id"] for r in clean_rows], ["tr_clean_1", "tr_clean_2", "tr_clean_3"])

            # C) Re-auditing the cleaned JSONL with --fail-on-leak MUST pass with exit code 0 and 0 leaks.
            recheck_json = tmp_dir / "recheck.json"
            rc_clean = embedding_decontam.main(
                [
                    "--train",
                    str(clean_path),
                    "--eval",
                    f"dualdb={eval_sql_path}",
                    f"mmlu_pro={eval_mmlu_path}",
                    "--backend",
                    "tfidf",
                    "--cosine-threshold",
                    "0.85",
                    "--json-out",
                    str(recheck_json),
                    "--fail-on-leak",
                ]
            )
            self.assertEqual(rc_clean, 0)
            recheck = json.loads(recheck_json.read_text(encoding="utf-8"))
            self.assertTrue(recheck["passed"])
            self.assertEqual(recheck["summary"]["total_dropped"], 0)
            self.assertEqual(recheck["summary"]["total_kept"], 3)
            self.assertLess(recheck["summary"]["max_cosine_before"], 0.85)

    def test_multi_train_and_eval_directory_expansion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            t1 = tmp_dir / "train_a.jsonl"
            t2 = tmp_dir / "train_b.jsonl"
            eval_dir = tmp_dir / "evals"
            eval_dir.mkdir()

            _write_jsonl(t1, [{"id": "a1", "question": "List active vessel berths in Rotterdam"}])
            _write_jsonl(t2, [{"id": "b1", "question": "List active vessel berths in Hamburg"}])
            _write_jsonl(eval_dir / "ifbench.jsonl", [{"id": "if1", "prompt": "Write a poem in haiku format."}])
            # Metadata files inside eval_dir must be ignored automatically.
            (eval_dir / "manifest.json").write_text(json.dumps({"benchmarks": {}}), encoding="utf-8")
            (eval_dir / "ifbench.summary.json").write_text(json.dumps({"count": 1}), encoding="utf-8")

            clean_rows, report = embedding_decontam.audit_and_filter_files(
                [t1, t2],
                [str(eval_dir)],
                backend="tfidf",
                cosine_threshold=0.85,
            )
            self.assertEqual(report["train_count"], 2)
            self.assertEqual(len(clean_rows), 2)
            self.assertEqual(list(report["per_benchmark"].keys()), ["ifbench"])
            self.assertTrue(report["passed"])

    def test_no_markdown_or_jsonl_files_under_competition_ft(self) -> None:
        comp_dir = Path(__file__).resolve().parent.parent
        md_files = list(comp_dir.rglob("*.md"))
        jsonl_files = list(comp_dir.rglob("*.jsonl"))
        self.assertEqual(md_files, [], f"Found forbidden .md files under competition_ft: {md_files}")
        self.assertEqual(jsonl_files, [], f"Found forbidden .jsonl files under competition_ft: {jsonl_files}")


if __name__ == "__main__":
    unittest.main()
