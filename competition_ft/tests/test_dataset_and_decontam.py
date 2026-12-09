"""Stdlib unittest suite for schema_bank, generate_dataset, and decontamination."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from competition_ft.decontamination import (
    audit_datasets,
    audit_pair,
    extract_sql_tables,
    load_records,
    render_markdown_report,
    write_audit_reports,
)
from competition_ft.generate_dataset import (
    MAX_RESULT_ROWS,
    SYSTEM_PROMPT,
    generate_split,
    write_jsonl,
)
from competition_ft.schema_bank import (
    ALL_DOMAINS,
    EVAL_DOMAINS,
    TRAIN_DOMAINS,
    extract_ddl_tables,
    get_split_tables,
    validate_schema_bank,
)
from competition_ft.sql_verifier import (
    compare_results,
    execute_readonly_sql,
    verify_dual_db,
)


EXPECTED_TRAIN_DOMAINS = {
    "saas_billing",
    "ecommerce_ops",
    "clinical_visits",
    "warehouse_logistics",
    "fintech_ledger",
    "hr_payroll",
    "ci_telemetry",
    "fleet_maintenance",
    "insurance_claims",
    "university_registrar",
    "property_rentals",
    "airline_ops",
}

EXPECTED_EVAL_DOMAINS = {
    "maritime_port",
    "microgrid_energy",
    "clinical_trials",
    "municipal_transit",
    "museum_conservation",
    "brewery_batches",
}

REQUIRED_ROW_KEYS = {
    "id",
    "split",
    "domain",
    "difficulty",
    "category",
    "ddl",
    "primary_inserts",
    "shadow_inserts",
    "question",
    "buggy_sql",
    "gold_sql",
    "order_sensitive",
    "pitfall_hint",
    "prompt",
    "answer",
}


class TestSchemaBank(unittest.TestCase):
    def test_domain_splits_and_disjoint_tables(self) -> None:
        validate_schema_bank()
        self.assertEqual({d.domain for d in TRAIN_DOMAINS}, EXPECTED_TRAIN_DOMAINS)
        self.assertEqual({d.domain for d in EVAL_DOMAINS}, EXPECTED_EVAL_DOMAINS)
        self.assertEqual(len(ALL_DOMAINS), 18)

        train_tables = get_split_tables("train")
        eval_tables = get_split_tables("eval")
        self.assertEqual(len(train_tables), 12 * 7)
        self.assertEqual(len(eval_tables), 6 * 7)
        self.assertEqual(train_tables & eval_tables, set())

    def test_each_domain_templates_and_difficulties(self) -> None:
        required_diffs = {"moderate", "hard", "extra_hard", "bug_repair"}
        for d in ALL_DOMAINS:
            self.assertGreaterEqual(len(d.tasks), 12, f"{d.domain} has too few templates")
            diffs = {t.difficulty for t in d.tasks}
            self.assertEqual(diffs, required_diffs, f"{d.domain} missing difficulty tiers")
            self.assertEqual(set(extract_ddl_tables(d.ddl)), set(d.tables))

    def test_inserts_deterministic_distinct_and_fk_valid(self) -> None:
        for d in ALL_DOMAINS:
            ins_a1 = d.generate_inserts(101)
            ins_a2 = d.generate_inserts(101)
            ins_b = d.generate_inserts(202)
            self.assertEqual(ins_a1, ins_a2, f"{d.domain} inserts not deterministic")
            self.assertNotEqual(ins_a1, ins_b, f"{d.domain} inserts identical across seeds")

            conn = sqlite3.connect(":memory:")
            try:
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.executescript(d.ddl)
                conn.executescript(ins_a1)
                fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
                self.assertEqual(fk_errors, [], f"{d.domain} foreign key check failed: {fk_errors}")
            finally:
                conn.close()


class TestDatasetGeneration(unittest.TestCase):
    def test_generate_all_templates_verified(self) -> None:
        train_items, train_stats = generate_split(TRAIN_DOMAINS, variants_per_template=1, base_seed=77)
        eval_items, eval_stats = generate_split(EVAL_DOMAINS, variants_per_template=1, base_seed=1077)

        self.assertEqual(train_stats["pass_rate"], 100.0)
        self.assertEqual(eval_stats["pass_rate"], 100.0)
        self.assertEqual(len(train_items), sum(len(d.tasks) for d in TRAIN_DOMAINS))
        self.assertEqual(len(eval_items), sum(len(d.tasks) for d in EVAL_DOMAINS))

        for item in train_items + eval_items:
            self.assertEqual(set(item.keys()), REQUIRED_ROW_KEYS)
            self.assertEqual(item["answer"], item["gold_sql"])
            self.assertEqual(len(item["prompt"]), 2)
            self.assertEqual(item["prompt"][0]["role"], "system")
            self.assertEqual(item["prompt"][0]["content"], SYSTEM_PROMPT)
            self.assertEqual(item["prompt"][1]["role"], "user")
            self.assertIn(item["question"], item["prompt"][1]["content"])

            p_res = execute_readonly_sql(item["ddl"], item["primary_inserts"], item["gold_sql"])
            s_res = execute_readonly_sql(item["ddl"], item["shadow_inserts"], item["gold_sql"])
            self.assertTrue(p_res.ok, f"Primary failed on {item['id']}: {p_res.error_message}")
            self.assertTrue(s_res.ok, f"Shadow failed on {item['id']}: {s_res.error_message}")
            self.assertGreaterEqual(len(p_res.rows), 1, f"Empty primary on {item['id']}")
            self.assertGreaterEqual(len(s_res.rows), 1, f"Empty shadow on {item['id']}")
            self.assertLessEqual(len(p_res.rows), MAX_RESULT_ROWS)
            self.assertLessEqual(len(s_res.rows), MAX_RESULT_ROWS)
            self.assertNotEqual(p_res.rows, s_res.rows, f"Identical primary/shadow on {item['id']}")
            self.assertFalse(
                compare_results(p_res, s_res, order_sensitive=item["order_sensitive"]),
                f"Equivalent primary/shadow on {item['id']}",
            )

            grade = verify_dual_db(
                item["gold_sql"],
                item["ddl"],
                item["primary_inserts"],
                item["shadow_inserts"],
                item["gold_sql"],
                order_sensitive=item["order_sensitive"],
                raw_sql=True,
            )
            self.assertTrue(grade.dual_exact, f"Gold dual_exact False on {item['id']}")

            if item["difficulty"] == "bug_repair":
                self.assertIsNotNone(item["buggy_sql"])
                bug_grade = verify_dual_db(
                    item["buggy_sql"],
                    item["ddl"],
                    item["primary_inserts"],
                    item["shadow_inserts"],
                    item["gold_sql"],
                    order_sensitive=item["order_sensitive"],
                    raw_sql=True,
                )
                self.assertFalse(
                    bug_grade.dual_exact,
                    f"Buggy SQL unexpectedly matched gold on {item['id']}",
                )
            else:
                self.assertIsNone(item["buggy_sql"])

    def test_generated_splits_write_reload_and_verify(self) -> None:
        train_rows, _ = generate_split(TRAIN_DOMAINS, variants_per_template=1, base_seed=77)
        eval_rows, _ = generate_split(EVAL_DOMAINS, variants_per_template=1, base_seed=77)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            eval_path = tmp_dir / "eval.jsonl"
            write_jsonl(train_path, train_rows)
            write_jsonl(eval_path, eval_rows)

            reloaded_train = load_records(train_path)
            reloaded_eval = load_records(eval_path)
            self.assertGreaterEqual(len(reloaded_train), 144)
            self.assertGreaterEqual(len(reloaded_eval), 72)

            for row in reloaded_train[::10] + reloaded_eval[::5]:
                grade = verify_dual_db(
                    f"<final_sql>\n{row['gold_sql']}\n</final_sql>",
                    row["ddl"],
                    row["primary_inserts"],
                    row["shadow_inserts"],
                    row["gold_sql"],
                    order_sensitive=row["order_sensitive"],
                    raw_sql=False,
                )
                self.assertTrue(grade.dual_exact, f"Item {row['id']} failed verify_dual_db")


class TestDecontamination(unittest.TestCase):
    def test_generated_splits_decontamination_zero_overlap(self) -> None:
        train_rows, _ = generate_split(TRAIN_DOMAINS, variants_per_template=1, base_seed=101)
        eval_rows, _ = generate_split(EVAL_DOMAINS, variants_per_template=1, base_seed=101)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            eval_path = tmp_dir / "eval.jsonl"
            write_jsonl(train_path, train_rows)
            write_jsonl(eval_path, eval_rows)
            report = audit_datasets(train_path, eval_path)
        self.assertTrue(report["passed"])
        tv = report["train_vs_eval"]
        self.assertEqual(tv["exact_question_overlap_count"], 0)
        self.assertEqual(tv["exact_sql_overlap_count"], 0)
        self.assertEqual(tv["domain_overlap_count"], 0)
        self.assertEqual(tv["ddl_table_overlap_count"], 0)
        self.assertEqual(tv["sql_table_overlap_count"], 0)
        self.assertEqual(tv["ngram_8"]["unique_colliding_ngrams"], 0)
        self.assertEqual(tv["ngram_6"]["unique_colliding_ngrams"], 0)

    def test_detects_injected_question_sql_table_and_ngram_leakage(self) -> None:
        train_rows = [
            {
                "id": "tr_1",
                "domain": "alpha_dom",
                "ddl": "CREATE TABLE alpha_orders (id INTEGER PRIMARY KEY, amt REAL);",
                "question": "Calculate the monthly revenue totals for every active enterprise subscription account.",
                "gold_sql": "SELECT id, amt FROM alpha_orders ORDER BY id;",
            }
        ]
        # Exact question + SQL + table + domain collision
        eval_dirty = [
            {
                "id": "ev_1",
                "domain": "alpha_dom",
                "ddl": "CREATE TABLE alpha_orders (id INTEGER PRIMARY KEY, amt REAL);",
                "question": "  calculate the monthly revenue totals for every active enterprise subscription account! ",
                "gold_sql": "select id, amt from alpha_orders order by id",
            }
        ]
        dirty_res = audit_pair(train_rows, eval_dirty)
        self.assertFalse(dirty_res["passed"])
        self.assertEqual(dirty_res["exact_question_overlap_count"], 1)
        self.assertEqual(dirty_res["exact_sql_overlap_count"], 1)
        self.assertEqual(dirty_res["domain_overlap_count"], 1)
        self.assertEqual(dirty_res["ddl_table_overlap_count"], 1)
        self.assertEqual(dirty_res["sql_table_overlap_count"], 1)
        self.assertGreater(dirty_res["ngram_6"]["unique_colliding_ngrams"], 0)
        self.assertGreater(dirty_res["ngram_8"]["unique_colliding_ngrams"], 0)
        self.assertEqual(dirty_res["ngram_8"]["max_jaccard"], 1.0)

    def test_extract_sql_tables_excludes_ctes(self) -> None:
        sql = (
            "WITH agg_sub AS (SELECT account_id FROM subscriptions), "
            "agg_inv AS (SELECT invoice_id FROM invoices) "
            "SELECT * FROM agg_sub JOIN agg_inv ON 1=1 JOIN accounts a ON a.account_id = agg_sub.account_id;"
        )
        self.assertEqual(extract_sql_tables(sql), {"subscriptions", "invoices", "accounts"})

    def test_external_json_and_report_writing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            tr_p = tdir / "train.jsonl"
            ev_p = tdir / "eval.jsonl"
            ext_p = tdir / "bird_sample.json"
            json_out = tdir / "audit.json"
            md_out = tdir / "audit.md"

            write_jsonl(
                tr_p,
                [
                    {
                        "id": "tr_1",
                        "domain": "dom_a",
                        "ddl": "CREATE TABLE tbl_a (x INT);",
                        "question": "List alpha metrics across all regional accounts during Q1.",
                        "gold_sql": "SELECT x FROM tbl_a;",
                    }
                ],
            )
            write_jsonl(
                ev_p,
                [
                    {
                        "id": "ev_1",
                        "domain": "dom_b",
                        "ddl": "CREATE TABLE tbl_b (y INT);",
                        "question": "Report harbor container weights per terminal berth for spring.",
                        "gold_sql": "SELECT y FROM tbl_b;",
                    }
                ],
            )
            ext_p.write_text(
                json.dumps(
                    [
                        {
                            "question": "What is the highest scoring school in California?",
                            "SQL": "SELECT school FROM schools ORDER BY score DESC LIMIT 1;",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            report = audit_datasets(tr_p, ev_p, external_paths=[ext_p])
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["external_audits"]), 2)

            write_audit_reports(report, json_out=json_out, md_out=md_out)
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())
            md_text = render_markdown_report(report)
            self.assertIn("Decontamination Audit Report (PASS)", md_text)
            self.assertIn("External Benchmark Audits", md_text)


if __name__ == "__main__":
    unittest.main()
