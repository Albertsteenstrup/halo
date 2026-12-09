"""CPU-only tests for the stdlib decontamination auditor."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from competition_ft.build_diag_opsd_data import build_user_prompt_from_fields
from competition_ft.decontamination import (
    _get_question,
    _looks_like_sql,
    _sql_from_messages,
    audit_datasets,
    audit_pair,
    extract_ddl_tables,
    extract_sql_tables,
    load_records,
    main,
)

GOLD_SQL = (
    "SELECT b.terminal_zone, COUNT(pc.call_id) AS call_count FROM berths b JOIN port_calls pc "
    "ON pc.berth_id = b.berth_id WHERE pc.call_status != 'aborted' GROUP BY b.terminal_zone"
)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _chat_row(row_id: str, question: str, sql: str) -> Dict[str, Any]:
    return {
        "id": row_id,
        "messages": [
            {"role": "system", "content": "You are a SQL assistant."},
            {
                "role": "user",
                "content": (
                    "Schema:\n```sql\nCREATE TABLE orders (id INT, region TEXT, amount REAL);\n```"
                    f"\n\nTask:\n{question}"
                ),
            },
            {"role": "assistant", "content": f"<final_sql>\n{sql}\n</final_sql>"},
        ],
    }


class TestRecordExtraction(unittest.TestCase):
    def test_chat_messages_supply_question_and_gold_sql(self) -> None:
        train = [
            _chat_row(
                "tr_chat",
                "Show the total order amounts grouped by every sales region for completed orders.",
                "SELECT region, SUM(amount) FROM orders GROUP BY region",
            )
        ]
        eval_rows = [
            _chat_row(
                "ev_chat",
                "show the total order amounts grouped by every sales region for completed orders!",
                "select region, sum(amount) from orders group by region;",
            )
        ]

        result = audit_pair(train, eval_rows)

        self.assertEqual(result["exact_question_overlap_count"], 1)
        self.assertEqual(result["exact_sql_overlap_count"], 1)
        self.assertEqual(result["sql_table_overlap_count"], 1)
        self.assertGreater(result["ngram_8"]["unique_colliding_ngrams"], 0)
        self.assertFalse(result["passed"])

    def test_prompt_list_task_marker_is_extracted(self) -> None:
        train = [
            {
                "id": "tr_prompt",
                "prompt": [
                    {"role": "system", "content": "You are a SQL assistant."},
                    {
                        "role": "user",
                        "content": (
                            "Schema:\n```sql\nCREATE TABLE inventory (sku TEXT, qty INT);\n```"
                            "\n\nTask:\nWhich SKU has the highest quantity in stock?"
                        ),
                    },
                ],
            }
        ]
        eval_rows = [{"id": "ev_prompt", "question": "which sku has the highest quantity in stock"}]

        result = audit_pair(train, eval_rows)

        self.assertEqual(result["exact_question_overlap_count"], 1)
        self.assertFalse(result["passed"])

    def test_scalar_prompt_extracts_task_up_to_first_blank_line(self) -> None:
        prompt = build_user_prompt_from_fields(
            "CREATE TABLE orders (id INTEGER, region TEXT, amount REAL);",
            "Show total order amounts by region.",
        )

        self.assertEqual(
            _get_question({"id": "tr", "prompt": prompt}),
            "Show total order amounts by region.",
        )

    def test_scalar_prompt_with_buggy_sql_excludes_trailing_boilerplate(self) -> None:
        prompt = build_user_prompt_from_fields(
            "CREATE TABLE orders (id INTEGER, region TEXT, amount REAL);",
            "Show total order amounts by region.",
            buggy_sql="SELECT region FROM orders",
        )

        question = _get_question({"id": "tr", "prompt": prompt})

        self.assertEqual(question, "Show total order amounts by region.")
        self.assertNotIn("Faulty SQL to fix", question)
        self.assertNotIn("Write a single read-only", question)

    def test_scalar_prompt_and_question_list_share_the_same_hash(self) -> None:
        prompt = build_user_prompt_from_fields(
            "CREATE TABLE orders (id INTEGER, region TEXT, amount REAL);",
            "Show total order amounts by region.",
            buggy_sql="SELECT region FROM orders",
        )
        scalar_train = [{"id": "tr_scalar", "prompt": prompt}]
        message_train = [{"id": "tr_messages", "messages": [{"role": "user", "content": prompt}]}]
        eval_rows = [{"id": "ev_prompt", "question": "show total order amounts by region"}]

        scalar_result = audit_pair(scalar_train, eval_rows)
        message_result = audit_pair(message_train, eval_rows)

        self.assertEqual(scalar_result["exact_question_overlap_count"], 1)
        self.assertEqual(message_result["exact_question_overlap_count"], 1)

    def test_non_sql_answer_is_not_hashed_as_sql(self) -> None:
        train = [
            {
                "id": "tr_mcq",
                "question": "Which city is the capital of Norway?",
                "answer": "B",
            }
        ]
        external = [
            {
                "id": "mmlu_1",
                "question": "Which city is the capital of Denmark?",
                "answer": "B",
            }
        ]

        result = audit_pair(train, external)

        self.assertEqual(result["exact_sql_overlap_count"], 0)
        self.assertTrue(result["passed"])

    def test_sql_like_answer_is_still_hashed_as_sql(self) -> None:
        train = [
            {
                "id": "tr_sql_answer",
                "question": "List widgets with a positive identifier.",
                "answer": "SELECT id FROM widgets WHERE id > 0",
            }
        ]
        external = [
            {
                "id": "ext_sql_answer",
                "question": "Which widgets have identifiers above zero?",
                "answer": "select id from widgets where id > 0;",
            }
        ]

        result = audit_pair(train, external)

        self.assertEqual(result["exact_sql_overlap_count"], 1)
        self.assertFalse(result["passed"])

    def test_jsonl_non_object_lines_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            path.write_text('{"id": "a"}\n123\n"text"\n[1, 2]\n', encoding="utf-8")

            records = load_records(path)

        self.assertEqual(records, [{"id": "a"}])


class TestSqlAndSchemaExtraction(unittest.TestCase):
    def test_schema_qualified_and_comma_separated_tables(self) -> None:
        sql = (
            "WITH recent AS (SELECT * FROM main.orders) "
            "SELECT * FROM main.orders o, customers c JOIN recent r ON 1=1 "
            "WHERE o.id IN (SELECT order_id FROM shipments)"
        )

        self.assertEqual(extract_sql_tables(sql), {"orders", "customers", "shipments"})

    def test_comma_list_inside_parenthesized_subquery(self) -> None:
        sql = "SELECT * FROM (SELECT * FROM a, b) s"

        self.assertEqual(extract_sql_tables(sql), {"a", "b"})

    def test_cte_comma_list_excludes_cte_alias(self) -> None:
        sql = "WITH combined AS (SELECT * FROM a, b) SELECT * FROM combined"

        self.assertEqual(extract_sql_tables(sql), {"a", "b"})

    def test_comma_list_after_join(self) -> None:
        sql = "SELECT * FROM t1 JOIN t2 ON t1.id = t2.id, b"

        self.assertEqual(extract_sql_tables(sql), {"t1", "t2", "b"})

    def test_ddl_extraction_handles_schema_temp_and_quoted_names(self) -> None:
        ddl = (
            'CREATE TABLE main.users (id INTEGER PRIMARY KEY);'
            'CREATE TEMP TABLE "session_logs" (id INTEGER);'
            'CREATE TABLE IF NOT EXISTS "audit_events" (id INTEGER);'
        )

        self.assertEqual(extract_ddl_tables(ddl), {"users", "session_logs", "audit_events"})

    def test_domain_names_are_trimmed_and_lowercased(self) -> None:
        train = [{"id": "tr", "domain": " Billing ", "question": "List unpaid invoices."}]
        eval_rows = [{"id": "ev", "domain": "billing", "question": "Report warehouse stock."}]

        result = audit_pair(train, eval_rows)

        self.assertEqual(result["domain_overlap_count"], 1)
        self.assertEqual(result["domain_overlap"], ["billing"])
        self.assertFalse(result["passed"])


class TestSqlCandidateExtraction(unittest.TestCase):
    def test_looks_like_sql_accepts_leading_parenthesis(self) -> None:
        self.assertTrue(_looks_like_sql("(SELECT id FROM widgets)"))
        self.assertFalse(_looks_like_sql("(B)"))

    def test_sql_from_messages_uses_last_final_sql_block(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": (
                    "<final_sql>\nSELECT 1 AS first_block\n</final_sql>\n"
                    "<final_sql>\nSELECT id FROM widgets\n</final_sql>"
                ),
            }
        ]

        self.assertEqual(_sql_from_messages(messages), "SELECT id FROM widgets")

    def test_sql_from_messages_falls_back_to_fenced_sql_block(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "Here is the query:\n```sql\nSELECT id FROM widgets\n```",
            }
        ]

        self.assertEqual(_sql_from_messages(messages), "SELECT id FROM widgets")

    def test_fenced_sql_assistant_message_is_hashed_as_sql(self) -> None:
        train = [
            {
                "id": "tr_fence",
                "question": "List widgets with a positive identifier.",
                "messages": [
                    {
                        "role": "assistant",
                        "content": "```sql\nSELECT id FROM widgets WHERE id > 0\n```",
                    }
                ],
            }
        ]
        external = [
            {
                "id": "ext_fence",
                "question": "Which widgets have identifiers above zero?",
                "answer": "SELECT id FROM widgets WHERE id > 0",
            }
        ]

        result = audit_pair(train, external)

        self.assertEqual(result["exact_sql_overlap_count"], 1)
        self.assertFalse(result["passed"])


class TestExternalBenchmarkChecks(unittest.TestCase):
    def test_external_prompt_ngram_triggers_fail_on_8gram(self) -> None:
        train = [
            {
                "id": "tr_ngram",
                "question": (
                    "Please write a detailed summary of the quarterly budget review meeting "
                    "for the finance committee today"
                ),
            }
        ]
        eval_rows = [{"id": "ev_clean", "question": "Report harbor container counts per terminal."}]
        external = [
            {
                "id": "ifbench_1",
                "prompt": (
                    "Please write a detailed summary of the quarterly budget review meeting "
                    "for the finance committee yesterday"
                ),
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            eval_path = tmp_dir / "eval.jsonl"
            ext_path = tmp_dir / "ifbench.jsonl"
            _write_jsonl(train_path, train)
            _write_jsonl(eval_path, eval_rows)
            _write_jsonl(ext_path, external)

            report = audit_datasets(train_path, eval_path, external_paths=[ext_path])
            ext_audits = {a["pair"]: a for a in report["external_audits"]}
            train_vs_ext = ext_audits["train_vs_ifbench.jsonl"]
            rc = main(
                [
                    "--train",
                    str(train_path),
                    "--eval",
                    str(eval_path),
                    "--external",
                    str(ext_path),
                    "--fail-on-8gram",
                ]
            )

        self.assertTrue(report["passed"])
        self.assertEqual(train_vs_ext["exact_question_overlap_count"], 0)
        self.assertGreater(train_vs_ext["ngram_8"]["unique_colliding_ngrams"], 0)
        self.assertEqual(rc, 2)

    def test_external_problem_field_exact_question_fails_report(self) -> None:
        train = [
            {
                "id": "tr_problem",
                "question": "Which gas law relates pressure and volume at constant temperature?",
            }
        ]
        eval_rows = [{"id": "ev_clean", "question": "Report harbor container counts per terminal."}]
        external = [
            {
                "id": "ext_problem",
                "problem": "which gas law relates pressure and volume at constant temperature",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            eval_path = tmp_dir / "eval.jsonl"
            ext_path = tmp_dir / "benchmark.json"
            _write_jsonl(train_path, train)
            _write_jsonl(eval_path, eval_rows)
            _write_json(ext_path, external)

            report = audit_datasets(train_path, eval_path, external_paths=[ext_path])

        ext_audits = {a["pair"]: a for a in report["external_audits"]}
        self.assertEqual(ext_audits["train_vs_benchmark.json"]["exact_question_overlap_count"], 1)
        self.assertFalse(report["passed"])


class TestFinalFileChecks(unittest.TestCase):
    def test_schema_block_of_chat_row_supplies_ddl_tables(self) -> None:
        train = [_chat_row("tr", "Count berths per zone.", "SELECT 1")]
        train[0]["messages"][1]["content"] = (
            "Schema:\n```sql\nCREATE TABLE berths (berth_id INT);\n```\n\nTask:\nCount berths per zone."
        )
        eval_rows = [{"id": "ev", "question": "Report port fees.", "ddl": "CREATE TABLE berths (berth_id INT);"}]

        result = audit_pair(train, eval_rows)

        self.assertEqual(result["ddl_table_overlap"], ["berths"])
        self.assertFalse(result["passed"])

    def test_id_overlap_fails_pair(self) -> None:
        result = audit_pair(
            [{"id": "same", "question": "List unpaid invoices."}], [{"id": "same", "question": "Report stock."}]
        )

        self.assertEqual(result["id_overlap"], ["same"])
        self.assertFalse(result["passed"])

    def test_eval_gold_sql_inside_assistant_turn_is_an_answer_hit(self) -> None:
        train = [_chat_row("tr", "Show the monthly revenue of each region last year.", GOLD_SQL + " HAVING 1 = 1")]
        eval_rows = [{"id": "ev", "question": "Report each terminal zone with its calls.", "gold_sql": GOLD_SQL}]

        result = audit_pair(train, eval_rows)

        self.assertEqual(result["exact_sql_overlap_count"], 0)
        self.assertEqual(result["ngram_13"]["train_items_with_collision"], 0)
        self.assertEqual(result["answer_ngram_13"]["train_hits"][0]["train_id"], "tr")
        self.assertEqual(result["answer_ngram_13"]["train_hits"][0]["eval_id"], "ev")

    def test_schema_match_uses_table_set_jaccard(self) -> None:
        train = [
            {"id": "near", "ddl": "CREATE TABLE a (x INT); CREATE TABLE b (x INT); CREATE TABLE c (x INT);"},
            {"id": "far", "ddl": "CREATE TABLE a (x INT); CREATE TABLE p (x INT); CREATE TABLE q (x INT);"},
        ]
        eval_ddl = "CREATE TABLE a (x INT); CREATE TABLE b (x INT); CREATE TABLE c (x INT); CREATE TABLE d (x INT);"
        eval_rows = [{"id": "db", "ddl": eval_ddl}]

        match = audit_pair(train, eval_rows)["schema_match"]

        self.assertEqual([h["train_id"] for h in match["hits"]], ["near"])
        self.assertEqual(match["hits"][0]["jaccard"], 0.75)

    def test_matrix_mode_exit_code_and_report_name_the_hit(self) -> None:
        question = "Report each terminal zone with at least two non-aborted calls and the total berth fees"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clean, leak, eval_path, md = (tmp_dir / n for n in ("clean.jsonl", "leak.jsonl", "eval.jsonl", "r.md"))
            _write_jsonl(clean, [_chat_row("tr_clean", "Count the open invoices of each customer.", "SELECT 1")])
            _write_jsonl(leak, [_chat_row("tr_leak", question + " please.", "SELECT 2 FROM berths")])
            _write_jsonl(eval_path, [{"id": "ev_1", "domain": "port", "question": question, "gold_sql": GOLD_SQL}])

            rc_clean = main(["--train", str(clean), "--eval-set", f"heldout={eval_path}"])
            rc_leak = main(
                ["--train", str(clean), str(leak), "--eval-set", f"heldout={eval_path}", "--md-out", str(md)]
            )
            report = md.read_text(encoding="utf-8")

        self.assertEqual(rc_clean, 0)
        self.assertEqual(rc_leak, 1)
        self.assertIn("leak.jsonl x heldout, prompt 13-gram (1): `tr_leak` ~ `ev_1`", report)

    def test_jsonl_line_separator_inside_string_stays_one_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "refs.jsonl"
            path.write_text(json.dumps({"id": "r", "text": "a\u2028b"}, ensure_ascii=False) + "\n", encoding="utf-8")

            self.assertEqual(load_records(path), [{"id": "r", "text": "a\u2028b"}])


if __name__ == "__main__":
    unittest.main()
