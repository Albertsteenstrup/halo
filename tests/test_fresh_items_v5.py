"""The fifth fresh DualDB-SQL set rebuilds to its pinned sha256, every item verifies on both databases, and its domains
share no name, table, question text or 8-word question shingle with the training, held-out, first, second, third or
fourth fresh items. CPU only, no model. Runs under unittest and under pytest."""

import dataclasses
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from competition_ft._domain_utils import extract_ddl_tables
from competition_ft._fresh_domains import FRESH_DOMAINS
from competition_ft._fresh_domains_v2 import FRESH_DOMAINS_V2
from competition_ft._fresh_domains_v3 import FRESH_DOMAINS_V3
from competition_ft._fresh_domains_v4 import FRESH_DOMAINS_V4
from competition_ft._fresh_domains_v5 import FRESH_DOMAINS_V5
from competition_ft.data_gen import build_fresh_items as bfi
from competition_ft.data_gen import build_fresh_items_v2 as bfi2
from competition_ft.data_gen import build_fresh_items_v3 as bfi3
from competition_ft.data_gen import build_fresh_items_v4 as bfi4
from competition_ft.data_gen import build_fresh_items_v5 as bfi5
from competition_ft.data_gen import build_sql_data as bsd
from competition_ft.decontamination import word_ngrams
from competition_ft.generate_dataset import generate_item
from competition_ft.schema_bank import ALL_DOMAINS
from competition_ft.sql_verifier import compare_results, execute_readonly_sql, verify_dual_db

CATEGORIES = {
    "join_having",
    "date_arithmetic",
    "filter_agg",
    "left_join_coalesce",
    "left_join_antijoin",
    "conditional_agg",
    "preagg_fanout",
    "window_cte",
    "window_lag_running",
    "share_of_total",
    "bug_left_join_where",
    "bug_fanout",
    "bug_null_count",
}
DIFFICULTIES = {"hard": 4, "moderate": 3, "extra_hard": 3, "bug_repair": 3}
EARLIER_DOMAINS = ALL_DOMAINS + FRESH_DOMAINS + FRESH_DOMAINS_V2 + FRESH_DOMAINS_V3 + FRESH_DOMAINS_V4


def _shingles(rows):
    return set().union(*(word_ngrams(row["question"], 8) for row in rows))


def _normalized(text):
    return " ".join(text.lower().split())


class FreshV5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh_v5 = bfi5.build_fresh_items_v5()
        items = bsd.build_items()
        cls.earlier_items = (
            items["train.jsonl"]
            + items["eval.jsonl"]
            + bfi.build_fresh_items()
            + bfi2.build_fresh_items_v2()
            + bfi3.build_fresh_items_v3()
            + bfi4.build_fresh_items_v4()
        )

    def test_items_rebuild_to_the_pinned_sha256(self):
        self.assertEqual(bsd.sha256_hex(bsd.jsonl_bytes(self.fresh_v5)), bfi5.EXPECTED_SHA256)

    def test_each_domain_has_the_13_task_mix(self):
        for domain in FRESH_DOMAINS_V5:
            self.assertEqual({t.category for t in domain.tasks}, CATEGORIES, domain.domain)
            self.assertEqual(Counter(t.difficulty for t in domain.tasks), DIFFICULTIES, domain.domain)

    def test_208_items_and_each_verifies_on_primary_and_shadow(self):
        self.assertEqual(len(self.fresh_v5), 208)
        self.assertEqual(
            Counter(r["domain"] for r in self.fresh_v5),
            {"textile_mill": 52, "quarry_operations": 52, "fire_rescue": 52, "contact_center": 52},
        )
        for row in self.fresh_v5:
            args = (row["ddl"], row["primary_inserts"], row["shadow_inserts"], row["gold_sql"])
            order = row["order_sensitive"]
            self.assertTrue(
                verify_dual_db(row["gold_sql"], *args, order_sensitive=order, raw_sql=True).dual_exact, row["id"]
            )
            primary = execute_readonly_sql(row["ddl"], row["primary_inserts"], row["gold_sql"])
            shadow = execute_readonly_sql(row["ddl"], row["shadow_inserts"], row["gold_sql"])
            self.assertTrue(primary.rows and shadow.rows, row["id"])
            self.assertFalse(compare_results(primary, shadow, order_sensitive=order), row["id"])
            if row["difficulty"] == "bug_repair":
                grade = verify_dual_db(row["buggy_sql"], *args, order_sensitive=order, raw_sql=True)
                self.assertFalse(grade.dual_exact, row["id"])

    def test_domain_and_table_names_are_new(self):
        seen_domains = {d.domain for d in EARLIER_DOMAINS}
        seen_tables = {t for d in EARLIER_DOMAINS for t in extract_ddl_tables(d.ddl)}
        v5_tables = []
        for domain in FRESH_DOMAINS_V5:
            tables = extract_ddl_tables(domain.ddl)
            self.assertEqual(set(tables), set(domain.tables), domain.domain)
            self.assertNotIn(domain.domain, seen_domains)
            v5_tables.extend(tables)
        self.assertEqual(len(v5_tables), len(set(v5_tables)))
        self.assertFalse(set(v5_tables) & seen_tables)

    def test_no_name_table_set_or_question_occurs_in_another_domain_or_set(self):
        earlier_names = {d.domain for d in EARLIER_DOMAINS}
        earlier_table_sets = {frozenset(extract_ddl_tables(d.ddl)) for d in EARLIER_DOMAINS}
        for domain in FRESH_DOMAINS_V5:
            self.assertNotIn(domain.domain, earlier_names)
            self.assertNotIn(frozenset(extract_ddl_tables(domain.ddl)), earlier_table_sets)
        earlier_questions = {_normalized(row["question"]) for row in self.earlier_items}
        self.assertGreater(len(earlier_questions), 1000)
        repeated = [row["id"] for row in self.fresh_v5 if _normalized(row["question"]) in earlier_questions]
        self.assertEqual(repeated, [])

    def test_no_question_shares_an_8_word_shingle_with_train_eval_or_fresh_v1_to_v4(self):
        seen = _shingles(self.earlier_items)
        hits = {row["id"]: sorted(word_ngrams(row["question"], 8) & seen)[:3] for row in self.fresh_v5}
        self.assertEqual({rid: grams for rid, grams in hits.items() if grams}, {})

    def test_main_writes_the_pinned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fresh_v5.jsonl"
            self.assertEqual(bfi5.main(["--out", str(out)]), 0)
            self.assertEqual(bsd.sha256_hex(out.read_bytes()), bfi5.EXPECTED_SHA256)

    def test_a_trap_query_that_does_not_run_stops_the_build(self):
        domain = FRESH_DOMAINS_V5[0]
        spec = domain.tasks[0]
        broken = dataclasses.replace(spec.build_fn(0), trap_sqls=("SELECT no_such_column FROM weaving_halls;",))
        with self.assertRaisesRegex(ValueError, r"trap_sqls\[0\].*does not run"):
            generate_item(domain, dataclasses.replace(spec, build_fn=lambda v: broken), 0, 1, base_seed=bfi5.BASE_SEED)

    def test_a_sha256_mismatch_leaves_the_old_file_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fresh_v5.jsonl"
            out.write_bytes(b"old\n")
            with self.assertRaises(SystemExit):
                bfi.write_checked(out, b"not the fresh items\n", check=True, expected=bfi5.EXPECTED_SHA256)
            self.assertEqual(out.read_bytes(), b"old\n")


if __name__ == "__main__":
    unittest.main()
