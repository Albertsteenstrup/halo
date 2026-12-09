"""The fresh DualDB-SQL items rebuild to their pinned sha256, every item verifies on both databases, and the fresh
domains share no name, table or 8-word question shingle with the training or held-out items. CPU only, no model."""

from collections import Counter

import pytest

from competition_ft._domain_utils import extract_ddl_tables
from competition_ft._fresh_domains import FRESH_DOMAINS
from competition_ft.data_gen import build_fresh_items as bfi
from competition_ft.data_gen import build_sql_data as bsd
from competition_ft.decontamination import word_ngrams
from competition_ft.schema_bank import ALL_DOMAINS
from competition_ft.sql_verifier import compare_results, execute_readonly_sql, verify_dual_db

CATEGORIES = {
    "join_having", "date_arithmetic", "filter_agg", "left_join_coalesce", "left_join_antijoin", "conditional_agg",
    "preagg_fanout", "window_cte", "window_lag_running", "share_of_total", "bug_left_join_where", "bug_fanout",
    "bug_null_count",
}
DIFFICULTIES = {"hard": 4, "moderate": 3, "extra_hard": 3, "bug_repair": 3}


@pytest.fixture(scope="module")
def fresh():
    return bfi.build_fresh_items()


def test_fresh_items_rebuild_to_the_pinned_sha256(fresh):
    assert bsd.sha256_hex(bsd.jsonl_bytes(fresh)) == bfi.EXPECTED_SHA256


def test_each_domain_has_the_13_task_mix():
    for domain in FRESH_DOMAINS:
        assert {t.category for t in domain.tasks} == CATEGORIES, domain.domain
        assert Counter(t.difficulty for t in domain.tasks) == DIFFICULTIES, domain.domain


def test_104_items_and_each_verifies_on_primary_and_shadow(fresh):
    assert len(fresh) == 104
    assert Counter(r["domain"] for r in fresh) == {"public_library": 52, "wildlife_survey": 52}
    for row in fresh:
        args = (row["ddl"], row["primary_inserts"], row["shadow_inserts"], row["gold_sql"])
        assert verify_dual_db(row["gold_sql"], *args, order_sensitive=row["order_sensitive"], raw_sql=True).dual_exact, row["id"]
        primary = execute_readonly_sql(row["ddl"], row["primary_inserts"], row["gold_sql"])
        shadow = execute_readonly_sql(row["ddl"], row["shadow_inserts"], row["gold_sql"])
        assert primary.rows and shadow.rows, row["id"]
        assert not compare_results(primary, shadow, order_sensitive=row["order_sensitive"]), row["id"]
        if row["difficulty"] == "bug_repair":
            grade = verify_dual_db(row["buggy_sql"], *args, order_sensitive=row["order_sensitive"], raw_sql=True)
            assert not grade.dual_exact, row["id"]


def test_fresh_domain_and_table_names_are_new():
    seen_domains = {d.domain for d in ALL_DOMAINS}
    seen_tables = {t for d in ALL_DOMAINS for t in extract_ddl_tables(d.ddl)}
    fresh_tables = []
    for domain in FRESH_DOMAINS:
        tables = extract_ddl_tables(domain.ddl)
        assert set(tables) == set(domain.tables), domain.domain
        assert domain.domain not in seen_domains
        fresh_tables.extend(tables)
    assert len(fresh_tables) == len(set(fresh_tables))
    assert not set(fresh_tables) & seen_tables


def _shingles(rows):
    return set().union(*(word_ngrams(row["question"], 8) for row in rows))


def test_no_fresh_question_shares_an_8_word_shingle_with_train_or_eval(fresh):
    items = bsd.build_items()
    seen = _shingles(items["train.jsonl"]) | _shingles(items["eval.jsonl"])
    hits = {row["id"]: sorted(word_ngrams(row["question"], 8) & seen)[:3] for row in fresh}
    assert not {rid: grams for rid, grams in hits.items() if grams}


def test_main_writes_the_pinned_file(tmp_path):
    out = tmp_path / "fresh.jsonl"
    assert bfi.main(["--out", str(out)]) == 0
    assert bsd.sha256_hex(out.read_bytes()) == bfi.EXPECTED_SHA256


def test_a_sha256_mismatch_leaves_the_old_file_in_place(tmp_path):
    out = tmp_path / "fresh.jsonl"
    out.write_bytes(b"old\n")
    with pytest.raises(SystemExit):
        bfi.write_checked(out, b"not the fresh items\n", check=True)
    assert out.read_bytes() == b"old\n"
