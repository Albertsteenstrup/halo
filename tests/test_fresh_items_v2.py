"""The second fresh DualDB-SQL set rebuilds to its pinned sha256, every item verifies on both databases, and its domains
share no name, table or 8-word question shingle with the training, held-out or first fresh items. CPU only, no model."""

import dataclasses
from collections import Counter

import pytest

from competition_ft._domain_utils import extract_ddl_tables
from competition_ft._fresh_domains import FRESH_DOMAINS
from competition_ft._fresh_domains_v2 import FRESH_DOMAINS_V2
from competition_ft.data_gen import build_fresh_items as bfi
from competition_ft.data_gen import build_fresh_items_v2 as bfi2
from competition_ft.data_gen import build_sql_data as bsd
from competition_ft.decontamination import word_ngrams
from competition_ft.generate_dataset import generate_item
from competition_ft.schema_bank import ALL_DOMAINS
from competition_ft.sql_verifier import compare_results, execute_readonly_sql, verify_dual_db
from tests.test_fresh_items import CATEGORIES, DIFFICULTIES, _shingles


@pytest.fixture(scope="module")
def fresh_v2():
    return bfi2.build_fresh_items_v2()


def test_fresh_v2_items_rebuild_to_the_pinned_sha256(fresh_v2):
    assert bsd.sha256_hex(bsd.jsonl_bytes(fresh_v2)) == bfi2.EXPECTED_SHA256


def test_each_v2_domain_has_the_13_task_mix():
    for domain in FRESH_DOMAINS_V2:
        assert {t.category for t in domain.tasks} == CATEGORIES, domain.domain
        assert Counter(t.difficulty for t in domain.tasks) == DIFFICULTIES, domain.domain


def test_104_v2_items_and_each_verifies_on_primary_and_shadow(fresh_v2):
    assert len(fresh_v2) == 104
    assert Counter(r["domain"] for r in fresh_v2) == {"blood_service": 52, "apiary_coop": 52}
    for row in fresh_v2:
        args = (row["ddl"], row["primary_inserts"], row["shadow_inserts"], row["gold_sql"])
        assert verify_dual_db(row["gold_sql"], *args, order_sensitive=row["order_sensitive"], raw_sql=True).dual_exact, row["id"]
        primary = execute_readonly_sql(row["ddl"], row["primary_inserts"], row["gold_sql"])
        shadow = execute_readonly_sql(row["ddl"], row["shadow_inserts"], row["gold_sql"])
        assert primary.rows and shadow.rows, row["id"]
        assert not compare_results(primary, shadow, order_sensitive=row["order_sensitive"]), row["id"]
        if row["difficulty"] == "bug_repair":
            grade = verify_dual_db(row["buggy_sql"], *args, order_sensitive=row["order_sensitive"], raw_sql=True)
            assert not grade.dual_exact, row["id"]


def test_v2_domain_and_table_names_are_new():
    earlier = ALL_DOMAINS + FRESH_DOMAINS
    seen_domains = {d.domain for d in earlier}
    seen_tables = {t for d in earlier for t in extract_ddl_tables(d.ddl)}
    v2_tables = []
    for domain in FRESH_DOMAINS_V2:
        tables = extract_ddl_tables(domain.ddl)
        assert set(tables) == set(domain.tables), domain.domain
        assert domain.domain not in seen_domains
        v2_tables.extend(tables)
    assert len(v2_tables) == len(set(v2_tables))
    assert not set(v2_tables) & seen_tables


def test_no_v2_question_shares_an_8_word_shingle_with_train_eval_or_fresh_v1(fresh_v2):
    items = bsd.build_items()
    seen = _shingles(items["train.jsonl"]) | _shingles(items["eval.jsonl"]) | _shingles(bfi.build_fresh_items())
    hits = {row["id"]: sorted(word_ngrams(row["question"], 8) & seen)[:3] for row in fresh_v2}
    assert not {rid: grams for rid, grams in hits.items() if grams}


def test_v2_main_writes_the_pinned_file(tmp_path):
    out = tmp_path / "fresh_v2.jsonl"
    assert bfi2.main(["--out", str(out)]) == 0
    assert bsd.sha256_hex(out.read_bytes()) == bfi2.EXPECTED_SHA256


def test_a_trap_query_that_does_not_run_stops_the_build():
    domain = FRESH_DOMAINS_V2[0]
    spec = domain.tasks[0]
    broken = dataclasses.replace(spec.build_fn(0), trap_sqls=("SELECT no_such_column FROM donations;",))
    with pytest.raises(ValueError, match=r"trap_sqls\[0\].*does not run"):
        generate_item(domain, dataclasses.replace(spec, build_fn=lambda v: broken), 0, 1, base_seed=bfi2.BASE_SEED)


def test_a_v2_sha256_mismatch_leaves_the_old_file_in_place(tmp_path):
    out = tmp_path / "fresh_v2.jsonl"
    out.write_bytes(b"old\n")
    with pytest.raises(SystemExit):
        bfi.write_checked(out, b"not the fresh items\n", check=True, expected=bfi2.EXPECTED_SHA256)
    assert out.read_bytes() == b"old\n"
