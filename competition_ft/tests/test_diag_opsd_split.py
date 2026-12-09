"""CPU-only tests for the Diag-OPSD domain split in `build_diag_opsd_data`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from competition_ft import build_diag_opsd_data, sql_env

DDL = "CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT);"
GOLD_SQL = "SELECT id, v FROM t ORDER BY id;"


def _row(row_id: str, domain: str) -> dict:
    return {
        "id": row_id,
        "domain": domain,
        "difficulty": "hard",
        "category": "select_all",
        "ddl": DDL,
        "primary_inserts": "INSERT INTO t VALUES (1, 'a');",
        "shadow_inserts": "INSERT INTO t VALUES (2, 'b');",
        "question": "Return every row.",
        "gold_sql": GOLD_SQL,
        "answer": GOLD_SQL,
    }


def _passing_rollout(row_id: str) -> dict:
    return {
        "row_id": row_id,
        "seed": 0,
        "dual_db_exact": True,
        "error_category": "exact_match",
        "messages": [
            {"role": "system", "content": sql_env.SYSTEM_PROMPT_SINGLE},
            {"role": "user", "content": "Return every row."},
            {"role": "assistant", "content": f"<final_sql>\n{GOLD_SQL}\n</final_sql>"},
        ],
    }


def _twelve_domain_rows() -> list[dict]:
    return [_row(f"r{i:02d}", f"d{i:02d}") for i in range(1, 13)]


class TestDiagOpsdDomainSplit(unittest.TestCase):
    def test_named_domains_are_disjoint_between_stage_one_and_stage_two(self) -> None:
        train_rows = _twelve_domain_rows()
        stage_one = [f"d{i:02d}" for i in range(1, 7)]
        stage_two = [f"d{i:02d}" for i in range(7, 13)]

        built = build_diag_opsd_data.build_diag_opsd_datasets(
            train_rows, [], opsd_domains=stage_one
        )

        diag_domains = {row["domain"] for row in built["diag_opsd"]}
        sft_domains = {row["domain"] for row in built["sft_baseline"]}
        grpo_domains = {row["domain"] for row in built["grpo_filtered"]}

        self.assertEqual(diag_domains, set(stage_one))
        self.assertEqual(sft_domains, set(stage_one))
        self.assertEqual(grpo_domains, set(stage_two))
        self.assertFalse(diag_domains & grpo_domains)
        self.assertEqual(diag_domains | grpo_domains, {row["domain"] for row in train_rows})

        self.assertEqual(
            [row["id"] for row in built["diag_opsd"]],
            [row["id"] for row in built["sft_baseline"]],
        )
        for diag_row, sft_row in zip(
            built["diag_opsd"], built["sft_baseline"], strict=True
        ):
            self.assertEqual(diag_row["messages"], sft_row["messages"])
            self.assertNotIn("privileged_solution", sft_row)
            self.assertNotIn("confidence", sft_row)

        split = built["summary"]["domain_split"]
        self.assertEqual(split["opsd_domains"], stage_one)
        self.assertEqual(split["grpo_domains"], stage_two)
        self.assertTrue(split["disjoint"])
        self.assertEqual(set(split["opsd_output_counts"]), set(stage_one))
        self.assertEqual(set(split["grpo_output_counts"]), set(stage_two))
        self.assertEqual(sum(split["opsd_output_counts"].values()), len(stage_one))
        self.assertEqual(sum(split["grpo_output_counts"].values()), len(stage_two))
        self.assertEqual(
            built["summary"]["output_counts"],
            {"diag_opsd": 6, "sft_baseline": 6, "grpo_filtered": 6},
        )

    def test_unknown_domain_fails_loud(self) -> None:
        train_rows = _twelve_domain_rows()
        with self.assertRaisesRegex(ValueError, "unknown domain.*d99"):
            build_diag_opsd_data.build_diag_opsd_datasets(
                train_rows, [], opsd_domains=["d01", "d99"]
            )

    def test_duplicate_and_empty_domain_names_fail_loud(self) -> None:
        train_rows = _twelve_domain_rows()
        with self.assertRaisesRegex(ValueError, "repeats.*d01"):
            build_diag_opsd_data.build_diag_opsd_datasets(
                train_rows, [], opsd_domains=["d01", "d01"]
            )
        with self.assertRaisesRegex(ValueError, "empty domain name"):
            build_diag_opsd_data.build_diag_opsd_datasets(
                train_rows, [], opsd_domains=["d01", " "]
            )
        with self.assertRaisesRegex(ValueError, "at least one domain"):
            build_diag_opsd_data.build_diag_opsd_datasets(train_rows, [], opsd_domains=[])

    def test_empty_resulting_split_fails_loud(self) -> None:
        train_rows = _twelve_domain_rows()
        all_domains = [f"d{i:02d}" for i in range(1, 13)]
        with self.assertRaisesRegex(ValueError, "grpo_filtered"):
            build_diag_opsd_data.build_diag_opsd_datasets(
                train_rows, [], opsd_domains=all_domains
            )

        rows = [_row("r01", "d01"), _row("r02", "d02")]
        with self.assertRaisesRegex(ValueError, "diag_opsd"):
            build_diag_opsd_data.build_diag_opsd_datasets(
                rows,
                [_passing_rollout("r01")],
                opsd_domains=["d01"],
                drop_trivial=True,
            )

    def test_default_without_option_is_unchanged(self) -> None:
        train_rows = _twelve_domain_rows()
        built = build_diag_opsd_data.build_diag_opsd_datasets(train_rows, [])

        expected_ids = [row["id"] for row in train_rows]
        self.assertEqual([row["id"] for row in built["diag_opsd"]], expected_ids)
        self.assertEqual([row["id"] for row in built["sft_baseline"]], expected_ids)
        self.assertEqual([row["id"] for row in built["grpo_filtered"]], expected_ids)
        self.assertEqual(
            built["summary"]["output_counts"],
            {"diag_opsd": 12, "sft_baseline": 12, "grpo_filtered": 12},
        )
        self.assertNotIn("domain_split", built["summary"])

    def test_cli_accepts_comma_separated_domains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            train_path = tmp_dir / "train.jsonl"
            rollouts_path = tmp_dir / "rollouts.jsonl"
            diag_out = tmp_dir / "diag_opsd.jsonl"
            sft_out = tmp_dir / "sft_baseline.jsonl"
            grpo_out = tmp_dir / "grpo_filtered.jsonl"
            summary_out = tmp_dir / "summary.json"

            build_diag_opsd_data.write_jsonl(train_path, _twelve_domain_rows())
            build_diag_opsd_data.write_jsonl(rollouts_path, [])

            rc = build_diag_opsd_data.main(
                [
                    "--train-jsonl",
                    str(train_path),
                    "--rollouts-jsonl",
                    str(rollouts_path),
                    "--diag-opsd-out",
                    str(diag_out),
                    "--sft-baseline-out",
                    str(sft_out),
                    "--grpo-filtered-out",
                    str(grpo_out),
                    "--summary-out",
                    str(summary_out),
                    "--opsd-domains",
                    "d01, d02, d03",
                ]
            )

            self.assertEqual(rc, 0)
            diag_domains = {
                row["domain"] for row in build_diag_opsd_data.load_jsonl(diag_out)
            }
            grpo_domains = {
                row["domain"] for row in build_diag_opsd_data.load_jsonl(grpo_out)
            }
            self.assertEqual(diag_domains, {"d01", "d02", "d03"})
            self.assertEqual(grpo_domains, {f"d{i:02d}" for i in range(4, 13)})
            self.assertFalse(diag_domains & grpo_domains)

            summary = json.loads(summary_out.read_text(encoding="utf-8"))
            self.assertTrue(summary["domain_split"]["disjoint"])
            self.assertEqual(summary["output_counts"]["diag_opsd"], 3)
            self.assertEqual(summary["output_counts"]["grpo_filtered"], 9)


if __name__ == "__main__":
    unittest.main()
