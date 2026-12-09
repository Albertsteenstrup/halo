"""CPU-only tests for mixing general text-to-SQL rows into the Diag-OPSD file."""

from __future__ import annotations

import unittest

from competition_ft import build_diag_opsd_data as b


def _general(i: int, ddl: str = "CREATE TABLE t (id INTEGER);") -> dict:
    sql = f"SELECT id FROM t WHERE id > {i};"
    return {
        "id": f"g{i}",
        "difficulty": "hard",
        "gold_sql": sql,
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"Schema:\n```sql\n{ddl}\n```\n\nTask:\nIds above {i}."},
        ],
    }


class GeneralMixTest(unittest.TestCase):
    def test_fraction_format_and_seed(self) -> None:
        pool = [_general(i) for i in range(50)]
        rows = b.build_general_sql_rows(pool, n_dualdb=20, general_frac=1 / 3, seed=42)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows, b.build_general_sql_rows(pool, n_dualdb=20, general_frac=1 / 3, seed=42))
        r = rows[0]
        gold = r["answer"]
        self.assertEqual(r["privileged_solution"], f"Verified gold SQL:\n{gold}")
        self.assertEqual(r["confidence"], 1.0)
        self.assertEqual([m["role"] for m in r["messages"]], ["system", "user", "assistant"])
        self.assertEqual(r["messages"][0]["content"], b.SYSTEM_PROMPT_SINGLE)
        self.assertEqual(r["messages"][2]["content"], f"<final_sql>\n{gold}\n</final_sql>")
        self.assertNotIn(gold, r["messages"][1]["content"])

    def test_long_rows_dropped_and_shortage_raises(self) -> None:
        pool = [_general(0, ddl="x" * 20000), _general(1)]
        rows = b.build_general_sql_rows(pool, n_dualdb=1, general_frac=0.5, seed=0)
        self.assertEqual([r["id"] for r in rows], ["g1"])
        with self.assertRaises(ValueError):
            b.build_general_sql_rows(pool, n_dualdb=2, general_frac=0.5, seed=0)


if __name__ == "__main__":
    unittest.main()
