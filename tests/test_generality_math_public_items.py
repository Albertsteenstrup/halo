"""CPU tests for the public math items of experiment 051: parsing of GSM8K and MATH records, the pinned sources, the
hint text, and (when `public_items.py` has built the item files) the real counts and the checker on all of MATH-500."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from competition_ft.generality.math import build_rows, check_math, items, math500, public_items

GSM8K_RECORD = {
    "question": " Tina makes $18.00 an hour. How much does she make in 5 shifts of 10 hours? ",
    "answer": "She works 5*10 = <<5*10=50>>50 hours.\nShe makes 50*18 = $<<50*18=900>>900.\n#### 1,900",
}
MATH_RECORD = {
    "problem": "How many ways can 3 of 5 books be chosen?",
    "level": "Level 2",
    "type": "Counting & Probability",
    "solution": "One book gives $\\boxed{5}$ ways. Three books give $\\binom{5}{3}=\\boxed{\\frac{20}{2}}$ ways.",
}
MATH500_RECORD = {
    "problem": "Find the sum of all integer bases $b>2$.",
    "solution": "The sum is $3+4=\\boxed{7}$.",
    "answer": "7",
    "subject": "Number Theory",
    "level": 4,
    "unique_id": "test/number_theory/1058.json",
}
ITEM_KEYS = ["id", "source", "subject", "level", "problem", "solution", "answer"]


class ParsingTests(unittest.TestCase):
    def test_gsm8k_item_takes_the_number_after_the_marks_and_drops_calculator_marks(self):
        item = public_items.gsm8k_item(GSM8K_RECORD, 7, "train")
        self.assertEqual(list(item), ITEM_KEYS)
        self.assertEqual(item["id"], "gsm8k_train_00007")
        self.assertEqual((item["source"], item["subject"], item["level"]), ("gsm8k_train", "grade_school_math", None))
        self.assertEqual(item["problem"], GSM8K_RECORD["question"].strip())
        self.assertEqual(item["solution"], "She works 5*10 = 50 hours.\nShe makes 50*18 = $900.")
        self.assertEqual(item["answer"], "1900")
        self.assertEqual(public_items.gsm8k_item(GSM8K_RECORD, 7, "test")["id"], "gsm8k_test_00007")

    def test_math_train_item_takes_the_last_boxed_answer(self):
        item = public_items.math_train_item(MATH_RECORD, "counting_and_probability", 12)
        self.assertEqual(list(item), ITEM_KEYS)
        self.assertEqual(item["id"], "math_train_counting_and_probability_0012")
        self.assertEqual((item["source"], item["subject"], item["level"]), ("math_train", "counting_probability", 2))
        self.assertEqual(item["answer"], "\\frac{20}{2}")
        self.assertEqual(item["solution"], MATH_RECORD["solution"])

    def test_math_train_item_without_a_boxed_answer_is_left_out(self):
        for solution in ["The answer is 5.", "There are $\\boxed{}$ primes."]:
            self.assertIsNone(public_items.math_train_item({**MATH_RECORD, "solution": solution}, "algebra", 0))

    def test_an_unknown_level_is_none(self):
        item = public_items.math_train_item({**MATH_RECORD, "level": "Level ?"}, "geometry", 3)
        self.assertIsNone(item["level"])

    def test_math500_item_keeps_the_id_and_family_of_math500_py(self):
        item = public_items.math500_item(MATH500_RECORD)
        row = math500.math500_rows([MATH500_RECORD])[0]
        self.assertEqual(list(item), ITEM_KEYS)
        self.assertEqual(item["id"], row["id"])
        self.assertEqual(item["subject"], row["family"])
        self.assertEqual((item["source"], item["level"], item["answer"]), ("math500", 4, "7"))

    def test_eval_row_asks_the_problem_with_the_shared_system_prompt(self):
        item = public_items.math500_item(MATH500_RECORD)
        row = public_items.eval_row(item)
        self.assertEqual(row["messages"], items.prompt_messages(item["problem"]))
        self.assertEqual(row["messages"][0]["content"], items.SYSTEM_PROMPT)
        self.assertEqual({k: row[k] for k in ITEM_KEYS}, item)

    def test_written_rows_survive_a_reader_that_splits_at_unicode_line_breaks(self):
        row = {"id": "gsm8k_train_02381", "problem": "A line\u2028break and a pound sign \u00a3 in one question."}
        data = public_items.jsonl_bytes([row, row])
        self.assertEqual([json.loads(line) for line in data.decode("utf-8").splitlines()], [row, row])

    def test_reference_hint_holds_the_solution_and_the_final_answer(self):
        item = public_items.gsm8k_item(GSM8K_RECORD, 0, "train")
        self.assertEqual(
            public_items.reference_hint(item),
            "Reference solution:\nShe works 5*10 = 50 hours.\nShe makes 50*18 = $900.\nReference final answer: 1900",
        )


class SourceTests(unittest.TestCase):
    def test_every_source_pins_a_commit_a_license_and_its_files(self):
        for name, src in public_items.SOURCES.items():
            self.assertRegex(src["revision"], r"^[0-9a-f]{40}$", name)
            self.assertTrue(src["license"] and src["files"] and src["rows"], name)
        self.assertEqual(set(public_items.ITEM_SOURCES), set(public_items.SOURCES) - {"math_test"})

    def test_pins_agree_with_the_earlier_math_code(self):
        self.assertEqual(public_items.SOURCES["gsm8k_train"]["revision"], build_rows.GSM8K["revision"])
        self.assertEqual(public_items.SOURCES["gsm8k_train"]["files"], [build_rows.GSM8K["file"]])
        self.assertIn(public_items.SOURCES["math500"]["revision"], math500.__doc__)

    def test_read_source_refuses_a_file_with_another_row_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = public_items.raw_path(Path(tmp), "math500", "test.jsonl")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(MATH500_RECORD) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "1 records, the pinned revision has 500"):
                public_items.read_source(Path(tmp), "math500")


@unittest.skipUnless(
    all((public_items.DATA_DIR / f"items_{name}.jsonl").is_file() for name in public_items.ITEM_SOURCES),
    "run competition_ft/generality/math/public_items.py to build the item files",
)
class BuiltItemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = {
            name: public_items.read_jsonl(public_items.DATA_DIR / f"items_{name}.jsonl")
            for name in public_items.ITEM_SOURCES
        }

    def test_counts_and_unique_ids(self):
        counts = {name: len(rows) for name, rows in self.items.items()}
        self.assertEqual(counts, {"gsm8k_train": 7473, "math_train": 7498, "gsm8k_test": 1319, "math500": 500})
        ids = [item["id"] for rows in self.items.values() for item in rows]
        self.assertEqual(len(set(ids)), len(ids))

    def test_every_item_has_a_problem_a_solution_and_an_answer(self):
        for rows in self.items.values():
            for item in rows:
                self.assertTrue(item["problem"] and item["solution"] and item["answer"], item["id"])

    def test_gsm8k_answers_are_whole_numbers(self):
        for name in ("gsm8k_train", "gsm8k_test"):
            for item in self.items[name]:
                self.assertRegex(item["answer"], r"^-?\d+$", item["id"])

    def test_checker_scores_all_500_math500_references(self):
        for item in self.items["math500"]:
            answer = item["answer"]
            self.assertTrue(check_math.evaluates(answer), item["id"])
            self.assertTrue(check_math.equal(answer, answer), item["id"])
            self.assertTrue(check_math.equal("$\\boxed{" + answer + "}$", answer), item["id"])
            self.assertEqual(check_math.last_boxed(item["solution"]), answer, item["id"])
            self.assertTrue(check_math.score(item, f"Work.\n<answer>{answer}</answer>")["correct"], item["id"])

    def test_math500_holds_the_316_plain_number_items(self):
        plain = [item for item in self.items["math500"] if re.fullmatch(r"-?\d+(?:\.\d+)?", item["answer"])]
        self.assertEqual(len(plain), 316)


if __name__ == "__main__":
    unittest.main()
