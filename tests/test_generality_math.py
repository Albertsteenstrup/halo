"""CPU tests for the 044 math domain: seeded items, disjoint families, the checker, the hint and the row builder."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from competition_ft.build_diag_opsd_data import SYSTEM_PROMPT_SINGLE
from competition_ft.generality.math import build_rows, check, hints, items, math500

SQL_ROW_KEYS = [
    "id", "messages", "answer", "privileged_solution", "confidence", "pass_rate_base", "difficulty_bucket",
    "diagnosis_category", "domain", "difficulty", "category",
]  # fmt: skip
WORD_RE = re.compile(r"[a-z0-9_]+")
ALL_ITEMS = items.build_items()
TRAIN = [it for it in ALL_ITEMS if it["split"] == "train"]
HELDOUT = [it for it in ALL_ITEMS if it["split"] == "heldout"]


def _shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = WORD_RE.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _wrong(item: dict, delta: int = 7) -> str:
    return f"I add everything up.\n<answer>{Fraction(item['answer']) + delta}</answer>"


class ItemTests(unittest.TestCase):
    def test_generator_is_deterministic_and_seeded_per_family(self):
        self.assertEqual(items.build_items(), ALL_ITEMS)
        fam = items.FAMILIES["mixture"]
        self.assertEqual(items.build_family(fam), [it for it in ALL_ITEMS if it["family"] == "mixture"])
        other = items.SEED
        try:
            items.SEED = other + 1
            self.assertNotEqual(
                [it["question"] for it in items.build_family(fam)],
                [it["question"] for it in ALL_ITEMS if it["family"] == "mixture"],
            )
        finally:
            items.SEED = other

    def test_counts_ids_and_levels(self):
        train_fams = {it["family"] for it in TRAIN}
        heldout_fams = {it["family"] for it in HELDOUT}
        self.assertGreaterEqual(len(train_fams), 12)
        self.assertGreaterEqual(len(heldout_fams), 6)
        self.assertEqual(len(TRAIN), 50 * len(train_fams))
        self.assertEqual(len(HELDOUT), 50 * len(heldout_fams))
        self.assertEqual(len({it["id"] for it in ALL_ITEMS}), len(ALL_ITEMS))
        self.assertEqual(len({it["question"] for it in ALL_ITEMS}), len(ALL_ITEMS))
        self.assertEqual({it["difficulty"] for it in ALL_ITEMS}, set(items.LEVELS))

    def test_train_and_heldout_are_disjoint(self):
        train_fams = {it["family"] for it in TRAIN}
        heldout_fams = {it["family"] for it in HELDOUT}
        self.assertFalse(train_fams & heldout_fams)
        self.assertFalse({it["trap"] for it in TRAIN} & {it["trap"] for it in HELDOUT})
        train_shingles = set().union(*(_shingles(it["question"]) for it in TRAIN))
        shared = [it["id"] for it in HELDOUT if _shingles(it["question"]) & train_shingles]
        self.assertEqual(shared, [])

    def test_shingle_check_catches_a_copied_phrase(self):
        copied = TRAIN[0]["question"].split()[:9]
        self.assertTrue(_shingles(" ".join(copied)) & _shingles(TRAIN[0]["question"]))

    def test_every_gold_solution_passes_the_checker(self):
        for it in ALL_ITEMS:
            result = check.score(it, it["solution"])
            self.assertTrue(result["correct"], it["id"])
            self.assertEqual(result["graded"], 1.0, it["id"])
            gold = Fraction(it["answer"])
            self.assertEqual((gold * 10 ** it["decimals"]).denominator, 1, it["id"])
            self.assertTrue(it["solution"].endswith(f"<answer>{it['answer']}</answer>"))
            self.assertTrue(it["intermediates"], it["id"])
            self.assertTrue(it["pitfall"])

    def test_solution_lines_name_the_intermediates(self):
        for it in ALL_ITEMS:
            lines = it["solution"].splitlines()[:-1]
            self.assertEqual(len(lines), len(it["intermediates"]) + 1, it["id"])
            for line, (name, value) in zip(lines, it["intermediates"], strict=False):
                self.assertTrue(line.startswith(f"{name}: ") and line.endswith(f" = {value}"), (it["id"], line))


class CheckTests(unittest.TestCase):
    INT_ITEM = {"answer": "1200", "decimals": 0, "intermediates": [["Subtotal", "800"]]}
    MONEY_ITEM = {"answer": "12.50", "decimals": 2, "intermediates": [["Before tax", "11.75"]]}

    def _score(self, item, text):
        return check.score(item, f"Work.\n<answer>{text}</answer>")

    def test_accepts_equivalent_number_forms(self):
        for text in ["1200", "1200.0", "1200.00", "1,200", "$1,200.00", "1200 dollars", " 1200 "]:
            self.assertTrue(self._score(self.INT_ITEM, text)["correct"], text)
        for text in ["12.5", "12.50", "$12.50", "12.500", "12.4999", "25/2"]:
            self.assertTrue(self._score(self.MONEY_ITEM, text)["correct"], text)

    def test_rejects_wrong_values(self):
        for text in ["1201", "120", "12000", "1200.5"]:
            self.assertFalse(self._score(self.INT_ITEM, text)["correct"], text)
        for text in ["12.49", "12.56", "1250", "12.6"]:
            self.assertFalse(self._score(self.MONEY_ITEM, text)["correct"], text)

    def test_last_tag_wins_and_missing_tags_fail(self):
        self.assertTrue(check.score(self.INT_ITEM, "<answer>5</answer> then <answer>1200</answer>")["correct"])
        self.assertFalse(check.score(self.INT_ITEM, "<answer>1200</answer> then <answer>5</answer>")["correct"])
        none = check.score(self.INT_ITEM, "The answer is 1200.")
        self.assertEqual(
            (none["correct"], none["graded"], none["parsed"], none["category"]), (False, 0.0, None, "no_answer")
        )
        self.assertEqual(self._score(self.INT_ITEM, "unknown")["category"], "unparsable")

    def test_graded_score_and_categories(self):
        self.assertAlmostEqual(self._score(self.INT_ITEM, "1080")["graded"], 0.9)
        self.assertEqual(self._score(self.INT_ITEM, "3000")["graded"], 0.0)
        self.assertAlmostEqual(
            check.score({"answer": "0.5", "decimals": 2, "intermediates": []}, "<answer>1</answer>")["graded"], 0.5
        )
        self.assertEqual(self._score(self.INT_ITEM, "800")["category"], "intermediate_value")
        self.assertEqual(self._score(self.INT_ITEM, "1205")["category"], "near_miss")
        self.assertEqual(self._score(self.INT_ITEM, "1500")["category"], "wrong_value")
        self.assertEqual(self._score(self.INT_ITEM, "1200")["category"], "correct")


class HintTests(unittest.TestCase):
    ITEM = next(it for it in TRAIN if it["family"] == "stacked_discount" and it["difficulty"] == "hard")

    def test_hint_has_all_five_parts_in_order(self):
        first_name, first_value = self.ITEM["intermediates"][0]
        failed = f"The {first_name.lower()} is {first_value}. Then I subtract.\n<answer>99.99</answer>"
        result = check.score(self.ITEM, failed)
        hint = hints.build_hint(self.ITEM, failed, result, (3, 8))
        lines = hint.splitlines()
        self.assertEqual(lines[0], f"Base model failure mode: {result['category']} (base pass rate: 3/8).")
        self.assertTrue(lines[1].startswith("Where the answer differs: the failed answer is 99.99 but the verified"))
        self.assertIn(self.ITEM["answer"], lines[1])
        second_name, second_value = self.ITEM["intermediates"][1]
        self.assertIn(
            f"first intermediate value missing from the failed solution is {second_name} = {second_value}", lines[1]
        )
        self.assertTrue(lines[2].startswith("Base model failed solution: The "))
        self.assertEqual(lines[3], f"Family pitfall rule: {self.ITEM['pitfall']}")
        self.assertEqual(lines[4], "Verified gold solution:")
        self.assertEqual("\n".join(lines[5:]), self.ITEM["solution"])

    def test_hint_without_answer_and_with_every_intermediate(self):
        failed = " ".join(value for _, value in self.ITEM["intermediates"]) + " and I ran out of room"
        hint = hints.build_hint(self.ITEM, failed, check.score(self.ITEM, failed), (0, 8))
        self.assertIn("no_answer (base pass rate: 0/8)", hint)
        self.assertIn("no number in an <answer> tag", hint)
        self.assertIn("every intermediate value of the gold solution appears", hint)

    def test_failed_solution_is_truncated(self):
        failed = "word " * 500 + "<answer>1</answer>"
        line = hints.build_hint(self.ITEM, failed, check.score(self.ITEM, failed), (1, 8)).splitlines()[2]
        body = line.removeprefix("Base model failed solution: ")
        self.assertEqual(len(body), hints.MAX_FAILED_CHARS)
        self.assertTrue(body.endswith("..."))


class RowBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        cls.passes = {it["id"]: idx % 9 for idx, it in enumerate(TRAIN)}
        rollouts = []
        for it in TRAIN:
            for seed in range(101, 109):
                good = seed - 101 < cls.passes[it["id"]]
                rollouts.append({"id": it["id"], "seed": seed, "text": it["solution"] if good else _wrong(it, seed),
                                 "finish_reason": "stop"})  # fmt: skip
        rehearsal = []
        for i in range(400):
            text = f"Step {i}.\n<answer>{i}</answer>" if i % 10 else "No tag here."
            rehearsal.append({"id": f"gsm8k_train_{i:05d}", "question": f"Question {i}?", "gold": str(i + i % 2),
                              "answer_text": text, "finish_reason": "length" if i % 25 == 3 else "stop"})  # fmt: skip
        (out / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rollouts))
        (out / "rehearsal_answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rehearsal))
        cls.summary = build_rows.build_all(out / "rollouts.jsonl", out / "rehearsal_answers.jsonl", out)
        cls.files = {name: (out / name).read_bytes() for name in cls.summary["sha256"]}
        cls.rows = {name: [json.loads(line) for line in data.splitlines()] for name, data in cls.files.items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_drops_items_solved_every_time(self):
        hint_rows = self.rows["diag_math.jsonl"]
        kept = {r["id"] for r in hint_rows}
        self.assertEqual(kept, {i for i, p in self.passes.items() if p < 8})
        self.assertEqual(self.summary["dropped_solved_every_time"], sum(p == 8 for p in self.passes.values()))
        for row in hint_rows:
            p = self.passes[row["id"]]
            self.assertEqual(row["confidence"], round(max(0.15, 1 - p / 8), 4))
            self.assertEqual(row["pass_rate_base"], p / 8)
            self.assertIn(f"(base pass rate: {p}/8)", row["privileged_solution"])
            self.assertIn("the failed answer is", row["privileged_solution"])

    def test_hint_uses_lowest_seed_among_equal_failures(self):
        row = self.rows["diag_math.jsonl"][0]
        item = next(it for it in TRAIN if it["id"] == row["id"])
        first_failed_seed = 101 + self.passes[item["id"]]
        expected = f"{float(Fraction(item['answer']) + first_failed_seed):.12g}"
        self.assertIn(f"the failed answer is {expected} but", row["privileged_solution"])

    def test_rows_match_the_sql_format_with_the_math_system_prompt(self):
        for row in self.rows["diag_math_rehearse.jsonl"]:
            self.assertEqual(list(row), SQL_ROW_KEYS)
            self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
            self.assertEqual(row["messages"][0]["content"], items.SYSTEM_PROMPT)
        self.assertNotEqual(items.SYSTEM_PROMPT, SYSTEM_PROMPT_SINGLE)
        first = self.rows["diag_math.jsonl"][0]
        item = next(it for it in TRAIN if it["id"] == first["id"])
        self.assertEqual(first["messages"][1]["content"], item["question"])
        self.assertEqual(first["messages"][2]["content"], item["solution"])
        self.assertEqual(first["answer"], item["answer"])

    def test_rehearsal_share_and_rows(self):
        hint_rows, mix = self.rows["diag_math.jsonl"], self.rows["diag_math_rehearse.jsonl"]
        n_rehearsal = round(len(hint_rows) * 0.2546 / 0.7454)
        self.assertEqual(len(mix), len(hint_rows) + n_rehearsal)
        self.assertAlmostEqual(n_rehearsal / len(mix), 0.2546, places=2)
        self.assertEqual(mix[: len(hint_rows)], hint_rows)
        rehearsal = mix[len(hint_rows) :]
        mean = round(sum(r["confidence"] for r in hint_rows) / len(hint_rows), 4)
        self.assertTrue(all(r["privileged_solution"] == "" and r["confidence"] == mean for r in rehearsal))
        ids = [int(r["id"].rsplit("_", 1)[1]) for r in rehearsal]
        self.assertTrue(all(i % 10 and i % 25 != 3 for i in ids))
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(rehearsal[0]["messages"][2]["content"], f"Step {ids[0]}.\n<answer>{ids[0]}</answer>")

    def test_nohint_file_differs_only_in_privileged_solution(self):
        mix, nohint = self.rows["diag_math_rehearse.jsonl"], self.rows["diag_math_rehearse_nohint.jsonl"]
        self.assertEqual(len(mix), len(nohint))
        self.assertTrue(any(r["privileged_solution"] for r in mix))
        for a, b in zip(mix, nohint, strict=False):
            self.assertEqual(b["privileged_solution"], "")
            self.assertEqual({**a, "privileged_solution": ""}, b)
            self.assertEqual(list(a), list(b))

    def test_heldout_file_and_hashes(self):
        heldout = self.rows["heldout.jsonl"]
        self.assertEqual([r["id"] for r in heldout], [it["id"] for it in HELDOUT])
        self.assertTrue(all(r["domain"] == r["family"] for r in heldout))
        for name, data in self.files.items():
            self.assertEqual(self.summary["sha256"][name], hashlib.sha256(data).hexdigest())
        self.assertEqual(self.summary["rehearsal_source"]["repo_id"], "openai/gsm8k")

    def test_rejects_missing_rollouts(self):
        with self.assertRaises(ValueError):
            build_rows.build_hint_rows(TRAIN[:2], [{"id": TRAIN[0]["id"], "seed": 101, "text": "x"}])


class SelfTargetTests(unittest.TestCase):
    """046: the teacher prompt and the replacement of gold targets by answers written with the hint."""

    def setUp(self):
        self.a, self.b = TRAIN[0], TRAIN[1]
        self.rows = [
            build_rows._row(it["id"], it["question"], it["solution"], it["answer"], f"hint for {it['id']}", 0.5)
            for it in (self.a, self.b)
        ] + [build_rows._row("gsm8k_train_00001", "Q?", "Step.\n<answer>1</answer>", "1", "", 0.5)]

    def _answer(self, item, seed, text, finish="stop"):
        return {"id": item["id"], "seed": seed, "text": text, "finish_reason": finish}

    def test_hint_template_equals_the_training_config(self):
        config = Path("competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml").read_text()
        quoted = re.search(r'^sdpg_hint_template: (".*")$', config, re.M).group(1)
        self.assertEqual(build_rows.HINT_TEMPLATE, json.loads(quoted))

    def test_teacher_messages_append_the_hint_to_the_user_turn(self):
        msgs = build_rows.teacher_messages(self.rows[0])
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertEqual(
            msgs[1]["content"],
            self.a["question"] + build_rows.HINT_TEMPLATE.format(solution=f"hint for {self.a['id']}"),
        )
        self.assertEqual(self.rows[0]["messages"][1]["content"], self.a["question"])

    def test_prefers_own_answer_then_clean_hinted_answer_then_gold(self):
        c = TRAIN[2]
        self.rows.insert(2, build_rows._row(c["id"], c["question"], c["solution"], c["answer"], "hint for c", 0.5))
        right = {it["id"]: f"My steps.\n<answer>{it['answer']}</answer>" for it in (self.a, self.b, c)}
        own = [
            self._answer(self.a, 103, "Own 103.\n" + right[self.a["id"]]),
            self._answer(self.a, 102, "Own 102.\n" + right[self.a["id"]]),
            self._answer(self.a, 101, _wrong(self.a)),
            self._answer(self.b, 101, "Own cut off.\n" + right[self.b["id"]], finish="length"),
            self._answer(c, 101, _wrong(c)),
        ]
        hinted = [
            self._answer(self.a, 101, "Written.\n" + right[self.a["id"]]),
            self._answer(self.b, 104, "Written 104.\n" + right[self.b["id"]]),
            self._answer(self.b, 103, "Written 103.\n" + right[self.b["id"]]),
            self._answer(self.b, 102, "As the hint says.\n" + right[self.b["id"]]),
            self._answer(self.b, 101, _wrong(self.b)),
            self._answer(c, 101, right[c["id"]], finish="length"),
        ]
        rows, stats = build_rows.build_self_target_rows(self.rows, hinted, TRAIN, own)
        self.assertEqual(rows[0]["messages"][-1]["content"], "Own 102.\n" + right[self.a["id"]])
        self.assertEqual(rows[1]["messages"][-1]["content"], "Written 103.\n" + right[self.b["id"]])
        self.assertEqual({**rows[1], "messages": self.rows[1]["messages"]}, self.rows[1])
        self.assertEqual(rows[2], self.rows[2])
        self.assertEqual(rows[3], self.rows[3])
        self.assertEqual(stats["targets_by_source"], {"own": 1, "hinted": 1, "gold": 1})
        self.assertEqual(stats["skipped_hinted_answers"], {"wrong": 1, "mentions_hint": 1, "not_stop": 1})

    def test_math500_keeps_plain_number_answers(self):
        source = [
            {"problem": "P1", "solution": "S", "answer": " 42 ", "subject": "Number Theory", "level": 2,
             "unique_id": "test/number_theory/7.json"},
            {"problem": "P2", "solution": "S", "answer": "0.25", "subject": "Counting & Probability", "level": 4,
             "unique_id": "test/counting_and_probability/9.json"},
            {"problem": "P3", "solution": "S", "answer": "\\frac{14}{3}", "subject": "Algebra", "level": 3,
             "unique_id": "test/algebra/1.json"},
        ]  # fmt: skip
        rows = math500.math500_rows(source)
        self.assertEqual([(r["id"], r["answer"], r["decimals"]) for r in rows],
                         [("math500_number_theory_7", "42", 0), ("math500_counting_and_probability_9", "0.25", 2)])  # fmt: skip
        self.assertEqual(rows[1]["family"], "counting_probability")
        self.assertEqual(rows[0]["messages"], items.prompt_messages("P1"))
        self.assertTrue(check.score(rows[1], "<answer>0.25</answer>")["correct"])


if __name__ == "__main__":
    unittest.main()
