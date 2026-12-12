"""CPU tests for the finance eval of experiment 061: how a reply's answer is read and scored, and how TAT-QA and
FinQA questions become items."""

from __future__ import annotations

import unittest

from competition_ft.generality.finance import check, items, rows
from competition_ft.generality.math import eval_public


def number_item(values, scale="", forms=()):
    return {"checker": "finance", "kind": "number", "answer_values": values, "scale": scale, "percent_forms": forms}


def span_item(answers, scale=""):
    return {"checker": "finance", "kind": "spans", "answer": answers, "scale": scale}


def correct(item, answer):
    return check.score(item, f"Steps.\n<answer>{answer}</answer>")["correct"]


class ReadNumbersTest(unittest.TestCase):
    def test_signs_separators_and_scales(self):
        self.assertEqual(check.read_numbers("$1,234.5"), [(1234.5, 1.0, False)])
        self.assertEqual(check.read_numbers("(3.1)"), [(-3.1, 1.0, False)])
        self.assertEqual(check.read_numbers("−0.2%"), [(-0.2, 1.0, True)])
        self.assertEqual(check.read_numbers("0.5 million"), [(0.5, 1e6, False)])
        self.assertEqual(check.read_numbers("no number"), [])


class NumberScoreTest(unittest.TestCase):
    def test_percent_item_takes_the_three_forms_within_one_percent(self):
        item = number_item([17.7], "percent", [0.01])
        for answer in ("17.7", "17.70%", "0.177", "17.6"):
            self.assertTrue(correct(item, answer), answer)
        for answer in ("17.5", "18", "1770"):
            self.assertFalse(correct(item, answer), answer)

    def test_scaled_item_takes_the_unit_or_the_full_amount(self):
        item = number_item([94.0], "million")
        for answer in ("94", "94 million", "94,000,000", "$94.0"):
            self.assertTrue(correct(item, answer), answer)
        self.assertFalse(correct(item, "0.94"))

    def test_ratio_written_as_percent(self):
        item = number_item([3.61])
        self.assertTrue(correct(item, "361%"))
        self.assertFalse(correct(item, "361"))

    def test_sign_counts(self):
        item = number_item([-3.1])
        self.assertTrue(correct(item, "(3.1)"))
        self.assertTrue(correct(item, "-3.1"))
        self.assertFalse(correct(item, "3.1"))

    def test_finqa_item_takes_the_program_result_or_the_rounded_answer(self):
        item = number_item([0.14464, 14.0], forms=[100, 0.01])
        for answer in ("14%", "14.46", "0.1446", "14"):
            self.assertTrue(correct(item, answer), answer)
        self.assertFalse(correct(item, "15"))

    def test_first_number_of_the_answer_is_read(self):
        item = number_item([94.0])
        self.assertTrue(correct(item, "94 in 2019"))
        self.assertFalse(correct(item, "2019: 94"))

    def test_categories(self):
        item = number_item([1.0])
        self.assertEqual(check.score(item, "no tag 1")["category"], "no_answer")
        self.assertEqual(check.score(item, "<answer>none</answer>")["category"], "unparsable")
        self.assertEqual(check.score(item, "<answer>2</answer>")["category"], "wrong_value")
        self.assertEqual(check.score(item, "<answer>9</answer> then <answer>1</answer>")["category"], "correct")


class SpanScoreTest(unittest.TestCase):
    def test_text_span_ignores_case_articles_and_punctuation(self):
        item = span_item(["the modified retrospective method"])
        self.assertTrue(correct(item, "Modified retrospective method."))
        self.assertFalse(correct(item, "the full retrospective method"))

    def test_number_span_compares_values(self):
        item = span_item(["$0.5 million"])
        for answer in ("0.5 million", "$0.5 million", "500,000"):
            self.assertTrue(correct(item, answer), answer)
        self.assertFalse(correct(item, "0.6 million"))

    def test_multi_span_is_a_set(self):
        item = span_item(["1,568.6", "690.5"])
        for answer in ("1,568.6 | 690.5", "690.5 | 1,568.6", "1,568.6 and 690.5", "1,568.6, 690.5"):
            self.assertTrue(correct(item, answer), answer)
        for answer in ("1,568.6", "1,568.6 | 690.5 | 2019", "1,568.6 | 1,568.6"):
            self.assertFalse(correct(item, answer), answer)

    def test_single_span_with_semicolons_is_one_answer(self):
        item = span_item(["leases; purchase obligations"])
        self.assertTrue(correct(item, "Leases; purchase obligations"))
        self.assertFalse(correct(item, "leases | rent"))

    def test_yes_no(self):
        self.assertTrue(correct(span_item(["yes"]), "Yes"))
        self.assertFalse(correct(span_item(["yes"]), "no"))


DOCUMENT = {
    "table": {"uid": "t1", "table": [["", "2019", "2018"], ["Revenue", "$1,200", "$1,000"]]},
    "paragraphs": [{"uid": "p2", "order": 2, "text": "Second."}, {"uid": "p1", "order": 1, "text": "First."}],
    "questions": [
        {
            "uid": "q1",
            "question": "What is the change?",
            "answer": 200,
            "answer_type": "arithmetic",
            "answer_from": "table",
            "scale": "thousand",
            "derivation": "1,200-1,000",
        },
        {
            "uid": "q2",
            "question": "Which years?",
            "answer": ["2019", "2018"],
            "answer_type": "multi-span",
            "answer_from": "table",
            "scale": "",
        },
    ],
}
EXAMPLE = {
    "id": "ETR/2016/page_23.pdf-2",
    "filename": "ETR/2016/page_23.pdf",
    "pre_text": ["net revenue rose ."],
    "post_text": ["see note 2 ."],
    "table": [["", "amount"], ["2014 net revenue", "$ 5735"]],
    "qa": {
        "question": "what percent did it rise?",
        "exe_ans": 0.0164,
        "answer": "1.6%",
        "program": "divide(94, 5735)",
    },
}


class ItemsTest(unittest.TestCase):
    def test_tatqa_items(self):
        rows = list(items.tatqa_items([DOCUMENT], "test"))
        self.assertEqual([r["id"] for r in rows], ["tatqa_test_q1", "tatqa_test_q2"])
        first, second = rows
        self.assertEqual((first["kind"], first["answer_values"], first["scale"]), ("number", [200.0], "thousand"))
        self.assertEqual((second["kind"], second["answer"]), ("spans", ["2019", "2018"]))
        system, user = first["messages"]
        self.assertEqual(system["content"], items.SYSTEM)
        self.assertIn("| Revenue | $1,200 | $1,000 |", user["content"])
        self.assertLess(user["content"].index("First."), user["content"].index("Second."))
        self.assertTrue(user["content"].endswith("Question: What is the change?"))
        self.assertNotIn("1,200-1,000", user["content"])

    def test_finqa_items_hold_both_references(self):
        (row,) = items.finqa_items([EXAMPLE], "test")
        self.assertEqual(row["answer_values"], [0.0164, 1.6])
        self.assertEqual(row["percent_forms"], [100, 0.01])
        self.assertTrue(correct(row, "1.6%") and correct(row, "1.64") and not correct(row, "2"))

    def test_eval_routes_finance_items(self):
        (row,) = items.finqa_items([EXAMPLE], "test")
        self.assertEqual(eval_public.score_item(row, "<answer>1.6</answer>"), {"correct": True, "category": "correct"})


TRAIN_DOCUMENT = {
    "table": {
        "uid": "t9",
        "table": [
            ["", "Years Ended December 31,", ""],
            ["", "2019", "2018"],
            ["Revenue", "$1,250.5", "1,100.2"],
            ["Cost", "(700.1)", "650.3"],
        ],
    },
    "paragraphs": [
        {"uid": "p0", "order": 1, "text": "Revenue grew on volume."},
        {
            "uid": "p1",
            "order": 2,
            "text": "We adopted the modified retrospective method in 2019; fees were 42.5 million.",
        },
    ],
    "questions": [
        {
            "uid": "a",
            "question": "What is the change in revenue?",
            "answer": 150.3,
            "answer_type": "arithmetic",
            "answer_from": "table",
            "scale": "million",
            "derivation": "1,250.5 - 1,100.2",
            "rel_paragraphs": [],
        },
        {
            "uid": "b",
            "question": "Which method?",
            "answer": ["the modified retrospective method"],
            "answer_type": "span",
            "answer_from": "text",
            "scale": "",
            "derivation": "",
            "rel_paragraphs": ["2"],
        },
        {
            "uid": "c",
            "question": "When?",
            "answer": "31 January 2029",
            "answer_type": "arithmetic",
            "answer_from": "text",
            "scale": "",
            "derivation": "",
            "rel_paragraphs": [],
        },
    ],
}


class RowsTest(unittest.TestCase):
    def test_targets(self):
        arithmetic, span, date = TRAIN_DOCUMENT["questions"]
        self.assertEqual(rows.target(arithmetic), "1,250.5 - 1,100.2 = 150.3\n<answer>150.3</answer>")
        self.assertEqual(rows.target(span), "<answer>the modified retrospective method</answer>")
        self.assertEqual(rows.target(date), "<answer>31 January 2029</answer>")
        self.assertEqual(rows.number_text(3.0), "3")
        money = {"answer": ["$ 4,667.7", "17.7%", "the 3 segments"], "answer_type": "multi-span"}
        self.assertEqual(rows.target(money), "<answer>4,667.7 | 17.7 | the 3 segments</answer>")

    def test_hint_names_where_each_fact_sits(self):
        arithmetic, span, _ = TRAIN_DOCUMENT["questions"]
        text = rows.hint(TRAIN_DOCUMENT, arithmetic)
        self.assertIn("Reference answer: 150.3 (scale: million)", text)
        self.assertIn("Derivation: 1,250.5 - 1,100.2", text)
        self.assertIn("$1,250.5 in the table, row 'Revenue', column 'Years Ended December 31, 2019'", text)
        self.assertIn(
            "'the modified retrospective method' in paragraph 2 of the text", rows.hint(TRAIN_DOCUMENT, span)
        )

    def test_places_found_by_matching(self):
        average = {"answer": 312.8, "answer_type": "arithmetic", "derivation": "(700.1 + 42.5 + 999.9) / 3",
                   "rel_paragraphs": []}  # fmt: skip
        self.assertEqual(
            rows.fact_places(TRAIN_DOCUMENT, average),
            [
                "(700.1) in the table, row 'Cost', column 'Years Ended December 31, 2019'",
                "42.5 in paragraph 2 of the text",
            ],
        )  # 999.9 is nowhere and 3 is a constant
        count = {"answer": 2, "answer_type": "count", "derivation": "Revenue ## Cost", "rel_paragraphs": []}
        self.assertEqual(
            rows.fact_places(TRAIN_DOCUMENT, count),
            ["'Revenue' in the table, a row label", "'Cost' in the table, a row label"],
        )
        year = {"answer": ["2018"], "answer_type": "span", "derivation": "", "rel_paragraphs": []}
        self.assertEqual(rows.fact_places(TRAIN_DOCUMENT, year), ["'2018' in the table's header"])

    def test_overlap_by_table_figures_or_paragraph(self):
        figures = {"1250.5", "1100.2", "700.1", "650.3"}
        self.assertFalse(rows.overlaps(TRAIN_DOCUMENT, [figures], set()))  # 4 figures: under MIN_CELLS
        cells = [str(v) for v in (11, 12, 13, 14, 15, 16, 17, 2019)]
        document = {**TRAIN_DOCUMENT, "table": {"uid": "t", "table": [cells]}}
        self.assertTrue(rows.overlaps(document, [{"11", "12", "13", "14", "99"}], set()))
        self.assertFalse(rows.overlaps(document, [{"11", "12", "99", "2019"}], set()))
        line = rows._paragraph_key("We adopted the modified retrospective method in 2019, as the long note says here.")
        long = {
            **TRAIN_DOCUMENT,
            "paragraphs": [
                {
                    "order": 1,
                    "text": "We adopted the modified retrospective method in 2019, as the long note says here.",
                }
            ],
        }
        self.assertTrue(rows.overlaps(long, [], {line}))

    def test_rows_keep_the_highest_uncertainty_first(self):
        built, counts = rows.build_rows(
            [TRAIN_DOCUMENT], {"tatqa_train_a": 0.5, "tatqa_train_b": 2.0, "tatqa_train_c": 1.0}, [], set(), 2
        )
        self.assertEqual([r["id"] for r in built], ["tatqa_train_b", "tatqa_train_c"])
        self.assertEqual([r["confidence"] for r in built], [1.0, 0.5])
        first = built[0]
        self.assertEqual(
            first["messages"][-1], {"role": "assistant", "content": rows.target(TRAIN_DOCUMENT["questions"][1])}
        )
        self.assertEqual(first["answer"], "the modified retrospective method")
        self.assertNotIn("Reference answer", first["messages"][1]["content"])
        self.assertEqual(counts["rows"], 2)


if __name__ == "__main__":
    unittest.main()
