"""CPU tests for the answer checker of the public math items (experiment 051): pairs that are equal, pairs that are not,
the boxed form, the binary score, and answers that must neither raise nor stall."""

from __future__ import annotations

import time
import unittest

from competition_ft.generality.math import check, check_math

# (reference answer, another way to write the same answer)
EQUAL = [
    # fractions and decimals
    ("\\frac{1}{2}", "\\frac12"),
    ("\\frac{1}{2}", "1/2"),
    ("\\frac{1}{2}", "0.5"),
    ("\\frac{1}{2}", "$\\dfrac{2}{4}$"),
    ("\\frac{14}{3}", "4\\frac{2}{3}"),
    ("1\\frac{4}{5}", "1.8"),
    ("-\\frac{3}{8}", "\\frac{-3}{8}"),
    (".35625", "0.356250"),
    ("\\frac 59", "\\boxed{\\frac{5}{9}}"),
    ("\\frac9{19}", "9/19"),
    # radicals and pi
    ("2\\sqrt{5}", "\\sqrt{20}"),
    ("11\\sqrt2", "11 \\sqrt{2}"),
    ("\\frac{\\sqrt{3}}{3}", "\\frac{1}{\\sqrt{3}}"),
    ("\\frac{\\sqrt{3}}{3}", "sqrt(3)/3"),
    ("1+2\\sqrt{3}", "2\\sqrt{3}+1"),
    ("\\sqrt[3]{-8}", "-2"),
    ("8 \\pi", "8\\pi"),
    ("-\\frac{\\pi}{6}", "-\\pi/6"),
    ("18+2\\pi", "2π + 18"),
    ("\\frac{20000}{\\pi}", "20000/pi"),
    # intervals
    ("(3,4]", "\\left(3, 4\\right]"),
    ("(-\\infty, 2) \\cup (3, \\infty)", "(-\\infty,2)\\cup(3,\\infty)"),
    ("x \\in [-2,7]", "[-2, 7]"),
    ("\\left(\\frac{3}{5},\\frac{8}{3}\\right]", "(0.6, 8/3]"),
    ("(2,\\infty)", "(2, ∞)"),
    # tuples, vectors and matrices
    ("(6,31,-1)", "( 6 , 31 , -1 )"),
    ("\\left( \\frac{3}{2}, -13 \\right)", "(1.5,-13)"),
    ("\\begin{pmatrix} -7 \\\\ 16 \\\\ 5 \\end{pmatrix}", "(-7, 16, 5)"),
    ("\\begin{pmatrix} 1/5 \\\\ -18/5 \\end{pmatrix}", "[0.2, -3.6]"),
    ("\\begin{pmatrix} -7 \\\\ 16 \\\\ 5 \\end{pmatrix}", "\\begin{pmatrix} -7 & 16 & 5 \\end{pmatrix}"),
    ("\\begin{pmatrix} -1 & 0 \\\\ 0 & -1 \\end{pmatrix}", "\\begin{bmatrix}-1&0\\\\0&-1\\end{bmatrix}"),
    # units, degrees, currency, percent and thousands marks
    ("15\\mbox{ cm}^2", "15"),
    ("864 \\mbox{ inches}^2", "864 square inches"),
    ("5.4 \\text{ cents}", "5.4"),
    ("\\frac{270}7\\text{ degrees}", "\\frac{270}{7}"),
    ("30^\\circ", "30"),
    ("30^\\circ", "30 degrees"),
    ("\\$18.90", "18.9"),
    ("\\$32,\\!348", "32348"),
    ("58,500", "58500"),
    ("10,\\!080", "10{,}080"),
    ("17\\%", "17"),
    ("72", "$72.00"),
    ("72", "72 clips"),
    ("1200", "1,200"),
    # text answers
    ("\\text{east}", "East"),
    ("\\text{(B)}", "B"),
    ("\\text{(B)}", "(B)"),
    ("\\text{Evelyn}", "\\text{Evelyn}"),
    ("\\text{ellipse}", "ellipse"),
    # more than one answer
    ("-2,1", "1, -2"),
    ("3, 5, 7", "7,5,3"),
    ("\\{1\\pm\\sqrt{5},-2\\}", "-2, 1+\\sqrt{5}, 1-\\sqrt{5}"),
    ("-2,1", "x = -2 or x = 1"),
    ("1 \\pm \\sqrt{19}", "1+\\sqrt{19} and 1-\\sqrt{19}"),
    ("3 \\pm 2 \\sqrt{2}", "3-2\\sqrt{2}, 3+2\\sqrt{2}"),
    ("6, 8\\text{, and }10", "10, 8, 6"),
    # expressions, equations, complex numbers and other bases
    ("x=5", "5"),
    ("y = 2x + 3", "y=3+2x"),
    ("x^3+3x-6", "-6 + 3x + x^3"),
    ("(a+5)(b+2)", "(b+2)(a+5)"),
    ("6 - 5i", "-5i+6"),
    ("\\cot x", "\\frac{\\cos x}{\\sin x}"),
    ("2516_8", "2516"),
    ("4210_{5}", "4210_5"),
    ("5x - 7y + 11z + 4 = 0", "5x-7y+11z+4=0"),
    ("3R^2", "3 R^{2}"),
    ("2^{10}", "1024"),
]
# (reference answer, an answer that is wrong)
DIFFERENT = [
    ("\\frac{1}{2}", "\\frac{1}{3}"),
    ("\\frac{1}{3}", "0.33"),
    ("\\frac{1}{3}", "0.3333"),
    ("\\frac{14}{3}", "\\frac{3}{14}"),
    ("1\\frac{4}{5}", "\\frac{4}{5}"),
    (".5", "5"),
    ("2\\sqrt{5}", "\\sqrt{10}"),
    ("2\\sqrt{5}", "4.47"),
    ("\\frac{\\sqrt{3}}{3}", "\\frac{\\sqrt{3}}{2}"),
    ("8 \\pi", "8"),
    ("8 \\pi", "25.13"),
    ("-\\frac{\\pi}{6}", "\\frac{\\pi}{6}"),
    ("(3,4]", "(3,4)"),
    ("(3,4]", "[3,4]"),
    ("(-\\infty, 2) \\cup (3, \\infty)", "(-\\infty, 2)"),
    ("x \\in [-2,7]", "[-2,7)"),
    ("(2,\\infty)", "(-\\infty,2)"),
    ("(6,31,-1)", "(6,-1,31)"),
    ("(2,4)", "(4,2)"),
    ("(2,4)", "2,4"),
    ("\\begin{pmatrix} -7 \\\\ 16 \\\\ 5 \\end{pmatrix}", "(-7, 16)"),
    ("\\begin{pmatrix} -7 \\\\ 16 \\\\ 5 \\end{pmatrix}", "-7, 16, 5"),
    ("\\begin{pmatrix} 1/5 \\\\ -18/5 \\end{pmatrix}", "[0.2, 3.6]"),
    ("[3,4]", "(3,4)"),
    ("\\begin{pmatrix} -1 & 0 \\\\ 0 & -1 \\end{pmatrix}", "\\begin{pmatrix} -1 & 0 \\\\ 0 & 1 \\end{pmatrix}"),
    ("15\\mbox{ cm}^2", "15^2"),
    ("5.4 \\text{ cents}", "54"),
    ("30^\\circ", "60"),
    ("\\$18.90", "18.09"),
    ("58,500", "58,5"),
    ("72", "27"),
    ("72", "7.2"),
    ("\\text{east}", "west"),
    ("\\text{east}", "seat"),
    ("\\text{(B)}", "C"),
    ("\\text{Evelyn}", "Navin"),
    ("\\text{even}", "odd"),
    ("-2,1", "-2"),
    ("-2,1", "-2,1,3"),
    ("3, 5, 7", "3, 5, 9"),
    ("\\{1\\pm\\sqrt{5},-2\\}", "1+\\sqrt{5}, -2"),
    ("3 \\pm 2 \\sqrt{2}", "3+2\\sqrt{2}"),
    ("x=5", "-5"),
    ("y = 2x + 3", "2x - 3"),
    ("x^3+3x-6", "x^3+3x+6"),
    ("(a+5)(b+2)", "(a+2)(b+5)"),
    ("6 - 5i", "6 + 5i"),
    ("\\cot x", "\\tan x"),
    ("2516_8", "2517"),
    ("5x - 7y + 11z + 4 = 0", "5x - 7y + 11z - 4 = 0"),
    ("3R^2", "3r^2"),
    ("2k", "2"),
    ("2^{10}", "20"),
    ("12", ""),
]
MALFORMED = [
    "",
    "(",
    "{{{{",
    "\\sqrt{",
    "\\frac",
    "1/0",
    "0^{-1}",
    "\\sqrt[0]{4}",
    "x^^2",
    "200!",
    "9^{9^{9}}",
    "(10000^{10000})^{10000}",
    "\\infty - \\infty",
    "((((" * 500 + "1" + "))))" * 500,
    "5 " + "a" * 5000 + "!",
    "5 " + "ha " * 3000 + "!",
    "7" * 5000,
    "1\\frac" * 3000,
    "1,2," * 2000,
    "x=" * 1000,
    "\\begin{pmatrix}" * 50,
]


class EqualTests(unittest.TestCase):
    def test_equal_pairs_are_equal_in_both_directions(self):
        for reference, answer in EQUAL:
            self.assertTrue(check_math.equal(answer, reference), (reference, answer))
            self.assertTrue(check_math.equal(reference, answer), (reference, answer))

    def test_different_pairs_differ_in_both_directions(self):
        for reference, answer in DIFFERENT:
            self.assertFalse(check_math.equal(answer, reference), (reference, answer))
            self.assertFalse(check_math.equal(reference, answer), (reference, answer))

    def test_every_reference_of_the_lists_equals_itself_and_its_boxed_form(self):
        for reference, _ in EQUAL + DIFFERENT:
            self.assertTrue(check_math.equal(reference, reference), reference)
            self.assertTrue(check_math.equal("$\\boxed{" + reference + "}$", reference), reference)
            self.assertTrue(check_math.evaluates(reference), reference)

    def test_an_answer_that_does_not_evaluate_matches_by_its_text_only(self):
        self.assertFalse(check_math.evaluates("s^2 \\le 8r^2"))
        self.assertTrue(check_math.equal("s^2 \\le  8r^2", "s^2 \\le 8r^2"))
        self.assertFalse(check_math.equal("8r^2 \\ge s^2", "s^2 \\le 8r^2"))

    def test_last_boxed_matches_braces_and_takes_the_last_box(self):
        self.assertEqual(
            check_math.last_boxed("so $\\boxed{1}$, no: $\\boxed{\\frac{3}{\\sqrt{2}}}$."), "\\frac{3}{\\sqrt{2}}"
        )
        self.assertEqual(check_math.last_boxed("thus \\fbox{(B)}"), "(B)")
        self.assertEqual(check_math.last_boxed("the root is $\\boxed 2$."), "2")
        self.assertEqual(check_math.last_boxed("there are $\\boxed{}$ primes"), "")
        self.assertIsNone(check_math.last_boxed("no box here"))
        self.assertIsNone(check_math.last_boxed("\\boxed{never closed"))

    def test_normalize_drops_layout_units_and_marks(self):
        self.assertEqual(check_math.normalize("$\\boxed{ 15\\mbox{ cm}^2 }$"), "15")
        self.assertEqual(check_math.normalize("11,\\! 111,\\! 111,\\! 100"), "11111111100")
        self.assertEqual(check_math.normalize("\\left( 3, \\dfrac{\\pi}{2} \\right)"), "( 3, \\frac{\\pi}{2} )")
        self.assertEqual(check_math.normalize("**42.**"), "42")
        self.assertEqual(check_math.normalize(".5"), ".5")


class ScoreTests(unittest.TestCase):
    ITEM = {"answer": "\\frac{1}{2}"}

    def test_score_is_binary_and_reads_the_last_answer_tag(self):
        right = check_math.score(self.ITEM, "First <answer>3</answer>, corrected.\n<answer>0.5</answer>")
        self.assertEqual(right, {"correct": True, "answer": "0.5", "category": "correct"})
        wrong = check_math.score(self.ITEM, "<answer>0.5</answer> then <answer>\\frac{1}{3}</answer>")
        self.assertEqual(wrong, {"correct": False, "answer": "\\frac{1}{3}", "category": "wrong_value"})

    def test_a_missing_or_empty_tag_is_no_answer(self):
        self.assertEqual(
            check_math.score(self.ITEM, "The answer is 1/2."),
            {"correct": False, "answer": None, "category": "no_answer"},
        )
        self.assertEqual(check_math.score(self.ITEM, "<answer>  </answer>")["category"], "no_answer")

    def test_plain_numbers_score_as_the_numeric_checker_scores_them(self):
        numeric = {"answer": "1200", "decimals": 0, "intermediates": []}
        for text in ["1200", "1200.0", "1,200", "$1,200.00", "1200 dollars", " 1200 ", "1201", "120", "1200.5", "x"]:
            completion = f"Work.\n<answer>{text}</answer>"
            self.assertEqual(
                check_math.score(numeric, completion)["correct"], check.score(numeric, completion)["correct"], text
            )


class RobustnessTests(unittest.TestCase):
    def test_malformed_and_huge_answers_are_wrong_without_an_error_or_a_stall(self):
        start = time.monotonic()
        for answer in MALFORMED:
            self.assertFalse(check_math.equal(answer, "12"), answer[:40])
            self.assertFalse(check_math.equal("12", answer), answer[:40])
            self.assertFalse(check_math.score({"answer": "12"}, f"<answer>{answer}</answer>")["correct"], answer[:40])
        self.assertLess(time.monotonic() - start, 5.0)

    def test_a_tower_of_powers_is_refused_and_a_large_power_is_exact(self):
        self.assertFalse(check_math.evaluates("2^{2^{2^{2^{2}}}}"))
        self.assertTrue(check_math.equal("2^{4950}", "4^{2475}"))
        self.assertFalse(check_math.equal("2^{4950}", "2^{4951}"))


if __name__ == "__main__":
    unittest.main()
