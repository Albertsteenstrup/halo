"""CPU tests for the 044 Python domain: generator, checker, hints and row builder.

Only gold code and the hand-written snippets below are executed; no model output runs here.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition_ft.decontamination import word_ngrams  # noqa: E402
from competition_ft.generality.python import build_rows, check, hints, items  # noqa: E402

SQL_ROW_KEYS = [
    "id", "messages", "answer", "privileged_solution", "confidence", "pass_rate_base", "difficulty_bucket",
    "diagnosis_category", "domain", "difficulty", "category",
]

# A plausible naive solution per family: it ignores the stated edge-case rules, so the hidden tests must catch it.
WRONG = {
    "rle_encode": (
        "import itertools\n\n\ndef {entry}(s):\n"
        "    return ''.join(c + str(len(list(g))) for c, g in itertools.groupby(s))\n"
    ),
    "interval_merge": (
        "def {entry}(spans):\n    out = []\n    for a, b in sorted(spans):\n"
        "        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n"
        "        else:\n            out.append([a, b])\n    return out\n"
    ),
    "window_sum": (
        "def {entry}(values, k):\n    best = 0\n    for i in range(len(values) - k + 1):\n"
        "        best = max(best, sum(values[i:i + k]))\n    return best\n"
    ),
    "top_words": (
        "from collections import Counter\n\n\ndef {entry}(text, k):\n"
        "    return [list(p) for p in Counter(text.split()).most_common(k)]\n"
    ),
    "group_totals": (
        "def {entry}(records):\n    totals = {{}}\n    for r in records:\n"
        "        totals[r['{key}']] = totals.get(r['{key}'], 0) + r['{val}']\n"
        "    return sorted([[g, t] for g, t in totals.items()], key=lambda x: (-x[1], x[0]))\n"
    ),
    "bracket_depth": (
        "def {entry}(s):\n    depth = best = 0\n    for c in s:\n        if c in '([{{<':\n"
        "            depth += 1\n            best = max(best, depth)\n        elif c in ')]}}>':\n"
        "            depth -= 1\n            if depth < 0:\n                return {sentinel!r}\n"
        "    return best if depth == 0 else {sentinel!r}\n"
    ),
    "chunk_list": "def {entry}(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n",
    "dedupe_keep": "def {entry}(words):\n    return list(dict.fromkeys(words))\n",
    "caesar_rotate": (
        "def {entry}(text, shift):\n    out = []\n    for c in text:\n        if c.isalpha():\n"
        "            base = ord('a') if c.islower() else ord('A')\n"
        "            out.append(chr(base + (ord(c) - base + shift) % 26))\n        else:\n"
        "            out.append(c)\n    return ''.join(out)\n"
    ),
    "flatten_nested": (
        "def {entry}(items):\n    out = []\n    for x in items:\n        if isinstance(x, list):\n"
        "            out.extend({entry}(x))\n        else:\n            out.append(x)\n    return out\n"
    ),
    "parse_pairs": "def {entry}(s):\n    return dict(part.split({kv!r}) for part in s.split({ps!r}))\n",
    "ledger_balance": (
        "def {entry}(transactions):\n    balance = {start}\n    for kind, amount in transactions:\n"
        "        balance += amount if kind == {dep!r} else -amount\n    return balance\n"
    ),
    "version_compare": "def {entry}(a, b):\n    lt, eq, gt = {out!r}\n    return lt if a < b else gt if a > b else eq\n",
    "rank_ties": (
        "def {entry}(scores):\n    order = sorted(scores, reverse=True)\n"
        "    return [order.index(s) + 1 for s in scores]\n"
    ),
    "word_wrap": (
        "def {entry}(text, width):\n    lines, line = [], ''\n    for w in text.split():\n"
        "        if line and len(line) + 1 + len(w) <= width:\n            line += ' ' + w\n"
        "        elif line:\n            lines.append(line)\n            line = w\n        else:\n"
        "            line = w\n    if line:\n        lines.append(line)\n    return lines\n"
    ),
    "histogram_bins": (
        "def {entry}(values):\n    counts = [0] * {bins}\n    for v in values:\n"
        "        i = (v - {start}) // {width}\n        if 0 <= i < {bins}:\n            counts[i] += 1\n"
        "    return counts\n"
    ),
    "grid_regions": (
        "def {entry}(grid):\n    rows = len(grid)\n    cols = len(grid[0]) if grid else 0\n    seen = set()\n"
        "    count = 0\n    for r in range(rows):\n        for c in range(cols):\n"
        "            if grid[r][c] == {land!r} and (r, c) not in seen:\n                count += 1\n"
        "                seen.add((r, c))\n                stack = [(r, c)]\n                while stack:\n"
        "                    y, x = stack.pop()\n"
        "                    for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):\n"
        "                        if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] == {land!r} "
        "and (ny, nx) not in seen:\n"
        "                            seen.add((ny, nx))\n                            stack.append((ny, nx))\n"
        "    return count\n"
    ),
    "case_convert": (
        "import re\n\n\ndef {entry}(name):\n"
        "    words = [w.lower() for w in re.split(r'[_\\- ]+|(?<=[a-z])(?=[A-Z])', name) if w]\n"
        "    return {join}\n"
    ),
}
CASE_JOIN = {
    "snake": "'_'.join(words)",
    "kebab": "'-'.join(words)",
    "camel": "''.join(w if i == 0 else w.capitalize() for i, w in enumerate(words))",
    "pascal": "''.join(w.capitalize() for w in words)",
}

# Hand-computed cases with fixed parameters, independent of the generator's own expected outputs.
ANCHORS = [
    ("rle_encode", {"entry": "f", "max_run": 3, "twists": ["count_first", "max_run", "omit_one"]},
     [(["aaaaab"], "3a2ab"), ([""], "")]),
    ("rle_encode", {"entry": "f", "max_run": 0, "twists": ["case_fold"]}, [(["aAAbB c"], "a3b2 1c1")]),
    ("interval_merge", {"entry": "f", "gap": -1, "min_len": 0, "twists": ["join_rule", "with_count"]},
     [([[[3, 5], [1, 3], [2, 2]]], [[1, 3, 2], [3, 5, 1]])]),
    ("interval_merge", {"entry": "f", "gap": 0, "min_len": 2, "twists": ["min_length", "reversed_pairs"]},
     [([[[4, 1], [5, 5], [8, 9]]], [[1, 4]])]),
    ("window_sum", {"entry": "f", "tie": "last", "twists": ["return_index"]},
     [([[1, 3, 2, 2, 1], 2], 1), ([[2, 2, 2], 2], 1)]),
    ("window_sum", {"entry": "f", "sentinel": None, "cap": 5, "twists": ["cap", "clamp_negatives", "short_input"]},
     [([[9, -4, 6], 2], 5), ([[1], 2], None)]),
    ("top_words", {"entry": "f", "tie": "first", "twists": ["case_fold", "strip_punct"]},
     [(["B a, b! A c", 5], [["b", 2], ["a", 2], ["c", 1]])]),
    ("top_words", {"entry": "f", "tie": "alpha", "stop": ["the"], "min_len": 3, "twists": ["min_len", "stopwords"]},
     [(["the cat the ox cat Dog dog dog", 2], [["cat", 2], ["dog", 2]])]),
    ("group_totals",
     {"entry": "f", "key": "team", "val": "hours", "min_count": 2, "twists": ["mean", "min_count", "skip_missing"]},
     [([[{"team": "a", "hours": 1}, {"team": "a", "hours": 2}, {"team": "b", "hours": 9},
         {"team": "a", "hours": None}, {"hours": 5}]], [["a", 1.5]])]),
    ("group_totals", {"entry": "f", "key": "city", "val": "units", "twists": ["key_normalize"]},
     [([[{"city": " Oslo", "units": 2}, {"city": "oslo", "units": 3}, {"city": "Rome", "units": 5}]],
       [["oslo", 5], ["rome", 5]])]),
    ("bracket_depth", {"entry": "f", "pairs": [["(", ")"], ["[", "]"]], "sentinel": -1, "twists": ["quotes"]},
     [(["([)]"], -1), (['(")")'], 1), (["{(}"], -1)]),
    ("bracket_depth",
     {"entry": "f", "pairs": [["(", ")"], ["<", ">"]], "sentinel": None, "twists": ["escape", "loose_types"]},
     [(["(<)>"], 2), (["\\(("], None)]),
    ("chunk_list", {"entry": "f", "last": "pad", "fill": 0, "step": 2, "twists": ["last_rule", "stride"]},
     [([[1, 2, 3, 4, 5], 3], [[1, 2, 3], [3, 4, 5], [5, 0, 0]])]),
    ("chunk_list", {"entry": "f", "last": "drop", "twists": ["invalid_size", "last_rule"]},
     [([[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4]]), ([[1], 0], ValueError)]),
    ("dedupe_keep", {"entry": "f", "twists": ["keep_last", "normalize"]}, [([["A", "b", " a", "B"]], [" a", "B"])]),
    ("dedupe_keep", {"entry": "f", "twists": ["adjacent_only", "keep_last", "skip_blank"]},
     [([["x", "", "x", "y", " ", "y", "x"]], ["x", "y", "x"])]),
    ("caesar_rotate", {"entry": "f", "twists": ["digits"]}, [(["Az9!", 1], "Ba0!"), (["é", 5], "é")]),
    ("caesar_rotate", {"entry": "f", "twists": ["alternate", "progressive"]}, [(["aaa", 1], "byd")]),
    ("flatten_nested", {"entry": "f", "depth": 1, "twists": ["max_depth", "skip_none"]},
     [([[None, [1, None, [2, None]], 3]], [1, [2, None], 3])]),
    ("flatten_nested", {"entry": "f", "twists": ["empty_zero"]}, [([[[], [[]], "ab", None]], [0, 0, "ab", None])]),
    ("parse_pairs", {"entry": "f", "ps": ";", "kv": "=", "twists": ["first_wins", "typed"]},
     [(["a=1;a=2;b=-07;c=+3"], {"a": 1, "b": -7, "c": "+3"}), ([""], {})]),
    ("parse_pairs", {"entry": "f", "ps": "&", "kv": ":", "twists": ["malformed", "strip"]},
     [([" a : x:y &&b& :z&c:"], {"a": "x:y", "c": ""})]),
    ("ledger_balance",
     {"entry": "f", "dep": "in", "wd": "out", "start": 10, "limit": 0, "fee": 2,
      "twists": ["fee", "overdraft", "report_applied"]},
     [([[["out", 8], ["out", 1], ["in", 5]]], [5, 2])]),
    ("ledger_balance", {"entry": "f", "dep": "add", "wd": "take", "start": 0, "twists": ["ignore_bad"]},
     [([[["add", 5], ["take", 0], ["bonus", 3], ["take", 7]]], -2)]),
    ("version_compare", {"entry": "f", "out": [-1, 0, 1], "twists": ["prerelease", "v_prefix"]},
     [(["v1.2-beta", "1.2.0"], -1), (["1.2-b", "V1.2-a"], 1)]),
    ("version_compare", {"entry": "f", "out": ["older", "same", "newer"], "twists": ["shorter_rule"]},
     [(["1.2", "1.2.0"], "older"), (["1.10", "1.9"], "newer")]),
    ("rank_ties", {"entry": "f", "tie": "competition", "twists": ["ascending"]},
     [([[3, 1, 3, 2]], [3, 1, 3, 2]), ([[5, 5, 1]], [2, 2, 1])]),
    ("rank_ties", {"entry": "f", "tie": "ordinal", "top": 2, "twists": ["none_entries", "top_n"]},
     [([[5, None, 7, 5]], [2, None, 1, 0])]),
    ("word_wrap", {"entry": "f", "twists": ["split_long"]}, [(["abcdefg hi", 3], ["abc", "def", "g", "hi"])]),
    ("word_wrap", {"entry": "f", "max_lines": 3, "twists": ["max_lines", "paragraphs"]},
     [(["ab cd\n\nef gh", 5], ["ab cd", "", "ef gh"]), (["a b c d", 1], ["a", "b", "c"])]),
    ("histogram_bins", {"entry": "f", "start": 0, "width": 5, "bins": 2, "twists": ["closed_outer"]},
     [([[0, 4, 5, 9, 10, 11, -1]], [2, 3])]),
    ("histogram_bins", {"entry": "f", "start": -4, "width": 2, "bins": 2, "twists": ["overflow", "right_closed"]},
     [([[-4, -3, -2, -1, 0, 1]], [1, 2, 2, 1])]),
    ("grid_regions", {"entry": "f", "land": "#", "twists": ["diagonal"]}, [([["#.", ".#"]], 1)]),
    ("grid_regions", {"entry": "f", "land": "@", "min_size": 2, "twists": ["min_size", "wrap_columns"]},
     [([["@..@", ".@.."]], 1)]),
    ("case_convert", {"entry": "f", "style": "snake", "twists": ["acronyms"]},
     [(["parseHTTPResponse"], "parse_http_response"), (["item2Go"], "item2_go")]),
    ("case_convert", {"entry": "f", "style": "camel", "twists": ["digit_words", "messy_separators"]},
     [(["__user--id2x_"], "userId2X")]),
]


def _grade_all(rows: list[dict], codes: list[str]) -> list[dict]:
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(check.run_tests, rows, codes))


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = items.build_items()

    def test_deterministic(self):
        again = items.build_items(n_per_family=5)
        first = [i for i in self.items if int(i["id"].rsplit("_", 1)[1]) < 5]
        self.assertEqual(json.dumps(first), json.dumps(again))
        self.assertEqual(len({i["prompt"] for i in self.items}), len(self.items))

    def test_families_counts_and_tests(self):
        train = {i["family"] for i in self.items if i["split"] == "train"}
        heldout = {i["family"] for i in self.items if i["split"] == "heldout"}
        self.assertGreaterEqual(len(train), 12)
        self.assertGreaterEqual(len(heldout), 6)
        self.assertFalse(train & heldout)
        self.assertEqual(Counter(i["split"] for i in self.items), {"train": 600, "heldout": 300})
        for item in self.items:
            self.assertTrue(items.MIN_HIDDEN <= len(item["tests"]) <= items.MAX_HIDDEN, item["id"])
            self.assertIn(f"def {item['entry_point']}(", item["solution"])
            self.assertTrue(item["pitfall"])

    def test_no_heldout_prompt_shares_an_8_word_shingle_with_training(self):
        train_grams = set().union(*(word_ngrams(i["prompt"], 8) for i in self.items if i["split"] == "train"))
        shared = {
            i["id"]: sorted(word_ngrams(i["prompt"], 8) & train_grams)[:2]
            for i in self.items
            if i["split"] == "heldout" and word_ngrams(i["prompt"], 8) & train_grams
        }
        self.assertEqual(shared, {})

    def test_every_gold_solution_passes_its_hidden_tests(self):
        results = _grade_all(self.items, [i["solution"] for i in self.items])
        self.assertEqual([i["id"] for i, r in zip(self.items, results, strict=False) if not r["passed_all"]], [])

    def test_naive_solution_fails_a_hidden_test_in_every_item(self):
        self.assertEqual(set(WRONG), {f.name for f in items.FAMILIES})
        codes = []
        for item in self.items:
            params = dict(item["params"])
            if item["family"] == "case_convert":
                params["join"] = CASE_JOIN[params["style"]]
            codes.append(WRONG[item["family"]].format(**params))
        results = _grade_all(self.items, codes)
        self.assertEqual([i["id"] for i, r in zip(self.items, results, strict=False) if r["passed_all"]], [])
        self.assertTrue(all(r["category"] in ("wrong_output", "exception") for r in results))

    def test_gold_matches_hand_computed_cases(self):
        self.assertEqual({fam for fam, _, _ in ANCHORS}, {f.name for f in items.FAMILIES})
        for fam, params, cases in ANCHORS:
            fn = items.load_function(items.FAMILY_BY_NAME[fam].gold(params), "f")
            for args, want in cases:
                with self.subTest(family=fam, args=args):
                    if want is ValueError:
                        with self.assertRaises(ValueError):
                            fn(*args)
                    else:
                        self.assertEqual(fn(*args), want)


ITEM = {
    "id": "t",
    "entry_point": "f",
    "tests": [{"args": [1], "expected": 2}, {"args": [2], "expected": 3}, {"args": [0], "raises": "ValueError"}],
}
GOOD = "def f(x):\n    if x == 0:\n        raise ValueError('zero')\n    print('noise')\n    return x + 1\n"


class CheckerTest(unittest.TestCase):
    def test_extract_code(self):
        text = "Here.\n```python\ndef f(x):\n    return x\n```\nUsage:\n```python\nprint(f(1))\n```"
        self.assertEqual(check.extract_code(text, "f"), "def f(x):\n    return x\n")
        self.assertEqual(check.extract_code(text), "print(f(1))\n")
        self.assertIsNone(check.extract_code("def f(x): return x"))
        self.assertIsNone(check.extract_code("```bash\nls\n```"))
        self.assertIsNone(check.extract_code("```python\ndef f(x):\n    return x"))

    def test_pass_and_expected_exception(self):
        r = check.run_tests(ITEM, GOOD)
        self.assertEqual((r["passed_all"], r["n_passed"], r["n_tests"], r["category"]), (True, 3, 3, None))

    def test_categories(self):
        cases = {
            "no_code": (None, 0),
            "syntax_error": ("def f(x)\n    return x\n", 0),
            "exception": ("def f(x):\n    return 1 / 0\n", 0),
            "wrong_output": ("def f(x):\n    if x == 0:\n        raise ValueError\n    return x\n", 1),
        }
        for category, (code, n_passed) in cases.items():
            with self.subTest(category=category):
                r = check.run_tests(ITEM, code)
                self.assertEqual((r["passed_all"], r["category"], r["n_passed"]), (False, category, n_passed))
        top_level_return = check.run_tests(ITEM, "return 1\n")
        self.assertEqual(top_level_return["category"], "syntax_error")
        self.assertIn("line 1", top_level_return["first_failure"]["error"])

    def test_failure_details(self):
        wrong = check.run_tests(ITEM, "def f(x):\n    return x\n")["first_failure"]
        self.assertEqual((wrong["index"], wrong["call"], wrong["expected"], wrong["got"]), (0, "f(1)", "2", "1"))
        raised = check.run_tests(ITEM, "def f(x):\n    return 1 / 0\n")["first_failure"]
        self.assertTrue(raised["error"].startswith("ZeroDivisionError"))
        missing = check.run_tests(ITEM, "def g(x):\n    return x\n")
        self.assertEqual((missing["category"], missing["first_failure"]["stage"]), ("exception", "load"))
        load = check.run_tests(ITEM, "import no_such_module_xyz\n")
        self.assertIn("ModuleNotFoundError", load["first_failure"]["error"])
        wrong_exc = check.run_tests(ITEM, "def f(x):\n    if x == 0:\n        raise KeyError\n    return x + 1\n")
        self.assertEqual((wrong_exc["category"], wrong_exc["first_failure"]["index"]), ("exception", 2))

    def test_timeout_keeps_earlier_passes(self):
        code = "def f(x):\n    while x == 2:\n        pass\n    return x + 1\n"
        r = check.run_tests(ITEM, code, timeout_s=1.5)
        self.assertEqual((r["category"], r["n_passed"], r["first_failure"]["index"]), ("timeout", 1, 1))

    def test_value_comparison(self):
        item = {"id": "t", "entry_point": "f", "tests": [{"args": [], "expected": [1, [2.0, "a"]]}]}
        self.assertTrue(check.run_tests(item, "def f():\n    return (1, (2, 'a'))\n")["passed_all"])
        flag = {"id": "t", "entry_point": "f", "tests": [{"args": [], "expected": 1}]}
        self.assertFalse(check.run_tests(flag, "def f():\n    return True\n")["passed_all"])
        unsafe = check.run_tests(flag, "def f():\n    return {1}\n")
        self.assertEqual((unsafe["category"], unsafe["first_failure"]["got"]), ("wrong_output", "{1}"))


class HintTest(unittest.TestCase):
    def test_hint_has_five_parts(self):
        item = items.build_item(items.FAMILY_BY_NAME["interval_merge"], 4)
        completion = "Sure.\n```python\n" + WRONG["interval_merge"].format(**item["params"]) + "```"
        result = check.run_tests(item, check.extract_code(completion, item["entry_point"]))
        hint = hints.build_hint(item, completion, result, (3, 8))
        lines = hint.split("\n")
        self.assertEqual(lines[0], "Base model failure mode: wrong_output (base pass rate: 3/8).")
        self.assertTrue(lines[1].startswith("Hidden-test diagnosis: passes "))
        self.assertIn(result["first_failure"]["call"], lines[1])
        self.assertIn(f"expected {result['first_failure']['expected']}, got ", lines[1])
        self.assertTrue(lines[2].startswith(f"Base model failed code: def {item['entry_point']}(spans): out = []"))
        self.assertLessEqual(len(lines[2]), len("Base model failed code: ") + 360)
        self.assertEqual(lines[3], f"Family pitfall rule: {item['pitfall']}")
        self.assertEqual("\n".join(lines[4:]), f"Verified gold Python:\n{item['solution']}")

    def test_hint_without_code(self):
        item = items.build_item(items.FAMILY_BY_NAME["rle_encode"], 0)
        hint = hints.build_hint(item, "I think the answer is", check.run_tests(item, None), (0, 8))
        self.assertIn("no_code (base pass rate: 0/8)", hint)
        self.assertIn("Base model failed code: no ```python block extracted.", hint)
        with self.assertRaises(ValueError):
            hints.build_hint(item, "", {"passed_all": True}, (8, 8))


def _result(passed: bool, category: str | None) -> dict:
    failure = None
    if not passed:
        failure = {"stage": "test", "index": 0, "call": "f(1)", "expected": "2", "got": "1", "error": None}
    return {"passed_all": passed, "n_passed": 3 if passed else 1, "n_tests": 3, "category": category,
            "first_failure": failure}


class RowBuilderTest(unittest.TestCase):
    def test_build_all(self):
        train = items.build_items("train")
        categories = list(build_rows.FAILURE_PRIORITY)
        rollouts = []
        for k, item in enumerate(train):
            n_pass = k % 9
            results = [_result(True, None)] * n_pass
            results += [_result(False, categories[(k + j) % len(categories)]) for j in range(8 - n_pass)]
            rollouts.append(
                {"id": item["id"], "family": item["family"],
                 "completions": [{"text": f"```python\ndef x{j}():\n    pass\n```", "finish_reason": "stop"}
                                 for j in range(8)],
                 "results": results}
            )
        answers = [
            {"id": f"mbpp_{i}", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"Task {i}"}],
             "answer_text": f"Here.\n```python\ndef t{i}():\n    return {i}\n```",
             "finish_reason": "length" if i % 10 == 0 else "stop"}
            for i in range(240)
        ]
        answers[1]["answer_text"] = "no code here"
        answers[2]["id"] = "mbpp_889"
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            items.write_jsonl(data / "train_items.jsonl", train)
            items.write_jsonl(data / "rollouts.jsonl", rollouts)
            items.write_jsonl(data / "rehearsal_answers.jsonl", answers)
            (data / "rehearsal_meta.json").write_text(json.dumps({"repo": "google-research-datasets/mbpp"}))
            summary = build_rows.build_all(data)
            read = {
                name: [json.loads(line) for line in (data / name).read_text().splitlines()]
                for name in summary["sha256"]
            }
            for name, digest in summary["sha256"].items():
                self.assertEqual(hashlib.sha256((data / name).read_bytes()).hexdigest(), digest)

        dropped = sum(1 for k in range(len(train)) if k % 9 == 8)
        hint_rows = read["diag_python.jsonl"]
        self.assertEqual(len(hint_rows), len(train) - dropped)
        self.assertEqual(summary["dropped_solved_8_of_8"], dropped)
        solved = {train[k]["id"] for k in range(len(train)) if k % 9 == 8}
        self.assertFalse(solved & {r["id"] for r in hint_rows})

        n_reh = round(len(hint_rows) * 0.2546 / 0.7454)
        mixed = read["diag_python_rehearse.jsonl"]
        self.assertEqual(mixed[: len(hint_rows)], hint_rows)
        self.assertEqual(len(mixed) - len(hint_rows), n_reh)
        self.assertAlmostEqual((len(mixed) - len(hint_rows)) / len(mixed), 0.2546, places=3)
        rehearsal = mixed[len(hint_rows):]
        usable = [a["id"] for a in answers if a["finish_reason"] == "stop" and a["id"] not in ("mbpp_1", "mbpp_889")]
        self.assertEqual([r["id"] for r in rehearsal], usable[:n_reh])
        self.assertTrue(all(r["privileged_solution"] == "" and r["answer"].startswith("def t") for r in rehearsal))
        mean_conf = round(sum(r["confidence"] for r in hint_rows) / len(hint_rows), 4)
        self.assertTrue(all(r["confidence"] == mean_conf for r in rehearsal))

        for row in mixed:
            self.assertEqual(list(row), SQL_ROW_KEYS)
            self.assertEqual([m["role"] for m in row["messages"]], ["system", "user", "assistant"])
            self.assertEqual(row["messages"][0]["content"], items.SYSTEM_PROMPT)
        for row in hint_rows:
            self.assertTrue(row["privileged_solution"].startswith("Base model failure mode: "))
            self.assertEqual(row["confidence"], round(max(0.15, 1 - row["pass_rate_base"]), 4))
            self.assertEqual(row["messages"][2]["content"], f"```python\n{row['answer']}\n```")
        # The hint comes from the most informative failed rollout.
        by_id = {r["id"]: r for r in rollouts}
        for row in hint_rows:
            cats = [x["category"] for x in by_id[row["id"]]["results"] if not x["passed_all"]]
            want = min(cats, key=build_rows.FAILURE_PRIORITY.__getitem__)
            self.assertEqual(row["diagnosis_category"], want)

        nohint = read["diag_python_rehearse_nohint.jsonl"]
        self.assertEqual(len(nohint), len(mixed))
        for a, b in zip(mixed, nohint, strict=False):
            self.assertEqual(b["privileged_solution"], "")
            self.assertEqual({**a, "privileged_solution": ""}, b)
        self.assertEqual(read["heldout.jsonl"], json.loads(json.dumps(items.build_items("heldout"))))
        self.assertEqual(summary["rehearsal_source"]["repo"], "google-research-datasets/mbpp")


if __name__ == "__main__":
    unittest.main()
