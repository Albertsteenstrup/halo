"""CPU tests for the math eval entry of experiment 051: the request it sends, the records and summary it writes, and
the paired test of rule M3. The server is a stub on the loopback address."""

from __future__ import annotations

import contextlib
import io
import json
import statistics
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from competition_ft.generality.math import eval_public, items, math500, public_items

HALF = public_items.eval_row(
    {
        "id": "math500_algebra_1",
        "source": "math500",
        "subject": "algebra",
        "level": 2,
        "problem": "What is $1 - \\frac12$?",
        "solution": "It is $\\boxed{\\frac{1}{2}}$.",
        "answer": "\\frac{1}{2}",
    }
)
EAST = public_items.eval_row(
    {
        "id": "math500_prealgebra_2",
        "source": "math500",
        "subject": "prealgebra",
        "level": 5,
        "problem": "Which way does the sun rise?",
        "solution": "It rises in the $\\boxed{\\text{east}}$.",
        "answer": "\\text{east}",
    }
)
NUMBER_ROW = math500.math500_rows(
    [
        {
            "problem": "What is $2+3$?",
            "solution": "$2+3=\\boxed{5}$",
            "answer": "5",
            "subject": "Prealgebra",
            "level": 1,
            "unique_id": "test/prealgebra/7.json",
        }
    ]
)[0]
# Seed 42 answers both items right, seed 123 only the first, seed 456 neither (the second reply is cut off).
REPLIES = {
    (42, HALF["id"]): ("Half of one.\n<answer>0.5</answer>", "stop"),
    (42, EAST["id"]): ("<answer>East</answer>", "stop"),
    (123, HALF["id"]): ("<answer>$\\frac{2}{4}$</answer>", "stop"),
    (123, EAST["id"]): ("<answer>west</answer>", "stop"),
    (456, HALF["id"]): ("<answer>2</answer>", "stop"),
    (456, EAST["id"]): ("The sun rises in the", "length"),
}


def _fake_complete(messages, seed):
    item = HALF if messages[-1]["content"] == HALF["problem"] else EAST
    text, finish_reason = REPLIES[(seed, item["id"])]
    return {"text": text, "finish_reason": finish_reason}


def _records(correct_by_seed: dict[int, list[bool]]) -> list[dict]:
    return [
        {"id": f"item{index}", "seed": seed, "correct": correct}
        for seed, flags in correct_by_seed.items()
        for index, correct in enumerate(flags)
    ]


class EvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = eval_public.evaluate([HALF, EAST], _fake_complete)

    def test_one_record_per_seed_and_item_with_the_binary_score_and_category(self):
        self.assertEqual(
            [(r["seed"], r["id"], r["correct"], r["category"]) for r in self.records],
            [
                (42, HALF["id"], True, "correct"),
                (42, EAST["id"], True, "correct"),
                (123, HALF["id"], True, "correct"),
                (123, EAST["id"], False, "wrong_value"),
                (456, HALF["id"], False, "wrong_value"),
                (456, EAST["id"], False, "no_answer"),
            ],
        )
        self.assertEqual(
            list(self.records[0]),
            ["id", "seed", "subject", "level", "correct", "category", "finish_reason", "answer", "text"],
        )
        self.assertEqual((self.records[0]["subject"], self.records[0]["level"]), ("algebra", 2))
        self.assertEqual(self.records[-1]["finish_reason"], "length")

    def test_summary_has_the_mean_and_sd_over_eval_seeds(self):
        summary = eval_public.summarize(self.records)
        self.assertEqual(summary["items"], 2)
        self.assertEqual(
            {seed: s["accuracy"] for seed, s in summary["per_seed"].items()}, {"42": 1.0, "123": 0.5, "456": 0.0}
        )
        self.assertEqual(summary["accuracy_mean"], 0.5)
        self.assertEqual(summary["accuracy_sd"], round(statistics.stdev([1.0, 0.5, 0.0]), 4))
        self.assertEqual(summary["per_seed"]["456"], {"n": 2, "accuracy": 0.0, "no_answer": 1, "truncated": 1})
        self.assertEqual(summary["categories"], {"correct": 3, "wrong_value": 2, "no_answer": 1})
        self.assertEqual(summary["by_subject"], {"algebra": 0.6667, "prealgebra": 0.3333})
        self.assertEqual(summary["by_level"], {"2": 0.6667, "5": 0.3333})

    def test_one_seed_has_no_sd(self):
        summary = eval_public.summarize([r for r in self.records if r["seed"] == 42])
        self.assertEqual((summary["accuracy_mean"], summary["accuracy_sd"]), (1.0, None))

    def test_a_number_row_is_scored_by_the_numeric_checker_and_an_item_by_check_math(self):
        self.assertEqual(NUMBER_ROW["decimals"], 0)
        completion = "<answer>5 or 7</answer>"
        self.assertTrue(eval_public.score_item(NUMBER_ROW, completion)["correct"])
        item = {**HALF, "answer": "5"}
        self.assertEqual(eval_public.score_item(item, completion), {"correct": False, "category": "wrong_value"})
        records = eval_public.evaluate(
            [NUMBER_ROW], lambda messages, seed: {"text": completion, "finish_reason": "stop"}
        )
        self.assertEqual({(r["subject"], r["level"], r["correct"]) for r in records}, {("prealgebra", "level1", True)})


class PairedTests(unittest.TestCase):
    def test_mcnemar_exact_values(self):
        self.assertEqual(eval_public.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(eval_public.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(eval_public.mcnemar_exact(0, 5), 2 / 32)
        self.assertEqual(eval_public.mcnemar_exact(9, 1), 22 / 1024)
        self.assertEqual(eval_public.mcnemar_exact(1, 9), eval_public.mcnemar_exact(9, 1))

    def test_paired_test_counts_pairs_and_items(self):
        base = _records({42: [1, 0, 0, 0, 1], 123: [1, 0, 0, 0, 1], 456: [1, 0, 0, 1, 0]})
        model = _records({42: [1, 1, 1, 0, 0], 123: [1, 1, 0, 1, 1], 456: [1, 1, 1, 1, 0]})
        result = eval_public.paired_test(base, model)
        self.assertEqual((result["items"], result["seeds"]), (5, [42, 123, 456]))
        self.assertEqual((result["accuracy_base"], result["accuracy_model"]), (0.4, 0.7333))
        self.assertEqual(result["diff_pp"], 33.33)
        self.assertEqual(
            result["pairs"],
            {"only_base_correct": 1, "only_model_correct": 6, "mcnemar_exact_p": eval_public.mcnemar_exact(1, 6)},
        )
        # item1, item2 and item3 are right on more seeds for the model, item4 for the base run.
        self.assertEqual(
            result["items_by_seeds_correct"],
            {"base_better": 1, "model_better": 3, "mcnemar_exact_p": eval_public.mcnemar_exact(1, 3)},
        )

    def test_runs_with_other_items_or_seeds_are_refused(self):
        base = _records({42: [1, 0], 123: [1, 0]})
        with self.assertRaisesRegex(ValueError, "differ in 4"):
            eval_public.paired_test(base, _records({42: [1, 0], 456: [1, 0]}))


class _Stub(BaseHTTPRequestHandler):
    payloads: list[dict] = []

    def do_POST(self):  # noqa: N802  # the name http.server calls
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).payloads.append({"path": self.path, **payload})
        text, finish_reason = _fake_complete(payload["messages"], payload["seed"]).values()
        body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": finish_reason}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class MainTests(unittest.TestCase):
    def test_eval_run_asks_the_server_as_the_rule_says_and_compare_reads_the_outputs(self):
        _Stub.payloads = []
        server = HTTPServer(("127.0.0.1", 0), _Stub)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                items_path, out = Path(tmp) / "math500_all.jsonl", Path(tmp) / "runs" / "base.json"
                items_path.write_bytes(public_items.jsonl_bytes([HALF, EAST]))
                arguments = ["--base-url", f"http://127.0.0.1:{server.server_port}/v1/", "--model", "adapter"]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        eval_public.main([*arguments, "--items", str(items_path), "--output", str(out)]), 0
                    )
                result = json.loads(out.read_text(encoding="utf-8"))
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    self.assertEqual(eval_public.main(["--compare", str(out), str(out)]), 0)
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(len(_Stub.payloads), 6)
        self.assertEqual({p["path"] for p in _Stub.payloads}, {"/v1/chat/completions"})
        self.assertEqual({p["seed"] for p in _Stub.payloads}, {42, 123, 456})
        for payload in _Stub.payloads:
            self.assertEqual(
                {k: payload[k] for k in ("model", "n", "temperature", "top_p", "max_tokens")},
                {"model": "adapter", "n": 1, "temperature": 0.2, "top_p": 1.0, "max_tokens": 2048},
            )
            self.assertEqual(payload["messages"][0], {"role": "system", "content": items.SYSTEM_PROMPT})
        self.assertEqual(
            {k: result[k] for k in ("model", "items_file", "seeds", "temperature", "max_tokens")},
            {
                "model": "adapter",
                "items_file": "math500_all.jsonl",
                "seeds": [42, 123, 456],
                "temperature": 0.2,
                "max_tokens": 2048,
            },
        )
        self.assertEqual(result["summary"], eval_public.summarize(result["records"]))
        self.assertEqual(result["summary"]["accuracy_mean"], 0.5)
        compared = json.loads(printed.getvalue())
        self.assertEqual((compared["diff_pp"], compared["pairs"]["mcnemar_exact_p"]), (0.0, 1.0))

    def test_an_eval_run_without_its_arguments_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            eval_public.main(["--base-url", "http://127.0.0.1:1/v1"])


if __name__ == "__main__":
    unittest.main()
