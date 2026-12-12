"""CPU tests for step 1 of experiment 051: the sampling request, the stop rule, both domains' episodes and scores,
and the files a run leaves. No server and no model: the HTTP call is replaced."""

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from competition_ft import eval_vllm
from competition_ft.sql_env import SYSTEM_PROMPT_INTERACTIVE
from competition_ft.uncloc import artifacts, traces
from competition_ft.uncloc.domains import DOMAINS, HINT_TEMPLATE, Domain

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "competition_ft" / "configs" / "diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml"
GOLD_SQL = "SELECT COUNT(*) AS n FROM t WHERE v > 1"
RIGHT = f"<final_sql>{GOLD_SQL}</final_sql>"
PRIMARY_ONLY = "<final_sql>SELECT 2 AS n</final_sql>"
WRONG = "<final_sql>SELECT COUNT(*) AS n FROM t</final_sql>"


def sql_item(item_id: str) -> dict:
    """A task in the format of train.jsonl; the primary database holds 2 rows with v > 1 and the shadow one 3."""
    return {
        "id": item_id,
        "domain": "toy",
        "difficulty": "moderate",
        "category": "count",
        "ddl": "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER);",
        "primary_inserts": "INSERT INTO t VALUES (1, 1); INSERT INTO t VALUES (2, 2); INSERT INTO t VALUES (3, 3);",
        "shadow_inserts": "INSERT INTO t VALUES (1, 5); INSERT INTO t VALUES (2, 6); INSERT INTO t VALUES (3, 7);",
        "gold_sql": GOLD_SQL,
        "order_sensitive": False,
        "prompt": [{"role": "system", "content": "single"}, {"role": "user", "content": f"Count rows of {item_id}."}],
    }


def sql_row(item_id: str, hint: str = "Count only v > 1.") -> dict:
    return {
        "id": item_id,
        "domain": "toy",
        "messages": [
            {"role": "system", "content": "single"},
            {"role": "user", "content": f"Count rows of {item_id}."},
            {"role": "assistant", "content": RIGHT},
        ],
        "answer": GOLD_SQL,
        "privileged_solution": hint,
        "confidence": 0.5,
    }


def reply(text: str) -> dict:
    return {"text": text, "token_ids": [7, 2], "logprobs": [-0.1, -0.2], "finish_reason": "stop", "prompt_tokens": 9}


def scripted_chat(texts: list[str]):
    """A `Chat` that answers with `texts` in order and records each call."""
    calls: list[tuple[list[dict[str, str]], int]] = []

    def chat(messages, seed):
        calls.append(([dict(message) for message in messages], seed))
        return reply(texts[len(calls) - 1])

    return chat, calls


class ScoredDomain(Domain):
    """Episodes whose scores come from a list, to drive the stop rule."""

    name = "scored"
    max_tokens = 8

    def __init__(self, scores: list[float]) -> None:
        self.scores = list(scores)
        self.seeds: list[int] = []

    def run_episode(self, row, seed, chat):
        self.seeds.append(seed)
        return {"messages": [], "turns": [], "score": self.scores[len(self.seeds) - 1], "grade": {}}


class SampledTokensTest(unittest.TestCase):
    def test_reads_ids_and_logprobs(self):
        choice = {
            "logprobs": {
                "content": [{"token": "token_id:17", "logprob": -0.25}, {"token": "token_id:2", "logprob": -1.5}]
            }
        }
        self.assertEqual(traces.sampled_tokens(choice), ([17, 2], [-0.25, -1.5]))

    def test_raises_without_logprobs(self):
        with self.assertRaisesRegex(RuntimeError, "no sampled token ids"):
            traces.sampled_tokens({"logprobs": None})

    def test_raises_when_tokens_are_text(self):
        with self.assertRaisesRegex(RuntimeError, "no sampled token ids"):
            traces.sampled_tokens({"logprobs": {"content": [{"token": "SELECT", "logprob": -0.1}]}})


class ServerChatTest(unittest.TestCase):
    def test_request_has_no_truncation_and_reply_keeps_the_sampled_tokens(self):
        response = {
            "choices": [
                {
                    "message": {"content": "hello"},
                    "finish_reason": "length",
                    "logprobs": {"content": [{"token": "token_id:5", "logprob": -0.123456}]},
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1},
        }
        with mock.patch.object(eval_vllm, "_http_json", return_value=response) as http:
            chat = traces.server_chat("http://127.0.0.1:8000/v1", "m", 1.0, 1024, timeout=5.0, retries=0)
            result = chat([{"role": "user", "content": "q"}], 99)
        url = http.call_args.args[0]
        payload = http.call_args.kwargs["payload"]
        self.assertEqual(url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual((payload["temperature"], payload["max_tokens"], payload["seed"]), (1.0, 1024, 99))
        self.assertTrue(payload["logprobs"] and payload["return_tokens_as_token_ids"])
        self.assertFalse({"top_p", "top_k", "min_p"} & set(payload))
        self.assertEqual(
            result,
            {"text": "hello", "token_ids": [5], "logprobs": [-0.1235], "finish_reason": "length", "prompt_tokens": 12,
             "request_seed": 99},
        )  # fmt: skip

    def test_the_two_temperature_sets_use_different_seeds(self):
        self.assertEqual(traces.default_seed(1.0), 52000)
        self.assertEqual(traces.default_seed(0.2), 51200)


class StopRuleTest(unittest.TestCase):
    def draw(self, scores):
        domain = ScoredDomain(scores)
        episodes = traces.draw_episodes(domain, {"id": "q"}, 100, chat=None)
        return domain, episodes

    def test_three_correct_episodes_end_the_question(self):
        domain, episodes = self.draw([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual([episode["sample"] for episode in episodes], [0, 1, 2])
        self.assertEqual(domain.seeds, [100, 101, 102])

    def test_one_wrong_episode_among_the_first_three_draws_six(self):
        for scores in ([1.0, 0.0, 1.0, 1.0, 1.0, 1.0], [0.0] * 6, [1.0, 1.0, 0.5, 1.0, 1.0, 1.0]):
            domain, episodes = self.draw(scores)
            self.assertEqual([episode["score"] for episode in episodes], scores)
            self.assertEqual(domain.seeds, [100, 101, 102, 103, 104, 105])


class SqlEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.row = {**sql_row("q1"), "item": sql_item("q1")}
        self.domain = DOMAINS["sql"]

    def test_probe_then_right_answer_scores_one(self):
        chat, calls = scripted_chat(["<probe_sql>SELECT v FROM t</probe_sql>", RIGHT])
        episode = self.domain.run_episode(self.row, 7, chat)
        self.assertEqual(episode["score"], 1.0)
        self.assertEqual(
            [m["role"] for m in episode["messages"]], ["system", "user", "assistant", "user", "assistant"]
        )
        self.assertEqual([turn["message_index"] for turn in episode["turns"]], [2, 4])
        self.assertIn("Turns remaining: 3.", episode["messages"][3]["content"])
        self.assertEqual(episode["turns"][1]["text"], RIGHT)
        self.assertEqual(
            [seed for _, seed in calls], [eval_vllm.derive_request_seed(7, "q1", turn) for turn in (1, 2)]
        )

    def test_first_request_is_what_the_interactive_eval_sends(self):
        chat, calls = scripted_chat([RIGHT])
        self.domain.run_episode(self.row, 7, chat)
        self.assertEqual(calls[0][0], eval_vllm._build_initial_messages(self.row["item"], SYSTEM_PROMPT_INTERACTIVE))
        self.assertEqual(calls[0][0][0]["content"], self.row["item"]["prompt"][0]["content"])

    def test_an_answer_right_on_the_primary_database_only_scores_zero(self):
        chat, _ = scripted_chat([PRIMARY_ONLY])
        episode = self.domain.run_episode(self.row, 7, chat)
        self.assertTrue(episode["grade"]["primary_exact"])
        self.assertFalse(episode["grade"]["dual_exact"])
        self.assertEqual(episode["score"], 0.0)

    def test_wrong_rows_and_no_final_query_score_zero(self):
        for texts in ([WRONG], ["no query"] * 4):
            chat, calls = scripted_chat(texts)
            episode = self.domain.run_episode(self.row, 7, chat)
            self.assertEqual(episode["score"], 0.0)
            self.assertEqual(len(calls), len(texts))


class MathEpisodeTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "m1",
            "messages": [
                {"role": "system", "content": "solve"},
                {"role": "user", "content": "2 + 2?"},
                {"role": "assistant", "content": "target"},
            ],
            "reference": {"answer": "\\frac{8}{2}"},
        }

    def test_scores_one_only_for_the_reference_answer(self):
        replies = (
            ("so <answer>4</answer>", 1.0),
            ("<answer>\\frac{8}{2}</answer>", 1.0),
            ("<answer>5</answer>", 0.0),
            ("it is 4", 0.0),
        )
        for text, score in replies:
            chat, calls = scripted_chat([text])
            episode = DOMAINS["math"].run_episode(self.row, 3, chat)
            self.assertEqual(episode["score"], score, text)
            self.assertEqual([m["role"] for m in calls[0][0]], ["system", "user"])
            self.assertEqual(episode["messages"][-1], {"role": "assistant", "content": text})
            self.assertEqual(episode["turns"][0]["message_index"], 2)

    def test_math_has_no_default_rows_file(self):
        with self.assertRaisesRegex(ValueError, "--rows-file"):
            DOMAINS["math"].load_rows(Path("."))


class DomainRowsTest(unittest.TestCase):
    def test_hint_template_is_the_one_of_the_036_config(self):
        config = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(HINT_TEMPLATE, config["sdpg_hint_template"])
        self.assertEqual(DOMAINS["sql"].solution_field, config["privileged_solution_field"])
        self.assertEqual(DOMAINS["sql"].answer_field, config["sdpg_answer_field"])

    def test_sql_rows_get_their_item_and_rehearsal_rows_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            rows = [sql_row("q1"), sql_row("r1", hint="  ")]
            (data_dir / "diag_opsd_12dom_rehearse.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (data_dir / "train.jsonl").write_text(json.dumps(sql_item("q1")) + "\n")
            loaded = DOMAINS["sql"].load_rows(data_dir)
        self.assertEqual(loaded[0]["item"]["gold_sql"], GOLD_SQL)
        self.assertNotIn("item", loaded[1])
        self.assertEqual([DOMAINS["sql"].has_hint(row) for row in loaded], [True, False])


class ArtifactsTest(unittest.TestCase):
    def test_question_path_refuses_an_id_that_is_not_a_file_name(self):
        self.assertEqual(
            artifacts.question_path(Path("x"), "saas_billing-1.a", ".json"), Path("x/saas_billing-1.a.json")
        )
        with self.assertRaisesRegex(ValueError, "file name"):
            artifacts.question_path(Path("x"), "test/algebra/1", ".json")

    def test_a_failed_write_keeps_the_old_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "a.json"
            artifacts.write_json(path, {"v": 1})

            def broken(handle):
                handle.write(b"{")
                raise OSError("disk full")

            with self.assertRaises(OSError):
                artifacts.write_atomic(path, broken)
            self.assertEqual(json.loads(path.read_text()), {"v": 1})

    def test_progress_logs_at_most_once_per_interval_and_at_the_end(self):
        with self.assertLogs(artifacts.logger, level=logging.INFO) as logs:
            progress = artifacts.Progress("items", total=5, done=2, every=3600.0)
            progress.step()
            progress.step()
            progress.step()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("5 of 5 done", logs.output[0])


class RunTest(unittest.TestCase):
    """`main` against a replaced HTTP call: q2 answers wrong, the others right."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_dir = Path(self.tmp.name) / "data"
        self.data_dir.mkdir()
        ids = ["q1", "q2", "q3"]
        rows = [sql_row(i) for i in ids] + [sql_row("r1", hint="")]
        (self.data_dir / "diag_opsd_12dom_rehearse.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.data_dir / "train.jsonl").write_text("".join(json.dumps(sql_item(i)) + "\n" for i in ids))
        self.out = Path(self.tmp.name) / "out"
        self.requests = 0

    def http(self, url, payload=None, timeout=0.0, retries=0):
        self.requests += 1
        text = WRONG if "q2" in payload["messages"][1]["content"] else RIGHT
        return {
            "choices": [
                {
                    "message": {"content": text},
                    "finish_reason": "stop",
                    "logprobs": {"content": [{"token": "token_id:5", "logprob": -0.5}]},
                }
            ],
            "usage": {"prompt_tokens": 30},
        }

    def run_main(self, *extra):
        argv = ["--out", str(self.out), "--data-dir", str(self.data_dir), "--model", "m", "--workers", "2", *extra]
        with mock.patch.object(eval_vllm, "_http_json", side_effect=self.http):
            return traces.main(argv)

    def test_writes_one_file_per_question_and_resumes(self):
        self.assertEqual(self.run_main(), 0)
        folder = self.out / "traces" / "t1.0"
        files = {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")}
        self.assertEqual(sorted(files), ["q1", "q2", "q3"])
        self.assertEqual({name: record["n_drawn"] for name, record in files.items()}, {"q1": 3, "q2": 6, "q3": 3})
        self.assertEqual(self.requests, 12)
        episode = files["q2"]["episodes"][5]
        self.assertEqual((episode["sample"], episode["seed"], episode["score"]), (5, 52005, 0.0))
        self.assertEqual(episode["turns"][0]["token_ids"], [5])
        self.assertEqual(episode["messages"][-1], {"role": "assistant", "content": WRONG})
        summary = json.loads((self.out / "traces" / "t1.0.summary.json").read_text())
        self.assertEqual(summary["questions_by_episodes_drawn"], {"3": 2, "6": 1})
        self.assertEqual((summary["episodes"], summary["correct_episodes"]), (12, 6))

        self.assertEqual(self.run_main(), 0)
        self.assertEqual(self.requests, 12)

    def test_limit_and_temperature_pick_the_questions_and_the_folder(self):
        self.assertEqual(self.run_main("--limit", "1", "--temperature", "0.2"), 0)
        self.assertEqual([p.name for p in (self.out / "traces" / "t0.2").glob("*.json")], ["q1.json"])
        self.assertEqual(
            json.loads((self.out / "traces" / "t0.2" / "q1.json").read_text())["episodes"][0]["seed"], 51200
        )

    def test_a_failed_question_is_left_for_the_next_run(self):
        def flaky(url, payload=None, timeout=0.0, retries=0):
            if "q3" in payload["messages"][1]["content"]:
                raise RuntimeError("HTTP 500 from endpoint")
            return self.http(url, payload)

        argv = ["--out", str(self.out), "--data-dir", str(self.data_dir), "--model", "m", "--workers", "1"]
        with mock.patch.object(eval_vllm, "_http_json", side_effect=flaky):
            self.assertEqual(traces.main(argv), 1)
        self.assertEqual(sorted(p.stem for p in (self.out / "traces" / "t1.0").glob("*.json")), ["q1", "q2"])
        self.assertEqual(self.run_main(), 0)
        self.assertEqual(sorted(p.stem for p in (self.out / "traces" / "t1.0").glob("*.json")), ["q1", "q2", "q3"])


if __name__ == "__main__":
    unittest.main()
