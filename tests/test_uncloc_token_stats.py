"""CPU tests for step 2 of experiment 051 on a random 2-layer model built here: the per-token measures, the cheap
epistemic value against a real gradient, the hint teacher's prompt, the checks against the server and the profile."""

import json
import string
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from tokenizers import Tokenizer, models
from transformers import (
    CONFIG_MAPPING,
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralVisionConfig,
    PreTrainedTokenizerFast,
)

from competition_ft.uncloc import profiles, token_stats
from competition_ft.uncloc.domains import DOMAINS
from halo.data.collators.self_distill import privileged_hint
from tests.test_uncloc_traces import sql_item, sql_row

SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "<pad>"]
# The hub template's layout for system, user and assistant turns; like it, it refuses an empty assistant turn.
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'system' %}[SYSTEM_PROMPT]{{ m['content'] }}[/SYSTEM_PROMPT]"
    "{% elif m['role'] == 'user' %}[INST]{{ m['content'] }}[/INST]"
    "{% elif m['content'] == '' %}{{ raise_exception('empty assistant turn') }}"
    "{% else %}{{ m['content'] }}{{ eos_token }}{% endif %}{% endfor %}"
)
SQL = DOMAINS["sql"]


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """One token per character, with the special tokens of the chat layout."""
    vocab = {token: index for index, token in enumerate(SPECIALS + sorted(string.printable))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.add_special_tokens(SPECIALS)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
        chat_template=CHAT_TEMPLATE,
    )  # fmt: skip


def tiny_model(vocab_size: int, seed: int = 0) -> Mistral3ForConditionalGeneration:
    """A random model with the layout of the real one: a Pixtral tower, a projector, a 2-layer text tower and an
    output matrix that is not tied to the input embedding."""
    torch.manual_seed(seed)
    text = CONFIG_MAPPING["ministral3"](
        vocab_size=vocab_size, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
    )  # fmt: skip
    vision = PixtralVisionConfig(
        hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
    )
    config = Mistral3Config(vision_config=vision, text_config=text, tie_word_embeddings=False)
    return Mistral3ForConditionalGeneration(config).eval().requires_grad_(False)


def served_turn(model, tokenizer, messages: list[dict], text: str) -> dict:
    """The reply record a server would return for `text` after `messages`, with the model's own log-probs."""
    prompt = token_stats.prompt_ids(tokenizer, messages)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    with torch.no_grad():
        logp, _ = token_stats.next_token_logprobs(model, prompt + ids[:-1], len(ids))
    return {
        "message_index": len(messages),
        "text": text,
        "token_ids": ids,
        "logprobs": logp[torch.arange(len(ids)), torch.tensor(ids)].tolist(),
        "finish_reason": "stop",
        "prompt_tokens": len(prompt),
    }


def served_episode(model, tokenizer, sample: int, score: float, texts: list[str], task: str = "count rows") -> dict:
    """An episode whose turns answer with `texts`, with an observation between two turns."""
    messages = [{"role": "system", "content": "be exact"}, {"role": "user", "content": task}]
    turns = []
    for index, text in enumerate(texts):
        turns.append(served_turn(model, tokenizer, messages, text))
        messages.append({"role": "assistant", "content": text})
        if index + 1 < len(texts):
            messages.append({"role": "user", "content": f"Observation {index}"})
    return {"sample": sample, "seed": sample, "score": score, "messages": messages, "turns": turns}


class ModelCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tiny_tokenizer()
        cls.model = tiny_model(len(cls.tokenizer))


class LogprobsTest(ModelCase):
    def test_logprobs_and_hidden_states_are_those_of_the_full_forward(self):
        ids = self.tokenizer("select 1 from t")["input_ids"]
        logp, hidden = token_stats.next_token_logprobs(self.model, ids, 4)
        logits = self.model(input_ids=torch.tensor([ids])).logits[0, -4:]
        torch.testing.assert_close(logp, logits.log_softmax(-1))
        torch.testing.assert_close(self.model.lm_head(hidden), logits)

    def test_measures_follow_their_definitions(self):
        torch.manual_seed(1)
        logp = torch.randn(5, 11).log_softmax(-1)
        tokens = torch.tensor([0, 3, 3, 10, 7])
        measures = token_stats.student_measures(logp, torch.ones(5, 4), tokens)
        p = logp.exp()
        for row in range(5):
            p_token = p[row, tokens[row]].item()
            self.assertAlmostEqual(
                measures["entropy"][row].item(), -sum(x * np.log(x) for x in p[row].tolist()), places=5
            )
            self.assertAlmostEqual(measures["p"][row].item(), p_token, places=6)
            self.assertAlmostEqual(measures["uc"][row].item(), p_token * (1 - p_token), places=6)
            order = sorted(range(11), key=lambda v: -p[row, v].item())
            self.assertEqual(measures["top_id"][row].tolist(), order[:2])
            self.assertAlmostEqual(measures["top_p"][row, 1].item(), p[row, order[1]].item(), places=6)

    def test_cheap_epistemic_is_the_squared_gradient_of_p_with_respect_to_the_output_matrix(self):
        self.assertIsNot(self.model.get_output_embeddings().weight, self.model.get_input_embeddings().weight)
        ids = self.tokenizer("select name from users")["input_ids"]
        logp, hidden = token_stats.next_token_logprobs(self.model, ids[:-1], 6)
        tokens = torch.tensor(ids[-6:])
        cheap = token_stats.cheap_epistemic(logp, hidden, tokens)
        weight = self.model.lm_head.weight
        weight.requires_grad_(True)
        self.addCleanup(weight.requires_grad_, False)
        for back in range(1, 7):
            prefix = ids[: len(ids) - back]
            p_token = self.model(input_ids=torch.tensor([prefix])).logits[0, -1].softmax(-1)[ids[len(ids) - back]]
            (grad,) = torch.autograd.grad(p_token, weight)
            self.assertAlmostEqual(cheap[-back].item() / grad.square().sum().item(), 1.0, places=3)

    def test_cheap_epistemic_keeps_its_digits_when_p_is_near_one(self):
        logits = torch.tensor([[14.0, 0.0, -1.0, 0.5]])
        p = logits.double().softmax(-1)[0]
        exact = p[0] ** 2 * ((1 - p[0]) ** 2 + (p[1:] ** 2).sum()) * 3.0
        cheap = token_stats.cheap_epistemic(logits.log_softmax(-1), torch.ones(1, 3), torch.tensor([0]))
        self.assertAlmostEqual(cheap.item() / exact.item(), 1.0, places=3)


class TeacherPromptTest(ModelCase):
    def setUp(self):
        self.row = sql_row("q1", hint="Count only v > 1.")
        self.history = [
            {"role": "system", "content": "be exact"},
            {"role": "user", "content": "count rows"},
            {"role": "assistant", "content": "probe"},
            {"role": "user", "content": "Observation 0"},
        ]

    def test_the_hint_ends_the_last_user_turn_and_nothing_else_changes(self):
        student = token_stats.prompt_ids(self.tokenizer, self.history)
        teacher = token_stats.prompt_ids(self.tokenizer, token_stats.teacher_messages(self.history, self.row, SQL))
        hint = SQL.hint_template.format(solution="Count only v > 1.")
        hint_ids = self.tokenizer(hint, add_special_tokens=False)["input_ids"]
        self.assertEqual(self.tokenizer.decode(student[-1:]), "[/INST]")
        self.assertEqual(teacher, student[:-1] + hint_ids + student[-1:])
        self.assertEqual(self.history[-1]["content"], "Observation 0")

    def test_a_blank_hint_leaves_the_prompt_as_it_is(self):
        for blank in ("", "  \n", None):
            row = {**self.row, "privileged_solution": blank}
            self.assertEqual(token_stats.teacher_messages(self.history, row, SQL), self.history)

    def test_has_hint_agrees_with_halo(self):
        for solution in ("", "  \n", None, "x", " x "):
            row = {"privileged_solution": solution}
            self.assertEqual(SQL.has_hint(row), privileged_hint(SQL.hint_template, solution=solution) is not None)


class CompletionIdsTest(unittest.TestCase):
    def test_a_stopped_turn_ends_on_the_stop_token(self):
        ids = token_stats.completion_ids
        self.assertEqual(ids({"token_ids": [5, 6], "finish_reason": "stop"}, 2), [5, 6, 2])
        self.assertEqual(ids({"token_ids": [5, 2], "finish_reason": "stop"}, 2), [5, 2])
        self.assertEqual(ids({"token_ids": [], "finish_reason": "stop"}, 2), [2])
        self.assertEqual(ids({"token_ids": [5, 6], "finish_reason": "length"}, 2), [5, 6])


class ScoreQuestionTest(ModelCase):
    def setUp(self):
        self.row = sql_row("q1", hint="Count only v > 1.")
        self.question = {
            "id": "q1",
            "domain": "toy",
            "episodes": [
                served_episode(self.model, self.tokenizer, 0, 1.0, ["probe a", "final b"]),
                served_episode(self.model, self.tokenizer, 1, 0.0, ["final c"]),
            ],
        }

    def score(self):
        return token_stats.score_question(self.model, self.tokenizer, self.question, self.row, SQL)

    def test_one_entry_per_sampled_token_in_order(self):
        arrays = self.score()
        lengths = [len(turn["token_ids"]) for episode in self.question["episodes"] for turn in episode["turns"]]
        self.assertEqual(lengths, [8, 8, 8])
        self.assertEqual(arrays["episode"].tolist(), [0] * 16 + [1] * 8)
        self.assertEqual(arrays["turn"].tolist(), [0] * 8 + [1] * 8 + [0] * 8)
        self.assertEqual(arrays["pos"].tolist(), list(range(8)) * 3)
        self.assertEqual(arrays["token"][-8:].tolist(), self.question["episodes"][1]["turns"][0]["token_ids"])
        self.assertEqual(arrays["scores"].tolist(), [1.0, 0.0])
        self.assertEqual((str(arrays["id"]), str(arrays["domain"])), ("q1", "toy"))
        self.assertEqual(arrays["top_p"].shape, (24, 2))
        self.assertTrue((arrays["top_p"][:, 0] >= arrays["top_p"][:, 1]).all())

    def test_checks_pass_for_a_turn_the_server_reported_faithfully(self):
        arrays = self.score()
        self.assertEqual(arrays["turn_tokens"].tolist(), [8, 8, 8])
        self.assertFalse(arrays["turn_prompt_bad"].any())
        self.assertFalse(arrays["turn_retok_bad"].any())
        self.assertFalse(arrays["turn_stop_added"].any())
        self.assertLess(arrays["turn_logprob_gap"].max(), 1e-5)

    def test_checks_flag_what_differs_from_the_server(self):
        first, second = self.question["episodes"][0]["turns"]
        first["prompt_tokens"] += 1
        second["token_ids"] = second["token_ids"][:-1]
        second["logprobs"] = [value - 0.5 for value in second["logprobs"][:-1]]
        third = self.question["episodes"][1]["turns"][0]
        third["token_ids"][0] = self.tokenizer("x", add_special_tokens=False)["input_ids"][0]
        arrays = self.score()
        self.assertEqual(arrays["turn_prompt_bad"].tolist(), [True, False, False])
        self.assertEqual(arrays["turn_stop_added"].tolist(), [False, True, False])
        self.assertEqual(arrays["turn_retok_bad"].tolist(), [False, False, True])
        self.assertAlmostEqual(arrays["turn_logprob_gap"][1].item(), 0.5, places=4)
        self.assertEqual(arrays["turn_tokens"].tolist(), [8, 8, 8])

    def test_an_empty_last_turn_does_not_read_back(self):
        episode = self.question["episodes"][1]
        episode["messages"][-1]["content"] = ""
        episode["turns"][0].update(text="", token_ids=[], logprobs=[])
        arrays = self.score()
        self.assertEqual(arrays["turn_tokens"].tolist(), [8, 8, 1])
        self.assertEqual(arrays["turn_retok_bad"].tolist(), [False, False, True])
        self.assertEqual(arrays["token"][-1], self.tokenizer.eos_token_id)

    def test_teacher_values_come_from_the_hinted_prompt(self):
        arrays = self.score()
        episode = self.question["episodes"][0]
        turn = episode["turns"][1]
        history = episode["messages"][: turn["message_index"]]
        hinted = token_stats.prompt_ids(self.tokenizer, token_stats.teacher_messages(history, self.row, SQL))
        ids = turn["token_ids"]
        with torch.no_grad():
            logp, _ = token_stats.next_token_logprobs(self.model, hinted + ids[:-1], len(ids))
        rows = slice(8, 16)
        np.testing.assert_allclose(
            arrays["t_lp_token"][rows], logp[torch.arange(8), torch.tensor(ids)].numpy(), rtol=1e-5
        )
        self.assertEqual(arrays["t_top_id"][rows].tolist(), logp.argmax(-1).tolist())
        np.testing.assert_allclose(arrays["t_top_lp"][rows], logp.max(-1).values.numpy(), rtol=1e-5)
        expected = logp.gather(1, torch.from_numpy(arrays["top_id"][rows]).long())
        np.testing.assert_allclose(arrays["t_lp_top"][rows], expected.numpy(), rtol=1e-5)
        self.assertFalse(np.allclose(arrays["t_lp_token"][rows], np.log(arrays["p"][rows]), atol=1e-4))


class RunTest(ModelCase):
    def test_writes_one_file_per_question_then_resumes_without_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, data_dir = Path(tmp) / "out", Path(tmp) / "data"
            (out / "traces" / "t1.0").mkdir(parents=True)
            data_dir.mkdir()
            ids = ["q1", "q2"]
            (data_dir / "diag_opsd_12dom_rehearse.jsonl").write_text(
                "".join(json.dumps(sql_row(i)) + "\n" for i in ids)
            )
            (data_dir / "train.jsonl").write_text("".join(json.dumps(sql_item(i)) + "\n" for i in ids))
            for name, texts in (("q1", ["final a"]), ("q2", ["probe", "final b"])):
                episodes = [
                    served_episode(self.model, self.tokenizer, sample, float(sample == 0), texts)
                    for sample in range(3)
                ]
                record = {"id": name, "domain": "toy", "temperature": 1.0, "n_drawn": 3, "episodes": episodes}
                (out / "traces" / "t1.0" / f"{name}.json").write_text(json.dumps(record))
            argv = ["--out", str(out), "--data-dir", str(data_dir), "--device", "cpu"]

            with mock.patch.object(token_stats, "load_model", return_value=(self.model, self.tokenizer)) as load:
                self.assertEqual(token_stats.main(argv), 0)
                self.assertEqual(load.call_count, 1)
            self.assertEqual(sorted(path.name for path in (out / "stats").iterdir()), ["q1.npz", "q2.npz"])
            table = [json.loads(line) for line in (out / "question_table.jsonl").read_text().splitlines()]
            self.assertEqual(
                [(row["id"], row["n_drawn"], row["scores"]) for row in table], [(i, 3, [1.0, 0.0, 0.0]) for i in ids]
            )
            summary = json.loads((out / "token_stats_summary.json").read_text())
            self.assertEqual((summary["questions"], summary["traces"], summary["turns"]), (2, 6, 9))
            self.assertEqual(set(summary["share_of_turns"].values()), {0.0})
            self.assertLess(summary["mean_abs_gap_to_server_logprob"], 1e-5)

            with mock.patch.object(token_stats, "load_model", side_effect=AssertionError("model loaded again")):
                self.assertEqual(token_stats.main(argv), 0)


class ProfileTest(unittest.TestCase):
    def test_segments_are_the_first_quarter_the_middle_half_and_the_last_quarter(self):
        values = np.array([8.0, 0.0, 2.0, 4.0, 6.0, 10.0, 20.0, 40.0])
        np.testing.assert_allclose(profiles.segment_means(values), [4.0, 5.5, 30.0])
        np.testing.assert_array_equal(np.isnan(profiles.segment_means(np.array([1.0]))), [True, False, True])

    def test_profile_is_the_median_over_traces(self):
        episode = np.repeat([0, 1, 2], 4)
        entropy = np.array([1.0, 2, 2, 3, 5, 0, 0, 9, 2, 4, 4, 6])
        stats = {
            "id": np.array("q"), "domain": np.array("toy"), "scores": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "episode": episode, "entropy": entropy, "uc": entropy * 0, "cheap": entropy * 2,
        }  # fmt: skip
        profile = profiles.question_profile(stats)
        self.assertEqual(profile["entropy"], {"early": 2.0, "middle": 2.0, "late": 6.0})
        self.assertEqual(profile["cheap"], {"early": 4.0, "middle": 4.0, "late": 12.0})
        self.assertEqual((profile["n_drawn"], profile["scores"]), (3, [1.0, 0.0, 0.0]))
        self.assertAlmostEqual(profile["mean_score"], 1 / 3)

    def test_spearman(self):
        self.assertAlmostEqual(profiles.spearman([1, 2, 3, 4], [10, 20, 25, 400]), 1.0)
        self.assertAlmostEqual(profiles.spearman([1, 2, 3, 4], [9, 7, 5, 1]), -1.0)
        self.assertAlmostEqual(profiles.spearman([1, 2, 2, 3], [1, 2, 3, 4]), 0.9486832980505138)
        self.assertIsNone(profiles.spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(profiles.spearman([1], [2]))

    def test_score_correlations_skip_questions_without_a_segment(self):
        def row(value, score):
            return {m: {"early": value, "middle": value, "late": None} for m in profiles.MEASURES} | {
                "mean_score": score
            }

        result = profiles.score_correlations([row(0.1, 1.0), row(0.5, 0.5), row(0.9, 0.0)])
        self.assertAlmostEqual(result["entropy"]["early"], -1.0)
        self.assertIsNone(result["uc"]["late"])


if __name__ == "__main__":
    unittest.main()
