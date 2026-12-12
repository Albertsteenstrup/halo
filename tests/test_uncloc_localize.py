"""CPU tests for step 4 of experiment 051 on a random 2-layer model built here: the per-matrix and per-row sums
against a plain gradient, the agreement statistic, the ranking rule, the vision exclusion and resume."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from competition_ft.uncloc import localize, matrices, token_stats
from tests.test_uncloc_token_stats import served_episode, tiny_model, tiny_tokenizer
from tests.test_uncloc_traces import sql_item, sql_row

UP_PROJ = "model.language_model.layers.0.mlp.up_proj"


class ModelCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tiny_tokenizer()
        cls.model = tiny_model(len(cls.tokenizer))
        cls.parameters = localize.text_parameters(cls.model)
        for _, parameter in cls.parameters:
            parameter.requires_grad_(True)

    def plain_gradients(self, prefix: list[int], target) -> list[torch.Tensor]:
        """The gradient of `target(log-probs of the next token)` for every text parameter, by a plain forward."""
        logp = self.model(input_ids=torch.tensor([prefix])).logits[0, -1].float().log_softmax(-1)
        return list(torch.autograd.grad(target(logp), [parameter for _, parameter in self.parameters]))


class TextParametersTest(ModelCase):
    def test_vision_tower_and_projector_are_left_out(self):
        names = [name for name, _ in self.parameters]
        every = [name for name, _ in self.model.named_parameters()]
        left_out = [name for name in every if name not in names]
        self.assertTrue(left_out)
        self.assertTrue(all("vision_tower" in name or "multi_modal_projector" in name for name in left_out))
        self.assertFalse(any("vision_tower" in name or "multi_modal_projector" in name for name in names))
        self.assertIn("model.language_model.embed_tokens.weight", names)
        self.assertIn("lm_head.weight", names)
        lora = [name for name in names if matrices.lora_matrix(name.removesuffix(".weight"))]
        self.assertEqual(len(lora), 2 * len(matrices.LORA_KINDS))

    def test_a_text_token_sends_no_gradient_to_what_is_left_out(self):
        text = {name for name, _ in self.parameters}
        others = [parameter for name, parameter in self.model.named_parameters() if name not in text]
        for parameter in others:
            parameter.requires_grad_(True)
            self.addCleanup(parameter.requires_grad_, False)
        ids = self.tokenizer("select 1")["input_ids"]
        p = self.model(input_ids=torch.tensor([ids])).logits[0, -1].softmax(-1)[5]
        self.assertTrue(all(grad is None for grad in torch.autograd.grad(p, others, allow_unused=True)))


class LoraMatrixTest(unittest.TestCase):
    def test_only_the_seven_projections_of_a_language_model_layer_match(self):
        self.assertEqual(
            matrices.lora_matrix("model.language_model.layers.12.self_attn.q_proj"), (12, "self_attn.q_proj")
        )
        self.assertEqual(matrices.lora_matrix("language_model.layers.3.mlp.down_proj"), (3, "mlp.down_proj"))
        for other in (
            "model.vision_tower.transformer.layers.3.attention.q_proj",
            "model.vision_tower.transformer.layers.3.feed_forward.up_proj",
            "model.multi_modal_projector.linear_1",
            "model.language_model.layers.3.mlp.down_proj.weight",
            "model.language_model.layers.3.input_layernorm",
            "model.language_model.embed_tokens",
            "lm_head",
        ):
            self.assertIsNone(matrices.lora_matrix(other))


class TokenPassTest(ModelCase):
    def setUp(self):
        ids = self.tokenizer("select name from users")["input_ids"]
        self.prefix, self.token, self.better = ids[:-1], ids[-1], ids[3]
        self.sums = localize.Sums(self.parameters)

    def test_matrix_and_row_sums_add_up_to_the_full_squared_gradient_norm(self):
        values = localize.token_pass(
            self.model, self.parameters, self.sums, "wrong_branch", self.prefix, self.token, None
        )
        grads = self.plain_gradients(self.prefix, lambda logp: logp[self.token].exp())
        total = sum(grad.double().square().sum().item() for grad in grads)
        self.assertGreater(total, 0.0)
        self.assertAlmostEqual(values["ue_full"] / total, 1.0, places=5)
        self.assertAlmostEqual(self.sums.squared["wrong_branch"].sum().item() / total, 1.0, places=5)
        for index, grad in enumerate(grads):
            rows = self.sums.rows(self.sums.squared["wrong_branch"], index)
            expected = grad.double().square().reshape(grad.shape[0], -1).sum(1)
            torch.testing.assert_close(rows, expected, rtol=1e-4, atol=1e-12)
        scores = localize.matrix_scores(self.sums)
        self.assertEqual([score["name"] + ".weight" for score in scores], [name for name, _ in self.parameters])
        self.assertAlmostEqual(sum(s["mean_squared_gradient"]["wrong_branch"] for s in scores) / total, 1.0, places=5)
        self.assertEqual(self.sums.counts, {"wrong_branch": 1, "good_control": 0, "random": 0, "rehearsal": 0})
        with torch.no_grad():
            p = self.model(input_ids=torch.tensor([self.prefix])).logits[0, -1].softmax(-1)[self.token].item()
        self.assertAlmostEqual(values["p"], p, places=6)

    def test_the_cheap_value_is_the_output_matrix_part_of_the_full_norm(self):
        values = localize.token_pass(self.model, self.parameters, self.sums, "random", self.prefix, self.token, None)
        self.assertAlmostEqual(values["ue_cheap"] / values["ue_output_matrix"], 1.0, places=3)
        self.assertLess(values["ue_output_matrix"], values["ue_full"])

    def test_the_contrast_pass_sums_the_gradient_of_the_log_odds(self):
        localize.token_pass(
            self.model, self.parameters, self.sums, "wrong_branch", self.prefix, self.token, self.better
        )
        localize.token_pass(self.model, self.parameters, self.sums, "good_control", self.prefix, self.token, None)
        grads = self.plain_gradients(self.prefix, lambda logp: logp[self.better] - logp[self.token])
        for index, grad in enumerate(grads):
            torch.testing.assert_close(self.sums.contrast_sum[index], grad, rtol=1e-4, atol=1e-7)
            rows = self.sums.rows(self.sums.contrast_squared, index)
            torch.testing.assert_close(
                rows, grad.double().square().reshape(grad.shape[0], -1).sum(1), rtol=1e-4, atol=1e-12
            )
        agreement = [score["agreement"] for score in localize.matrix_scores(self.sums)]
        np.testing.assert_allclose(agreement, 1.0, rtol=1e-4)

    def test_a_pass_without_a_better_token_leaves_the_contrast_sums_alone(self):
        localize.token_pass(self.model, self.parameters, self.sums, "rehearsal", self.prefix, self.token, None)
        self.assertEqual(self.sums.contrast_squared.sum().item(), 0.0)
        self.assertTrue(all(total.eq(0).all() for total in self.sums.contrast_sum))


def fake_sums(names: list[str], shape: tuple[int, int] = (2, 3)) -> localize.Sums:
    return localize.Sums([(f"{name}.weight", torch.nn.Parameter(torch.zeros(shape))) for name in names])


class AgreementTest(unittest.TestCase):
    def agreement(self, grads: list[torch.Tensor]) -> float:
        sums = fake_sums(["a"], shape=(3, 4))
        for grad in grads:
            sums.add_contrast([grad])
        return localize.matrix_scores(sums)[0]["agreement"]

    def test_gradients_at_right_angles_give_1(self):
        grads = []
        for index, scale in enumerate((1.0, 3.0, 0.5, 2.0, 7.0)):
            grad = torch.zeros(12)
            grad[index] = scale
            grads.append(grad.reshape(3, 4))
        self.assertAlmostEqual(self.agreement(grads), 1.0, places=6)

    def test_the_same_gradient_n_times_gives_n(self):
        torch.manual_seed(0)
        grad = torch.randn(3, 4)
        self.assertAlmostEqual(self.agreement([grad] * 5), 5.0, places=5)
        self.assertAlmostEqual(self.agreement([grad] * 2), 2.0, places=5)

    def test_gradients_that_cancel_give_0_and_no_gradient_gives_none(self):
        grad = torch.ones(3, 4)
        self.assertAlmostEqual(self.agreement([grad, -grad]), 0.0, places=6)
        self.assertIsNone(self.agreement([]))

    def test_rows_and_layers_get_their_own_agreement(self):
        names = [f"model.language_model.layers.{layer}.mlp.{kind}_proj" for layer in (0, 1) for kind in ("up", "down")]
        sums = fake_sums(names)
        same, turning = torch.tensor([1.0, 2.0, 3.0]), torch.eye(3)
        for step in range(3):
            grad = torch.stack([same, turning[step]])
            sums.add_contrast([grad, grad, torch.stack([same, same]), torch.stack([turning[step], turning[step]])])
            for kind in localize.TOKEN_SETS:
                sums.add_uncertainty(kind, [torch.ones(2, 3) * (2.0 if kind == "wrong_branch" else 1.0)] * 4)
        scores = localize.matrix_scores(sums)
        rows = localize.row_scores(sums, scores)
        self.assertEqual(len(rows), 4 * 4)
        np.testing.assert_allclose(rows[f"{UP_PROJ}/agreement"], [3.0, 1.0], rtol=1e-6)
        np.testing.assert_allclose(rows[f"{UP_PROJ}/uncertainty_share"], [4.0, 4.0])
        np.testing.assert_allclose(rows[f"{UP_PROJ}/general_sensitivity"], [3.0, 3.0])
        np.testing.assert_allclose(rows[f"{UP_PROJ}/wrong_branch_squared_gradient"], [12.0, 12.0])
        self.assertEqual([score["agreement"] for score in scores[2:]], [3.0, 1.0])
        layers = localize.layer_scores(sums, scores)
        self.assertEqual([layer["layer"] for layer in layers], [0, 1])
        self.assertAlmostEqual(layers[0]["agreement"], scores[0]["agreement"])
        self.assertAlmostEqual(layers[1]["agreement"], (9 * 28 + 6) / (3 * 28 + 6))
        self.assertAlmostEqual(layers[0]["mean_squared_gradient"]["wrong_branch"], 2 * 24.0)


def scored(name: str, share: float, agreement: float, sensitivity: float, kind: str | None = "mlp.up_proj") -> dict:
    return {
        "name": name,
        "kind": kind,
        "uncertainty_share": share,
        "agreement": agreement,
        "general_sensitivity": sensitivity,
    }


class RankTest(unittest.TestCase):
    def test_rank_is_share_times_agreement_without_the_most_sensitive_quarter(self):
        scores = [
            scored("a", 9.0, 9.0, 100.0),
            scored("b", 8.0, 8.0, 90.0),
            scored("c", 2.0, 3.0, 5.0),
            scored("d", 4.0, 2.0, 6.0),
            scored("e", 1.0, 1.0, 1.0),
            scored("f", 7.0, 1.0, 2.0),
            scored("g", 0.5, 20.0, 3.0),
            scored("h", 3.0, 2.0, 4.0),
            scored("lm_head", 99.0, 99.0, 999.0, kind=None),
        ]
        self.assertEqual(matrices.rank_matrices(scores), ["g", "d", "f", "c", "h", "e"])

    def test_equal_scores_fall_back_to_the_name(self):
        scores = [scored(name, 1.0, 1.0, 1.0) for name in ("d", "b", "a", "c")]
        self.assertEqual(matrices.rank_matrices(scores), ["b", "c", "d"])

    def test_a_missing_score_stops_the_ranking(self):
        for broken in (None, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "'b'|b has no finite"):
                matrices.rank_matrices([scored("a", 1.0, 1.0, 1.0), scored("b", broken, 1.0, 1.0)])


class TokenListTest(ModelCase):
    def test_the_prefix_of_a_trace_token_is_its_prompt_and_the_turn_so_far(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces = Path(tmp)
            episode = served_episode(self.model, self.tokenizer, 0, 0.0, ["probe a", "final b"])
            (traces / "q1.json").write_text(json.dumps({"id": "q1", "episodes": [episode]}))
            turn = episode["turns"][1]
            record = {"id": "q1", "episode": 0, "turn": 1, "pos": 3, "token": turn["token_ids"][3]}
            prefix, token = localize.trace_prefix(record, traces, self.tokenizer)
            prompt = token_stats.prompt_ids(self.tokenizer, episode["messages"][:4])
            self.assertEqual((prefix, token), (prompt + turn["token_ids"][:3], turn["token_ids"][3]))
            self.assertEqual(len(prompt), turn["prompt_tokens"])
            with self.assertRaisesRegex(ValueError, "rerun steps 2 and 3"):
                localize.trace_prefix(record | {"token": turn["token_ids"][3] + 1}, traces, self.tokenizer)
            with self.assertRaisesRegex(ValueError, "rerun steps 2 and 3"):
                localize.trace_prefix(record | {"pos": 99}, traces, self.tokenizer)

    def test_rehearsal_tokens_go_through_every_row_before_one_comes_again(self):
        rows = [sql_row(f"r{number}", hint="") for number in range(4)]
        picks = localize.rehearsal_picks(rows, 10, seed=3)
        self.assertEqual(len(picks), 10)
        self.assertEqual(sorted(pick["row"] for pick in picks[:4]), [0, 1, 2, 3])
        self.assertEqual([pick["row"] for pick in picks[4:8]], [pick["row"] for pick in picks[:4]])
        self.assertTrue(all(0.0 <= pick["place"] < 1.0 and pick["set"] == "rehearsal" for pick in picks))
        self.assertEqual({pick["id"] for pick in picks}, {"r0", "r1", "r2", "r3"})
        self.assertEqual(picks, localize.rehearsal_picks(rows, 10, seed=3))
        self.assertNotEqual(picks, localize.rehearsal_picks(rows, 10, seed=4))
        with self.assertRaisesRegex(ValueError, "no rehearsal row"):
            localize.rehearsal_picks([], 10, seed=3)

    def test_a_rehearsal_token_lies_in_the_answer_of_its_row(self):
        rows = [sql_row("r0", hint="")]
        prompt = token_stats.prompt_ids(self.tokenizer, rows[0]["messages"][:-1])
        answer = self.tokenizer(rows[0]["messages"][-1]["content"], add_special_tokens=False)["input_ids"]
        first = localize.rehearsal_prefix({"id": "r0", "row": 0, "place": 0.0}, rows, self.tokenizer)
        self.assertEqual(first, (prompt, answer[0]))
        last = localize.rehearsal_prefix({"id": "r0", "row": 0, "place": 0.9999}, rows, self.tokenizer)
        self.assertEqual(last, (prompt + answer, self.tokenizer.eos_token_id))
        middle = localize.rehearsal_prefix({"id": "r0", "row": 0, "place": 0.5}, rows, self.tokenizer)
        half = (len(answer) + 1) // 2
        self.assertEqual(middle, (prompt + answer[:half], answer[half]))


class EpistemicCheckTest(unittest.TestCase):
    def test_rank_correlations_per_token_set(self):
        def token(kind, cheap, full, flags, head=None):
            return {"set": kind, "ue_cheap": cheap, "ue_full": full, "ue_output_matrix": head or cheap, "flags": flags}

        tokens = [
            token("random", 1.0, 10.0, []),
            token("random", 2.0, 20.0, ["entropy"]),
            token("random", 3.0, 40.0, ["committal"]),
            token("random", 4.0, 30.0, ["entropy", "epistemic"]),
            token("wrong_branch", 1.0, 9.0, ["entropy"]),
            token("wrong_branch", 2.0, 5.0, ["entropy"], head=2.5),
            token("rehearsal", 5.0, 1.0, None),
        ]
        check = localize.epistemic_check(tokens, tied=False)
        self.assertEqual(check["random_tokens"]["tokens"], 4)
        self.assertAlmostEqual(check["random_tokens"]["spearman"], 0.8)
        self.assertEqual(check["random_tokens_flagged_uncertain"]["tokens"], 3)
        self.assertAlmostEqual(check["random_tokens_flagged_uncertain"]["spearman"], 0.5)
        self.assertEqual(check["wrong_branch_tokens"]["tokens"], 2)
        self.assertAlmostEqual(check["wrong_branch_tokens"]["spearman"], -1.0)
        self.assertFalse(check["output_matrix_tied_to_input_embedding"])
        self.assertAlmostEqual(check["largest_relative_gap_between_cheap_value_and_output_matrix_gradient"], 0.2)
        tied = localize.epistemic_check(tokens, tied=True)
        self.assertTrue(tied["output_matrix_tied_to_input_embedding"])
        self.assertNotIn("largest_relative_gap_between_cheap_value_and_output_matrix_gradient", tied)


class MemoryEstimateTest(ModelCase):
    def test_parts_are_counted_from_the_model(self):
        estimate = localize.memory_estimate(self.model, self.parameters, longest_prefix=10)
        text = sum(parameter.numel() for _, parameter in self.parameters)
        every = sum(parameter.numel() for parameter in self.model.parameters())
        self.assertLess(text, every)
        self.assertEqual(
            (estimate["weights"], estimate["one_gradient"], estimate["signed_sum"]), (every * 4, text * 4, text * 4)
        )
        self.assertEqual(estimate["activations_of_the_longest_prefix"], 10 * 2 * (16 * 32 + 5 * 48) * 4)
        self.assertEqual(estimate["total"], sum(value for name, value in estimate.items() if name != "total"))


class Crash(Exception):
    pass


class RunTest(ModelCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data"
        self.data.mkdir()
        rows = [sql_row("q1"), sql_row("q2"), sql_row("r1", hint=""), sql_row("r2", hint="  ")]
        (self.data / "diag_opsd_12dom_rehearse.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.data / "train.jsonl").write_text("".join(json.dumps(sql_item(i)) + "\n" for i in ("q1", "q2")))
        self.questions = {
            name: [
                served_episode(self.model, self.tokenizer, 0, 0.0, ["probe a", "final b"], task=f"count {name}"),
                served_episode(self.model, self.tokenizer, 1, 1.0, ["final c"], task=f"count {name}"),
            ]
            for name in ("q1", "q2")
        }
        patches = (
            mock.patch.object(localize, "load_model", return_value=(self.model, self.tokenizer)),
            mock.patch.object(localize, "REHEARSAL_TOKENS", 3),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def fork(self, kind: str, name: str, episode: int, turn: int, pos: int, selected: bool = True) -> dict:
        token = self.questions[name][episode]["turns"][turn]["token_ids"][pos]
        record = {"set": kind, "selected": selected, "id": name, "domain": "toy", "episode": episode, "turn": turn}
        record |= {"pos": pos, "token": token, "flags": ["entropy"] if pos % 2 else []}
        if kind == "wrong_branch":
            record |= {"better": (token + 7) % len(self.tokenizer), "good_next": [], "check": None}
        return record

    def forks(self) -> list[dict]:
        return [
            self.fork("wrong_branch", "q1", 0, 0, 2),
            self.fork("wrong_branch", "q1", 0, 1, 5, selected=False),
            self.fork("wrong_branch", "q2", 0, 1, 0),
            self.fork("wrong_branch", "q1", 0, 1, 7),
            self.fork("good_control", "q1", 1, 0, 1),
            self.fork("good_control", "q2", 1, 0, 4),
            self.fork("random", "q2", 0, 0, 3),
            self.fork("random", "q1", 1, 0, 6),
            self.fork("random", "q2", 1, 0, 0),
        ]

    def prepare(self, name: str, forks: list[dict] | None = None) -> list[str]:
        out = self.root / name
        (out / "traces" / "t1.0").mkdir(parents=True)
        for question, episodes in self.questions.items():
            (out / "traces" / "t1.0" / f"{question}.json").write_text(
                json.dumps({"id": question, "episodes": episodes})
            )
        records = self.forks() if forks is None else forks
        (out / "forks.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        return ["--out", str(out), "--data-dir", str(self.data), "--device", "cpu", "--checkpoint-every", "2"]

    def run_until(self, argv: list[str], calls: int) -> None:
        """Run step 4 and stop it on its token pass number `calls`."""
        real, seen = localize.token_pass, []

        def token_pass(*args):
            seen.append(None)
            if len(seen) == calls:
                raise Crash
            return real(*args)

        with mock.patch.object(localize, "token_pass", token_pass), self.assertRaises(Crash):
            localize.main(argv)

    def outputs(self, name: str) -> tuple[dict, list[str], dict[str, np.ndarray]]:
        out = self.root / name
        with np.load(out / "rows.npz") as rows:
            return (
                json.loads((out / "scores.json").read_text()),
                (out / "token_ue.jsonl").read_text().splitlines(),
                dict(rows),
            )

    def test_scores_of_a_whole_run(self):
        self.assertEqual(localize.main(self.prepare("one")), 0)
        scores, tokens, rows = self.outputs("one")
        self.assertEqual(scores["tokens"], {"wrong_branch": 3, "good_control": 2, "random": 3, "rehearsal": 3})
        self.assertEqual(
            [json.loads(line)["set"] for line in tokens],
            ["wrong_branch"] * 3 + ["good_control"] * 2 + ["random"] * 3 + ["rehearsal"] * 3,
        )
        lora = [matrix for matrix in scores["matrices"] if matrix["kind"]]
        self.assertEqual(len(lora), 14)
        self.assertEqual(len(scores["matrices"]), len(self.parameters))
        skipped = [matrix for matrix in lora if matrix["skipped"]]
        self.assertEqual(len(skipped), 3)
        self.assertEqual(sorted(matrix["rank"] for matrix in lora if not matrix["skipped"]), list(range(1, 12)))
        self.assertGreater(
            min(m["general_sensitivity"] for m in skipped),
            max(m["general_sensitivity"] for m in lora if not m["skipped"]),
        )
        ranked = sorted((matrix for matrix in lora if matrix["rank"]), key=lambda matrix: matrix["rank"])
        products = [matrix["uncertainty_share"] * matrix["agreement"] for matrix in ranked]
        self.assertEqual(products, sorted(products, reverse=True))
        for matrix in lora:
            mean = matrix["mean_squared_gradient"]
            self.assertAlmostEqual(matrix["uncertainty_share"], mean["wrong_branch"] / mean["good_control"])
            self.assertEqual(matrix["general_sensitivity"], mean["rehearsal"])
            self.assertTrue(0.0 < matrix["agreement"] <= 3.0 + 1e-6)
            self.assertEqual(matrix["parameters"], matrix["shape"][0] * matrix["shape"][1])
        self.assertEqual([layer["layer"] for layer in scores["layers"]], [0, 1])
        check = scores["epistemic_check"]
        self.assertEqual((check["random_tokens"]["tokens"], check["wrong_branch_tokens"]["tokens"]), (3, 3))
        self.assertLess(check["largest_relative_gap_between_cheap_value_and_output_matrix_gradient"], 1e-3)
        self.assertEqual(len(rows), 4 * 14)
        best = ranked[0]
        self.assertEqual(rows[f"{best['name']}/agreement"].shape, (best["shape"][0],))
        self.assertAlmostEqual(
            rows[f"{best['name']}/wrong_branch_squared_gradient"].sum()
            / best["mean_squared_gradient"]["wrong_branch"],
            1.0,
            places=6,
        )

    def test_a_run_stopped_twice_ends_with_the_sums_of_one_pass(self):
        self.assertEqual(localize.main(self.prepare("one")), 0)
        argv = self.prepare("resumed")
        out = self.root / "resumed"
        self.run_until(argv, calls=3)
        self.assertEqual([path.name for path in out.glob("localize_signed_sum-*")], ["localize_signed_sum-2"])
        self.assertFalse((out / "scores.json").exists())
        self.run_until(argv, calls=5)
        self.assertEqual([path.name for path in out.glob("localize_signed_sum-*")], ["localize_signed_sum-4"])
        self.assertEqual(localize.main(argv), 0)
        scores, tokens, rows = self.outputs("resumed")
        expected_scores, expected_tokens, expected_rows = self.outputs("one")
        self.assertEqual(scores, expected_scores)
        self.assertEqual(tokens, expected_tokens)
        self.assertEqual(sorted(rows), sorted(expected_rows))
        for name, values in rows.items():
            np.testing.assert_array_equal(values, expected_rows[name])
        self.assertEqual([path.name for path in out.glob("localize_signed_sum-*")], ["localize_signed_sum-4"])

    def test_a_finished_run_takes_no_gradient_again(self):
        argv = self.prepare("one")
        self.assertEqual(localize.main(argv), 0)
        before = self.outputs("one")[0]
        with mock.patch.object(localize, "token_pass", side_effect=AssertionError("a token was run again")):
            self.assertEqual(localize.main(argv), 0)
        self.assertEqual(self.outputs("one")[0], before)

    def test_the_sums_of_another_token_list_are_refused(self):
        argv = self.prepare("one")
        self.assertEqual(localize.main(argv), 0)
        with self.assertRaisesRegex(ValueError, "another token list"):
            localize.main([*argv, "--limit", "1"])

    def test_an_empty_token_set_stops_the_run_before_the_model_loads(self):
        argv = self.prepare("none", [fork for fork in self.forks() if fork["set"] != "good_control"])
        with self.assertRaisesRegex(ValueError, "good_control"):
            localize.main(argv)
        localize.load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
