"""CPU tests for experiments 052 to 055: the token uncertainty, the token weights and their place in the loss terms,
the row scales, that a folded adapter gives the same update as the scaled one that trained and starts a next stage
there, and the loss of a row that holds the model's own failed answer."""

import dataclasses
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

from competition_ft.uncloc import routed
from competition_ft.uncloc.rows import ROW_SCORE
from tests.test_uncloc_token_stats import tiny_model

V1 = "model.language_model.layers.1.self_attn.v_proj"
Q0 = "model.language_model.layers.0.self_attn.q_proj"


class UncertaintyTest(unittest.TestCase):
    def test_it_is_the_squared_gradient_of_the_top_probability_over_the_output_matrix(self):
        torch.manual_seed(0)
        matrix = torch.randn(7, 5, requires_grad=True)
        hidden = torch.randn(3, 5)
        expected = []
        for row in hidden:
            probability = (matrix @ row).softmax(-1).max()
            (gradient,) = torch.autograd.grad(probability, matrix)
            expected.append(gradient.square().sum())
        found = routed.last_layer_epistemic((hidden @ matrix.T).detach(), hidden)
        torch.testing.assert_close(found, torch.stack(expected), rtol=1e-4, atol=1e-7)

    def test_a_certain_state_has_none(self):
        logits = torch.tensor([[60.0, 0.0, 0.0]])
        self.assertLess(float(routed.last_layer_epistemic(logits, torch.ones(1, 4))), 1e-12)


class TokenWeightsTest(unittest.TestCase):
    def setUp(self):
        self.hidden = torch.ones(2, 4)
        self.logits = torch.tensor([[0.0, 0.0, -30.0], [30.0, 0.0, 0.0]])  # undecided, then certain

    def test_the_undecided_token_takes_the_weight(self):
        weights = routed.TokenWeights(1.0)(self.logits, self.hidden)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)
        self.assertAlmostEqual(float(weights[0]), 2.0, places=4)
        self.assertLess(float(weights[1]), 1e-6)

    def test_the_share_keeps_the_rest_of_every_weight_at_one(self):
        weights = routed.TokenWeights(0.5)(self.logits, self.hidden)
        self.assertAlmostEqual(float(weights[0]), 1.5, places=4)
        self.assertAlmostEqual(float(weights[1]), 0.5, places=4)

    def test_the_mean_runs_over_every_token_seen_so_far(self):
        weights = routed.TokenWeights(1.0)
        weights(self.logits[:1], self.hidden[:1])
        later = weights(self.logits, self.hidden)
        # 3 tokens seen, 2 of them the undecided one: its weight is 3 / 2.
        self.assertAlmostEqual(float(later[0]), 1.5, places=4)

    def test_a_share_outside_the_range_is_refused(self):
        for share in (0.0, 1.5):
            with self.assertRaises(ValueError):
                routed.TokenWeights(share)


class LossTermsTest(unittest.TestCase):
    def install(self, beta: float, chunked: bool = True):
        module = types.SimpleNamespace(projected_distillation_terms=lambda logits, rows, *a, **k: torch.ones(2, 3))
        trainer = types.SimpleNamespace(
            use_chunked_distillation_loss=chunked, sdpg=types.SimpleNamespace(sdpg_beta_base=beta)
        )
        routed.install_token_weights(module, trainer, 1.0)
        return module

    def terms(self, module):
        # The first row is undecided between two tokens, the second is certain.
        rows = [torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])]
        matrix = torch.tensor([[0.0, 0.0, 30.0], [0.0, 0.0, 0.0], [-30.0, 0.0, 0.0]])
        return module.projected_distillation_terms(lambda hidden: hidden @ matrix.T, rows, (), None, 1.0)

    def test_the_cross_entropy_and_the_hint_term_are_weighted_and_the_anchor_is_not(self):
        terms = self.terms(self.install(beta=1.0))
        torch.testing.assert_close(terms[0], torch.tensor([2.0, 2.0, 1.0]), atol=1e-4, rtol=0)
        torch.testing.assert_close(terms[1], torch.tensor([0.0, 0.0, 1.0]), atol=1e-4, rtol=0)

    def test_with_the_hint_term_off_only_the_cross_entropy_is_weighted(self):
        terms = self.terms(self.install(beta=0.0))
        torch.testing.assert_close(terms[0], torch.tensor([2.0, 1.0, 1.0]), atol=1e-4, rtol=0)

    def test_the_full_logits_loss_is_refused(self):
        with self.assertRaises(ValueError):
            self.install(beta=1.0, chunked=False)


class ConfidenceGateTest(unittest.TestCase):
    @staticmethod
    def logits(top: float) -> torch.Tensor:
        """Two tokens of a response whose top-token probability is `top` at both."""
        return torch.tensor([[top, 1.0 - top]]).log().repeat(2, 1)

    def test_the_least_confident_tenth_of_the_window_is_dropped(self):
        gate = routed.ConfidenceGate(0.1, window=20)
        kept = [gate(self.logits(top)) for top in [0.9] * 19 + [0.6, 0.9, 0.95]]
        self.assertEqual(kept, [True] * 19 + [False, True, True])
        self.assertEqual((gate.rows, gate.dropped), (22, 1))

    def test_a_dropped_response_keeps_only_its_anchor_term(self):
        module = types.SimpleNamespace(projected_distillation_terms=lambda logits, rows, *a, **k: torch.ones(2, 3))
        trainer = types.SimpleNamespace(
            use_chunked_distillation_loss=True, sdpg=types.SimpleNamespace(sdpg_beta_base=1.0)
        )
        gate = routed.install_confidence_gate(module, trainer, 0.5)
        rows = [torch.zeros(2, 3)]

        def terms(top: float) -> torch.Tensor:
            teacher = types.SimpleNamespace(project=lambda hidden: self.logits(top), rows=rows)
            return module.projected_distillation_terms(None, rows, [teacher], None, 1.0)

        torch.testing.assert_close(terms(0.9), torch.ones(2, 3))
        torch.testing.assert_close(terms(0.6), torch.tensor([[0.0, 0.0, 1.0]] * 2))
        self.assertEqual((gate.rows, gate.dropped), (2, 1))

    def test_it_needs_the_hint_teacher_and_a_share_inside_the_range(self):
        trainer = types.SimpleNamespace(
            use_chunked_distillation_loss=True, sdpg=types.SimpleNamespace(sdpg_beta_base=0.0)
        )
        with self.assertRaises(ValueError):
            routed.install_confidence_gate(types.SimpleNamespace(projected_distillation_terms=None), trainer, 0.1)
        for drop in (0.0, 1.0):
            with self.assertRaises(ValueError):
                routed.ConfidenceGate(drop)


class StackedLossPartsTest(unittest.TestCase):
    """The response weight by length, the parts argument, and the parts together."""

    SPLIT = torch.tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]).clamp_min(1e-30).log()

    @staticmethod
    def trainer(beta: float = 1.0, anchor: float = 0.05, batch: int = 1):
        return types.SimpleNamespace(
            use_chunked_distillation_loss=True,
            sdpg=types.SimpleNamespace(sdpg_beta_base=beta),
            reference_kl_coef=anchor,
            args=types.SimpleNamespace(per_device_train_batch_size=batch),
        )

    @staticmethod
    def module():
        return types.SimpleNamespace(
            projected_distillation_terms=lambda logits, rows, *a, **k: torch.ones(len(rows[0]), 3)
        )

    def targets(self):
        """A hint teacher and a reference that are both split on the first token and certain on the second."""
        rows = [torch.zeros(2, 3)]
        return rows, [types.SimpleNamespace(project=lambda hidden: self.SPLIT, rows=rows) for _ in range(2)]

    def test_a_response_counts_by_the_root_of_its_length_over_the_mean_root(self):
        weight = routed.LengthWeight(0.5)
        self.assertAlmostEqual(weight(4), 1.0)
        self.assertAlmostEqual(weight(16), 4.0 / 3.0)
        module = self.module()
        routed.install_length_weight(module, self.trainer(), 0.5)
        rows, targets = self.targets()
        first = module.projected_distillation_terms(None, rows, targets, None, 1.0)
        torch.testing.assert_close(first, torch.ones(2, 3))
        eight = module.projected_distillation_terms(None, [torch.zeros(8, 3)], targets, None, 1.0)
        root = 8**0.5
        torch.testing.assert_close(eight, torch.full((8, 3), root / ((2**0.5 + root) / 2)), atol=1e-5, rtol=0)

    def test_the_parts_stack(self):
        module = self.module()
        trainer = self.trainer()
        gate = routed.install_confidence_gate(module, trainer, 0.6)
        routed.install_length_weight(module, trainer, 0.5)
        rows, targets = self.targets()
        first = module.projected_distillation_terms(None, rows, targets, None, 1.0)
        torch.testing.assert_close(first, torch.ones(2, 3))
        sure = [types.SimpleNamespace(project=lambda hidden: self.SPLIT[1:].expand(8, 3), rows=[torch.zeros(8, 3)])]
        module.projected_distillation_terms(None, [torch.zeros(8, 3)], sure * 2, None, 1.0)
        third = module.projected_distillation_terms(None, rows, targets, None, 1.0)
        weight = 2**0.5 / ((2 * 2**0.5 + 8**0.5) / 3)
        torch.testing.assert_close(third, torch.tensor([[0.0, 0.0, weight]] * 2), atol=1e-5, rtol=0)
        self.assertEqual((gate.rows, gate.dropped), (3, 1))

    def test_a_part_without_its_term_or_with_a_larger_batch_is_refused(self):
        with self.assertRaises(ValueError):
            routed.install_length_weight(self.module(), self.trainer(batch=2), 0.5)
        for alpha in (0.0, 1.5):
            with self.assertRaises(ValueError):
                routed.LengthWeight(alpha)
        for trainer in (self.trainer(beta=0.0), self.trainer(batch=2)):
            with self.assertRaises(ValueError):
                routed.install_own_rollouts(self.module(), trainer, None, 0.1)
        with self.assertRaises(ValueError):
            routed.install_own_rollouts(self.module(), self.trainer(), None, 0.0)

    def test_the_parts_argument(self):
        self.assertEqual(routed.loss_parts("0"), {})
        self.assertEqual(routed.loss_parts("0.5"), {"tokens": 0.5})
        self.assertEqual(routed.loss_parts("drop:0.1"), {"drop": 0.1})
        self.assertEqual(routed.loss_parts("drop:0.1,length:0.5,own:0.1"), {"drop": 0.1, "length": 0.5, "own": 0.1})
        for text in ("own:0.1,own:0.2", "0.5,0.2", "focal:2", "anchor", "wsd:0.1"):
            with self.assertRaises(ValueError):
                routed.loss_parts(text)


@dataclasses.dataclass(frozen=True)
class Target:
    loss_fn: object
    project: object
    rows: list
    width: int | None = None
    gates: bool = False


class Pieces:
    """A tokenizer of seven tokens: two answer tokens, the four pieces of a mark, and the end token."""

    PIECES = ("a", "b", "\u27e6own", "-rollout ", "0.25", "00\u27e7", "")

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.PIECES[token] for token in ids)


class Words:
    """A tokenizer of words: the answer tag in three pieces, an answer, a step and a space."""

    PIECES = ("<", "answer", ">", "-172", "</answer>", "1. 1,752 - 1,924 = -172\n", " ")

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.PIECES[token] for token in ids)


class OpeningTagsTest(unittest.TestCase):
    def install(self, chunked: bool = True, batch: int = 1):
        module = types.SimpleNamespace(
            projected_distillation_terms=lambda logits, rows, targets, labels, *a, **k: torch.ones(len(labels), 3)
        )
        trainer = types.SimpleNamespace(
            use_chunked_distillation_loss=chunked,
            sdpg=types.SimpleNamespace(sdpg_beta_base=1.0),
            args=types.SimpleNamespace(per_device_train_batch_size=batch),
        )
        return module, routed.install_opening_tags(module, trainer, Words())

    def test_the_opening_tag_keeps_only_its_anchor_and_the_answer_trains(self):
        module, tags = self.install()
        terms = module.projected_distillation_terms(None, [], [], torch.tensor([6, 0, 1, 2, 3, 4]), 1.0)
        torch.testing.assert_close(terms[:4], torch.tensor([[0.0, 0.0, 1.0]] * 4))
        torch.testing.assert_close(terms[4:], torch.ones(2, 3))
        self.assertEqual((tags.rows, tags.opened, tags.tag_tokens), (1, 1, 4))

    def test_a_response_with_a_step_before_the_tag_keeps_its_terms(self):
        module, tags = self.install()
        terms = module.projected_distillation_terms(None, [], [], torch.tensor([5, 0, 1, 2, 3, 4]), 1.0)
        torch.testing.assert_close(terms, torch.ones(6, 3))
        self.assertEqual((tags.rows, tags.opened), (1, 0))

    def test_it_needs_the_chunked_loss_and_one_response_per_batch(self):
        for chunked, batch in ((False, 1), (True, 2)):
            with self.assertRaises(ValueError):
                self.install(chunked, batch)
        self.assertEqual(routed.loss_parts("drop:0.1,opening"), {"drop": 0.1, "opening": 1.0})


class OwnRolloutsTest(unittest.TestCase):
    """Experiment 055: a row that holds the model's own failed answer."""

    MARKED = torch.tensor([0, 1, 0, 2, 3, 4, 5, 6])
    BETA = 0.1

    def setUp(self):
        torch.manual_seed(0)
        self.head = torch.nn.Parameter(torch.randn(7, 4))
        self.hidden = torch.randn(8, 4)
        self.reference = torch.randn(8, 7)
        self.seen = []

    def logits(self, hidden):
        return hidden @ self.head.T

    def plain_terms(self, student_logits, student_rows, targets, hard_labels, *args, **kwargs):
        self.seen.append((len(hard_labels), [len(rows) for target in targets for rows in target.rows]))
        logp = student_logits(*student_rows).log_softmax(-1)
        cross_entropy = -logp.gather(-1, hard_labels[:, None])[:, 0]
        return torch.stack([cross_entropy, *(torch.ones_like(cross_entropy) for _ in targets)], dim=-1)

    def install(self, with_length: bool = False):
        module = types.SimpleNamespace(projected_distillation_terms=self.plain_terms)
        trainer = StackedLossPartsTest.trainer()
        own = routed.install_own_rollouts(module, trainer, Pieces(), self.BETA)
        if with_length:
            routed.install_length_weight(module, trainer, 0.5)
        routed.install_own_rollout_marks(module, own)
        return module, own

    def targets(self, rows: int = 8):
        teacher = Target(None, lambda hidden: torch.zeros(len(hidden), 7), [self.hidden[:rows]])
        reference = Target(None, lambda rows_: rows_, [self.reference[:rows]])
        return [teacher, reference]

    def first_visit(self):
        """(log-probability, uncertainty share) of the three answer tokens, from the formula of the paper."""
        labels = self.MARKED[:3]
        p = (self.hidden[:3] @ self.head.T).softmax(-1)
        p_y = p[torch.arange(3), labels]
        uncertainty = p_y**2 * (1 - 2 * p_y + (p**2).sum(-1)) * (self.hidden[:3] ** 2).sum(-1)
        return p_y.log().detach(), (uncertainty / uncertainty.mean()).detach()

    def expected(self, support: float, before: torch.Tensor, share: torch.Tensor) -> torch.Tensor:
        """The loss of the three answer tokens for the head as it is now."""
        now = (self.hidden[:3] @ self.head.T).log_softmax(-1)[torch.arange(3), self.MARKED[:3]]
        ratio = (share * (now - before)).sum()
        return support * (2 / self.BETA) * torch.log1p(torch.exp(self.BETA * ratio)) / 3

    def test_the_mark_gives_its_length_and_the_support(self):
        own = routed.OwnRollouts(Pieces(), self.BETA)
        self.assertEqual(own.find(self.MARKED), (5, 0.25))
        self.assertIsNone(own.find(torch.tensor([0, 1, 0, 1, 6])))
        self.assertIsNone(own.find(torch.tensor([2, 3, 4, 5, 0, 6])))
        self.assertEqual(routed.own_rollout_mark(0.25), "".join(Pieces.PIECES[2:6]))

    def test_a_row_without_a_mark_keeps_its_terms(self):
        module, own = self.install()
        labels = torch.tensor([0, 1, 0, 1, 6])
        terms = module.projected_distillation_terms(self.logits, [self.hidden[:5]], self.targets(5), labels, 1.0)
        torch.testing.assert_close(
            terms, self.plain_terms(self.logits, [self.hidden[:5]], self.targets(5), labels, 1.0)
        )
        self.assertEqual(own.rows, 0)

    def test_the_mark_is_cut_off_before_the_other_parts_see_the_row(self):
        module, own = self.install()
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), self.MARKED, 1.0)
        self.assertEqual(self.seen, [(3, [3, 3])])
        self.assertEqual(terms.shape, (8, 3))
        torch.testing.assert_close(terms[3:], torch.zeros(5, 3))
        torch.testing.assert_close(terms[:3, 1:], torch.full((3, 2), 8 / 3))
        self.assertIsNone(own.support)

    def test_the_first_visit_pulls_with_one_and_a_later_visit_by_the_change_since(self):
        module, own = self.install()
        before, share = self.first_visit()
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), self.MARKED, 1.0)
        first = 0.25 * (2 / self.BETA) * torch.log(torch.tensor(2.0)) / 3
        torch.testing.assert_close(terms[:, 0].mean(), first, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(terms[:, 0].mean(), self.expected(0.25, before, share), atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            self.head[0] -= 2.0 * self.hidden[0] / self.hidden[0].square().sum()
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), self.MARKED, 1.0)
        later = self.expected(0.25, before, share)
        self.assertLess(float(later.detach()), float(first))
        torch.testing.assert_close(terms[:, 0].mean(), later, atol=1e-5, rtol=1e-5)
        self.assertEqual((own.rows, own.suppressed, own.later, len(own.first)), (2, 2, 1, 1))
        self.assertLess(own.later_pull, 1.0)

    def test_the_length_weight_acts_on_the_answer_without_its_mark(self):
        module, _ = self.install(with_length=True)
        before, share = self.first_visit()
        module.projected_distillation_terms(self.logits, [self.hidden[:5]], self.targets(5), self.MARKED[:5], 1.0)
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), self.MARKED, 1.0)
        weight = 3**0.5 / ((5**0.5 + 3**0.5) / 2)
        torch.testing.assert_close(
            terms[:, 0].mean(), weight * self.expected(0.25, before, share), atol=1e-5, rtol=1e-5
        )

    def test_the_loss_lowers_the_answer_and_leaves_a_sure_token_alone(self):
        module, _ = self.install()
        with torch.no_grad():
            self.head[0] += 40.0 * self.hidden[2] / self.hidden[2].square().sum()
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), self.MARKED, 1.0)
        hidden = self.hidden.clone().requires_grad_(True)
        terms = module.projected_distillation_terms(self.logits, [hidden], self.targets(), self.MARKED, 1.0)
        terms[:, 0].mean().backward()
        with torch.no_grad():
            before = (self.hidden @ self.head.T).log_softmax(-1)
            after = ((self.hidden - 0.05 * hidden.grad) @ self.head.T).log_softmax(-1)
        change = (after - before)[torch.arange(3), self.MARKED[:3]]
        self.assertLess(float(change[0]), 0.0)
        self.assertLess(float(change[1]), 0.0)
        self.assertLess(float(hidden.grad[2].abs().max()), 1e-6 * float(hidden.grad[:2].abs().max()))
        torch.testing.assert_close(hidden.grad[3:], torch.zeros(5, 4))

    def test_a_question_the_model_never_solved_gives_no_suppression(self):
        module, own = self.install()
        labels = self.MARKED.clone()
        own.tokenizer = types.SimpleNamespace(
            decode=lambda ids, skip_special_tokens=True: Pieces().decode(ids).replace("0.2500", "0.0000")
        )
        terms = module.projected_distillation_terms(self.logits, [self.hidden], self.targets(), labels, 1.0)
        torch.testing.assert_close(terms[:, 0], torch.zeros(8))
        torch.testing.assert_close(terms[:3, 1:], torch.full((3, 2), 8 / 3))
        self.assertEqual((own.rows, own.suppressed), (1, 0))


class RowScalesTest(unittest.TestCase):
    def test_the_matrix_level_and_the_level_within_a_matrix_multiply_to_the_row_scale(self):
        scores, inputs = {"a": np.array([4.0, 16.0]), "b": np.array([0.0, 8.0])}, {"a": 4, "b": 2}
        rows = routed.row_scales(scores, inputs)
        matrix = routed.row_scales(scores, inputs, level="matrix")
        within = routed.row_scales(scores, inputs, level="within")
        np.testing.assert_allclose(matrix["a"], [1.2, 1.2])
        np.testing.assert_allclose(matrix["b"], [0.8, 0.8])
        np.testing.assert_allclose(within["b"], [0.0, 2.0])
        for name in scores:
            np.testing.assert_allclose(matrix[name] * within[name], rows[name])
            self.assertAlmostEqual(float(within[name].mean()), 1.0)
        with self.assertRaises(ValueError):
            routed.row_scales(scores, inputs, level="layer")
        with self.assertRaises(ValueError):
            routed.row_scales({"a": np.array([4.0, 16.0]), "b": np.zeros(2)}, inputs, level="within")

    def test_a_scale_is_the_root_of_the_uncertainty_per_weight_over_the_mean_root(self):
        scales = routed.row_scales({"a": np.array([4.0, 16.0]), "b": np.array([0.0, 8.0])}, {"a": 4, "b": 2})
        np.testing.assert_allclose(scales["a"], [0.8, 1.6])
        np.testing.assert_allclose(scales["b"], [0.0, 1.6])
        self.assertAlmostEqual(float(np.concatenate(list(scales.values())).mean()), 1.0)

    def test_the_rms_unit_keeps_the_size_of_the_whole_update(self):
        scales = routed.row_scales({"a": np.array([4.0, 16.0]), "b": np.array([0.0, 8.0])}, {"a": 4, "b": 2}, "rms")
        every = np.concatenate(list(scales.values()))
        self.assertAlmostEqual(float(np.sqrt(np.square(every).mean())), 1.0)
        np.testing.assert_allclose(scales["a"][1] / scales["a"][0], 2.0)
        with self.assertRaises(ValueError):
            routed.row_scales({"a": np.ones(2)}, {"a": 4}, "median")

    def test_rows_without_uncertainty_anywhere_are_refused(self):
        with self.assertRaises(ValueError):
            routed.row_scales({"a": np.zeros(3)}, {"a": 4})


class ScaledAdapterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = get_peft_model(
            tiny_model(vocab_size=40), LoraConfig(r=3, lora_alpha=6, target_modules=rf".*({V1}|{Q0})")
        )
        self.layers = {name: dict(self.model.named_modules())[f"base_model.model.{name}"] for name in (V1, Q0)}
        for layer in self.layers.values():
            torch.nn.init.normal_(layer.lora_B["default"].weight)
        self.rows = {name: layer.lora_B["default"].weight.shape[0] for name, layer in self.layers.items()}

    def write_rows(self, folder: Path, names=(V1, Q0)) -> Path:
        rng = np.random.default_rng(0)
        path = folder / "rows.npz"
        np.savez(path, **{f"{name}/{ROW_SCORE}": rng.uniform(0.1, 9.0, self.rows[name]) for name in names})
        return path

    def test_the_folded_adapter_gives_the_update_that_trained(self):
        with tempfile.TemporaryDirectory() as folder:
            scales = routed.load_row_scales(self.write_rows(Path(folder)), self.model)
            hidden = {name: torch.randn(5, layer.in_features) for name, layer in self.layers.items()}
            plain = {name: layer(hidden[name]) for name, layer in self.layers.items()}
            runs = routed.install_row_scales(self.model, scales)
            scaled = {name: layer(hidden[name]) for name, layer in self.layers.items()}
            self.assertEqual(runs(), 2)
            self.assertGreater(float((scaled[V1] - plain[V1]).detach().abs().max()), 1e-3)

            tensors = {
                f"base_model.model.{name}.lora_{side}.weight": getattr(layer, f"lora_{side}")[
                    "default"
                ].weight.detach()
                for name, layer in self.layers.items()
                for side in "AB"
            }
            save_file(tensors, Path(folder) / "adapter_model.safetensors")
            self.assertEqual(routed.fold_row_scales(Path(folder), scales), 2)
            saved = load_file(Path(folder) / "adapter_model.safetensors")
            for name, layer in self.layers.items():
                a, b = (saved[f"base_model.model.{name}.lora_{side}.weight"] for side in "AB")
                update = hidden[name] @ (b @ a).T * layer.scaling["default"]
                torch.testing.assert_close(layer.base_layer(hidden[name]) + update, scaled[name], atol=1e-5, rtol=1e-5)
            with self.assertRaises(ValueError):
                routed.fold_row_scales(Path(folder), scales)

    def test_a_folded_adapter_starts_the_next_stage_where_it_ended(self):
        with tempfile.TemporaryDirectory() as folder:
            scales = routed.load_row_scales(self.write_rows(Path(folder)), self.model)
            routed.install_row_scales(self.model, scales)
            hidden = {name: torch.randn(5, layer.in_features) for name, layer in self.layers.items()}
            trained = {name: layer(hidden[name]).detach() for name, layer in self.layers.items()}
            weights = {
                (name, side): getattr(layer, f"lora_{side}")["default"].weight.detach().clone()
                for name, layer in self.layers.items()
                for side in "AB"
            }
            tensors = {f"base_model.model.{name}.lora_{side}.weight": value for (name, side), value in weights.items()}
            save_file(tensors, Path(folder) / "adapter_model.safetensors")
            with self.assertRaises(ValueError):
                routed.load_adapter(self.model, Path(folder), scales)
            routed.fold_row_scales(Path(folder), scales)
            with self.assertRaises(ValueError):
                routed.load_adapter(self.model, Path(folder), None)
            for layer in self.layers.values():
                torch.nn.init.zeros_(layer.lora_B["default"].weight)
                torch.nn.init.normal_(layer.lora_A["default"].weight)
            self.assertEqual(routed.load_adapter(self.model, Path(folder), scales), 2)
            for name, layer in self.layers.items():
                for side in "AB":
                    torch.testing.assert_close(
                        getattr(layer, f"lora_{side}")["default"].weight, weights[(name, side)], atol=1e-6, rtol=1e-5
                    )
                torch.testing.assert_close(layer(hidden[name]), trained[name], atol=1e-5, rtol=1e-5)

    def test_a_plain_adapter_starts_a_scaled_stage_with_its_whole_update(self):
        with tempfile.TemporaryDirectory() as folder:
            hidden = {name: torch.randn(5, layer.in_features) for name, layer in self.layers.items()}
            before = {name: layer(hidden[name]).detach() for name, layer in self.layers.items()}
            tensors = {
                f"base_model.model.{name}.lora_{side}.weight": getattr(layer, f"lora_{side}")[
                    "default"
                ].weight.detach()
                for name, layer in self.layers.items()
                for side in "AB"
            }
            save_file(tensors, Path(folder) / "adapter_model.safetensors")
            scales = routed.load_row_scales(self.write_rows(Path(folder)), self.model)
            routed.install_row_scales(self.model, scales)
            for layer in self.layers.values():
                torch.nn.init.zeros_(layer.lora_B["default"].weight)
            self.assertEqual(routed.load_adapter(self.model, Path(folder), scales, plain=True), 2)
            for name, layer in self.layers.items():
                torch.testing.assert_close(layer(hidden[name]), before[name], atol=1e-5, rtol=1e-5)
            routed.fold_row_scales(Path(folder), scales)
            with self.assertRaises(ValueError):
                routed.load_adapter(self.model, Path(folder), scales, plain=True)

    def test_a_row_file_for_other_matrices_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            routed.load_row_scales(self.write_rows(Path(folder), names=(V1,)), self.model)


if __name__ == "__main__":
    unittest.main()
