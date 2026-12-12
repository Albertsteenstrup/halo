"""CPU tests for experiments 052 to 063: the confidence gate and the opening tags in the loss terms, the parts
argument, the row scales, and that a folded adapter gives the same update as the scaled one that trained and starts a
next stage there."""

import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

from competition_ft.uncloc import routed
from competition_ft.uncloc.artifacts import ROW_SCORE
from tests.test_uncloc_token_stats import tiny_model

V1 = "model.language_model.layers.1.self_attn.v_proj"
Q0 = "model.language_model.layers.0.self_attn.q_proj"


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

    def test_the_full_logits_loss_is_refused(self):
        trainer = types.SimpleNamespace(
            use_chunked_distillation_loss=False, sdpg=types.SimpleNamespace(sdpg_beta_base=1.0)
        )
        with self.assertRaises(ValueError):
            routed.install_confidence_gate(types.SimpleNamespace(projected_distillation_terms=None), trainer, 0.1)


class LossPartsTest(unittest.TestCase):
    def test_the_parts_argument(self):
        self.assertEqual(routed.loss_parts("drop:0.1"), {"drop": 0.1})
        self.assertEqual(routed.loss_parts("drop:0.1,opening,lit"), {"drop": 0.1, "opening": 1.0, "lit": 1.0})
        for text in ("drop:0.1,drop:0.2", "0", "0.5", "focal:2", "anchor", "wsd:0.1", "tokens:0.5", "length:0.5"):
            with self.assertRaises(ValueError):
                routed.loss_parts(text)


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
