"""CPU tests for the random sparse coordinates of experiment 063 v4: the rank-1 budget and its split, the draw, that the
hooked model computes the model with the entries added and trains them with that model's gradients, that only the
entries train, and that the export writes the model the hooks computed."""

import copy
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Mistral3ForConditionalGeneration

from competition_ft.uncloc import lit
from tests.test_uncloc_token_stats import tiny_model

TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def ministral_shapes() -> dict[str, tuple[int, int]]:
    shapes = {}
    for layer in range(34):
        for proj, shape in (("q_proj", (4096, 4096)), ("k_proj", (1024, 4096)), ("v_proj", (1024, 4096)),
                            ("o_proj", (4096, 4096))):  # fmt: skip
            shapes[f"layers.{layer}.self_attn.{proj}"] = shape
        for proj, shape in (("gate_proj", (14336, 4096)), ("up_proj", (14336, 4096)), ("down_proj", (4096, 14336))):
            shapes[f"layers.{layer}.mlp.{proj}"] = shape
    return shapes


def hooked(seed: int = 0, coordinate_seed: int = 7):
    """(plain copy of a tiny model, the same model with frozen LoRA and trained entries, its coordinates)."""
    model = tiny_model(vocab_size=40, seed=seed)
    plain = copy.deepcopy(model)
    wrapped = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0, target_modules=TARGETS))
    return plain, wrapped, lit.install_coordinates(wrapped, coordinate_seed)


def with_entries(plain, coordinates: lit.Coordinates):
    """A copy of `plain` with the coordinates' values added to its weights."""
    model = copy.deepcopy(plain)
    with torch.no_grad():
        for module_name, module in model.named_modules():
            name = lit.matrix_name(module_name)
            if name in coordinates.values:
                flat = module.weight.view(-1)
                flat[coordinates.indices[name]] += coordinates.values[name].to(flat.dtype)
    return model


class BudgetTest(unittest.TestCase):
    def test_ministral_3_8b_trains_as_many_entries_as_a_rank_1_lora_split_by_size(self):
        shapes = ministral_shapes()
        self.assertEqual(len(shapes), 238)
        self.assertEqual(lit.rank1_budget(shapes), 2_785_280)
        counts = lit.coordinate_counts(shapes, 2_785_280)
        self.assertEqual(sum(counts.values()), 2_785_280)
        total = sum(rows * cols for rows, cols in shapes.values())
        for name, (rows, cols) in shapes.items():
            self.assertLess(abs(counts[name] - 2_785_280 * rows * cols / total), 1.0)
        self.assertLessEqual(abs(counts["layers.0.mlp.gate_proj"] - counts["layers.33.mlp.down_proj"]), 1)
        self.assertGreater(counts["layers.0.mlp.gate_proj"], 3 * counts["layers.0.self_attn.q_proj"])

    def test_the_largest_remainders_take_the_entries_left(self):
        self.assertEqual(lit.coordinate_counts({"a": (1, 1), "b": (1, 1), "c": (1, 1)}, 4), {"a": 2, "b": 1, "c": 1})
        self.assertEqual(lit.coordinate_counts({"a": (1, 3), "b": (1, 1)}, 3), {"a": 2, "b": 1})


class DrawTest(unittest.TestCase):
    def test_the_entries_are_distinct_in_range_and_set_by_the_seed_alone(self):
        shapes = {"layers.0.mlp.up_proj": (48, 32), "layers.0.self_attn.q_proj": (32, 32)}
        first, again, other = (lit.draw_coordinates(shapes, seed) for seed in (5, 5, 6))
        for name, (rows, cols) in shapes.items():
            self.assertEqual(len(np.unique(first[name])), len(first[name]))
            self.assertTrue(((first[name] >= 0) & (first[name] < rows * cols)).all())
            np.testing.assert_array_equal(first[name], again[name])
        self.assertFalse(all(np.array_equal(first[name], other[name]) for name in shapes))
        self.assertEqual(sum(map(len, first.values())), lit.rank1_budget(shapes))


class HookTest(unittest.TestCase):
    def setUp(self):
        self.plain, self.model, self.coordinates = hooked()
        self.ids = torch.tensor([[1, 5, 9, 2, 7, 3, 11, 4]])

    def test_every_text_matrix_has_entries_and_they_start_at_zero(self):
        self.assertEqual(len(self.coordinates.values), 14)
        torch.testing.assert_close(self.model(input_ids=self.ids).logits, self.plain(input_ids=self.ids).logits)
        self.assertTrue(all(not value.any() for value in self.coordinates.values.values()))

    def test_the_hooked_model_is_the_model_with_the_entries_added(self):
        torch.manual_seed(1)
        with torch.no_grad():
            for value in self.coordinates.values.values():
                value.normal_(std=0.3)
        expected = with_entries(self.plain, self.coordinates)(input_ids=self.ids).logits
        found = self.model(input_ids=self.ids).logits
        self.assertGreater(float((expected - self.plain(input_ids=self.ids).logits).abs().max()), 1e-2)
        torch.testing.assert_close(found, expected, rtol=1e-4, atol=1e-5)
        self.assertGreater(self.coordinates.calls, 0)

    def test_an_entry_gets_the_gradient_of_its_weight_and_nothing_else_trains(self):
        trained = [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]
        self.assertEqual(len(trained), 14)
        self.assertTrue(all(name.endswith("base_layer.lit_value") for name in trained))
        self.model(input_ids=self.ids).logits.square().mean().backward()
        dense = copy.deepcopy(self.plain).requires_grad_(True)
        dense(input_ids=self.ids).logits.square().mean().backward()
        for module_name, module in dense.named_modules():
            name = lit.matrix_name(module_name)
            if name in self.coordinates.values:
                torch.testing.assert_close(
                    self.coordinates.values[name].grad,
                    module.weight.grad.view(-1)[self.coordinates.indices[name]],
                    rtol=1e-4,
                    atol=1e-7,
                )

    def test_a_lora_that_has_moved_is_refused(self):
        model = get_peft_model(tiny_model(vocab_size=40), LoraConfig(r=2, target_modules=TARGETS))
        with torch.no_grad():
            next(module for module in model.modules() if hasattr(module, "lora_B")).lora_B["default"].weight.fill_(1)
        with self.assertRaises(ValueError):
            lit.install_coordinates(model, 0)


class ExportTest(unittest.TestCase):
    def test_the_export_is_the_model_the_hooks_computed(self):
        plain, model, coordinates = hooked()
        torch.manual_seed(2)
        with torch.no_grad():
            for value in coordinates.values.values():
                value.normal_(std=0.3)
        ids = torch.tensor([[3, 8, 1, 6, 2, 9]])
        with tempfile.TemporaryDirectory() as tmp:
            plain.save_pretrained(Path(tmp) / "model")
            args = types.SimpleNamespace(output_dir=tmp)
            lit.SaveCoordinates(coordinates, 7).on_save(args, types.SimpleNamespace(global_step=12), None)
            saved = Path(tmp) / "checkpoint-12" / lit.COORDINATES_FILE
            self.assertEqual(lit.export(Path(tmp) / "model", saved, Path(tmp) / "out"), 14)
            exported = Mistral3ForConditionalGeneration.from_pretrained(Path(tmp) / "out").eval()
            torch.testing.assert_close(
                exported(input_ids=ids).logits, model(input_ids=ids).logits, rtol=1e-4, atol=1e-5
            )
            before, after = (
                load_file(Path(tmp) / "model" / "model.safetensors"),
                load_file(Path(tmp) / "out" / "model.safetensors"),
            )
            changed = {key for key in before if not torch.equal(before[key], after[key])}
            self.assertEqual({lit.matrix_name(key) for key in changed}, set(coordinates.values))

    def test_a_matrix_missing_from_the_model_is_refused(self):
        _plain, _model, coordinates = hooked()
        coordinates.values.pop("layers.1.mlp.down_proj")
        coordinates.indices["layers.9.mlp.down_proj"] = torch.tensor([0])
        coordinates.shapes["layers.9.mlp.down_proj"] = (32, 48)
        coordinates.values["layers.9.mlp.down_proj"] = torch.nn.Parameter(torch.ones(1))
        with tempfile.TemporaryDirectory() as tmp:
            tiny_model(vocab_size=40).save_pretrained(Path(tmp) / "model")
            coordinates.save(Path(tmp) / "c.safetensors", 7)
            with self.assertRaises(ValueError):
                lit.export(Path(tmp) / "model", Path(tmp) / "c.safetensors", Path(tmp) / "out")


if __name__ == "__main__":
    unittest.main()
