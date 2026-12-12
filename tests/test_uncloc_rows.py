"""CPU tests for the full-update arm of experiment 051: which rows are chosen, the control's rows, and that the adapter
start values make a LoRA change exactly the chosen rows of a matrix."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model

from competition_ft.uncloc import rows
from tests.test_uncloc_select import BASE_CONFIG, model_scores, name_of
from tests.test_uncloc_token_stats import tiny_model

V1, DOWN2, V7 = name_of(1, "self_attn.v_proj"), name_of(2, "mlp.down_proj"), name_of(7, "self_attn.v_proj")


class ChoiceTest(unittest.TestCase):
    def test_the_rows_with_the_largest_values_are_taken_over_all_matrices(self):
        scores = {V1: np.array([0.1, 9.0, 0.2, 7.0]), DOWN2: np.array([8.0, 0.3]), V7: np.array([0.5, 0.4])}
        self.assertEqual(rows.uncertain_rows(scores, 3), {V1: [1, 3], DOWN2: [0]})

    def test_the_control_takes_other_matrices_of_the_same_types_with_as_many_rows(self):
        matrices = [m for m in model_scores() if m["kind"] is not None]
        chosen = {V1: [3, 5, 9], DOWN2: [0]}
        control = rows.random_rows(chosen, matrices, seed=1)
        self.assertFalse(set(control) & set(chosen))
        kinds = {name: next(m["kind"] for m in matrices if m["name"] == name) for name in control}
        self.assertEqual(
            sorted((kind, len(control[name])) for name, kind in kinds.items()),
            [("mlp.down_proj", 1), ("self_attn.v_proj", 3)],
        )
        self.assertEqual(control, rows.random_rows(chosen, matrices, seed=1))

    def test_a_row_counts_as_many_weights_as_its_matrix_has_inputs(self):
        matrices = [m for m in model_scores() if m["kind"] is not None]
        self.assertEqual(rows.row_weights({V1: [0, 1], DOWN2: [5]}, matrices), 2 * 4096 + 14336)


class RowUpdateTest(unittest.TestCase):
    def setUp(self):
        self.target = "model.language_model.layers.1.self_attn.v_proj"
        self.model = get_peft_model(
            tiny_model(vocab_size=40), LoraConfig(r=3, lora_alpha=3, target_modules=rf".*{self.target}")
        )

    def test_training_changes_exactly_the_chosen_rows(self):
        chosen = [2, 5]
        trained = rows.apply_row_update(self.model, {self.target: chosen})
        layer = dict(self.model.named_modules())[f"base_model.model.{self.target}"]
        a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
        self.assertEqual(trained, len(chosen) * a.shape[1])
        self.assertFalse(b.requires_grad)
        self.assertEqual(float((b @ a).detach().abs().sum()), 0.0)
        hidden = torch.randn(4, a.shape[1])
        optimizer = torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad], lr=0.1)
        layer(hidden).square().sum().backward()
        optimizer.step()
        update = (b @ a).detach()
        changed = sorted(update.abs().sum(dim=1).nonzero().flatten().tolist())
        self.assertEqual(changed, chosen)
        self.assertTrue((update[chosen] != 0).all())

    def test_a_rank_below_the_number_of_rows_or_another_matrix_is_refused(self):
        with self.assertRaisesRegex(ValueError, "lora_r >= 4"):
            rows.apply_row_update(self.model, {self.target: [0, 1, 2, 3]})
        with self.assertRaisesRegex(ValueError, "the rows name"):
            rows.apply_row_update(self.model, {"model.language_model.layers.0.self_attn.v_proj": [0]})

    def test_a_scale_other_than_1_is_refused(self):
        model = get_peft_model(
            tiny_model(vocab_size=40), LoraConfig(r=3, lora_alpha=6, target_modules=rf".*{self.target}")
        )
        with self.assertRaisesRegex(ValueError, "lora_alpha = lora_r"):
            rows.apply_row_update(model, {self.target: [0]})


class MainTest(unittest.TestCase):
    def test_main_writes_the_rows_and_configs_of_both_arms(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            matrices = model_scores()
            (out / "scores.json").write_text(json.dumps({"domain": "sql", "matrices": matrices}))
            arrays = {}
            for matrix in matrices:
                if matrix["kind"] is not None:
                    values = np.full(matrix["shape"][0], 0.01)
                    if matrix["name"] == V1:
                        values[[4, 6, 8]] = 5.0
                    if matrix["name"] == DOWN2:
                        values[1] = 4.0
                    arrays[f"{matrix['name']}/{rows.ROW_SCORE}"] = values
            np.savez(out / "rows.npz", **arrays)
            argv = ["--out", str(out), "--count", "4", "--base-config", str(BASE_CONFIG)]
            self.assertEqual(rows.main([*argv, "--configs-dir", str(out / "configs"), "--learning-rates", "3e-5"]), 0)
            selection = json.loads((out / "rows_selection.json").read_text())
            self.assertEqual(list(selection["arms"]), ["UF4-sql", "RF4-sql"])
            arm = selection["arms"]["UF4-sql"]
            self.assertEqual((arm["rows"], arm["lora_r"]), ({V1: 3, DOWN2: 1}, 3))
            self.assertEqual(arm["weights"], 3 * 4096 + 14336)
            self.assertEqual(json.loads((out / "configs" / arm["rows_file"]).read_text()), {V1: [4, 6, 8], DOWN2: [1]})
            config = yaml.safe_load((out / "configs" / "051-uncloc-UF4-sql-lr3e-5.yaml").read_text())
            self.assertEqual((config["lora_r"], config["lora_alpha"], config["learning_rate"]), (3, 3, 3e-5))
            base = yaml.safe_load(BASE_CONFIG.read_text())
            self.assertEqual(config["dataset"], base["dataset"])
            self.assertEqual(selection["arms"]["RF4-sql"]["weights"], arm["weights"])


if __name__ == "__main__":
    unittest.main()
