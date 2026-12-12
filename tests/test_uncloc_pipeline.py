"""CPU tests for the steps that write the row file of experiment 051: that each step reads what the step before wrote
(traces, token_stats, forks, localize), and that the base config's LoRA pattern names the 238 matrices of the model."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from competition_ft.uncloc import forks, localize, token_stats
from tests.test_uncloc_token_stats import served_episode, tiny_model, tiny_tokenizer
from tests.test_uncloc_traces import BASE_CONFIG, sql_item, sql_row

# Shapes [outputs, inputs] of the seven projections of a Ministral-3-8B layer.
SHAPES = {
    "self_attn.q_proj": [4096, 4096],
    "self_attn.k_proj": [1024, 4096],
    "self_attn.v_proj": [1024, 4096],
    "self_attn.o_proj": [4096, 4096],
    "mlp.gate_proj": [14336, 4096],
    "mlp.up_proj": [14336, 4096],
    "mlp.down_proj": [4096, 14336],
}
BASE_TEXT = BASE_CONFIG.read_text()


def name_of(layer: int, kind: str) -> str:
    return f"model.language_model.layers.{layer}.{kind}"


def module_names() -> list[str]:
    """Every module name of the 8B model a LoRA pattern could meet: the language model's, the vision tower's with
    the same projection names, the projector's and the output matrix."""
    names = [name_of(layer, kind) for layer in range(34) for kind in SHAPES]
    names += [f"model.language_model.layers.{layer}.mlp" for layer in range(34)]
    vision = ("attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj")
    vision += ("feed_forward.gate_proj", "feed_forward.up_proj", "feed_forward.down_proj")
    names += [f"model.vision_tower.transformer.layers.{layer}.{kind}" for layer in range(24) for kind in vision]
    names += ["model.multi_modal_projector.linear_1", "model.multi_modal_projector.linear_2"]
    return [
        *names,
        "model.multi_modal_projector.patch_merger.merging_layer",
        "model.language_model.embed_tokens",
        "lm_head",
    ]


class BaseConfigTest(unittest.TestCase):
    def test_the_base_pattern_matches_all_238_matrices(self):
        base = yaml.safe_load(BASE_TEXT)["lora_target_modules"]
        matched = [name for name in module_names() if re.fullmatch(base, name)]
        self.assertEqual(sorted(matched), sorted(name_of(layer, kind) for layer in range(34) for kind in SHAPES))


class PipelineTest(unittest.TestCase):
    def test_each_step_reads_what_the_step_before_wrote(self):
        tokenizer = tiny_tokenizer()
        model = tiny_model(len(tokenizer))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out, data = Path(folder.name) / "out", Path(folder.name) / "data"
        (out / "traces" / "t1.0").mkdir(parents=True)
        data.mkdir()
        rows = [sql_row("q1"), sql_row("q2"), sql_row("r1", hint="")]
        (data / "diag_opsd_12dom_rehearse.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (data / "train.jsonl").write_text("".join(json.dumps(sql_item(name)) + "\n" for name in ("q1", "q2")))
        for name in ("q1", "q2"):
            episodes = [
                served_episode(model, tokenizer, 0, 0.0, ["probe a", "final b"], task=f"count {name}"),
                served_episode(model, tokenizer, 1, 1.0, ["final c"], task=f"count {name}"),
                served_episode(model, tokenizer, 2, 0.0, ["final d"], task=f"count {name}"),
            ]
            record = {"id": name, "domain": "toy", "temperature": 1.0, "n_drawn": 3, "episodes": episodes}
            (out / "traces" / "t1.0" / f"{name}.json").write_text(json.dumps(record))
        patches = (
            mock.patch.object(token_stats, "load_model", return_value=(model, tokenizer)),
            mock.patch.object(localize, "load_model", return_value=(model, tokenizer)),
            # A random model gives no token p >= 0.05, so the contested condition is lifted here.
            mock.patch.object(forks, "MIN_P", 0.0),
            mock.patch.object(localize, "REHEARSAL_TOKENS", 3),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        model_args = ["--out", str(out), "--data-dir", str(data), "--device", "cpu"]

        self.assertEqual(token_stats.main(model_args), 0)
        self.assertEqual(forks.main(["--out", str(out)]), 0)
        picked = json.loads((out / "forks_summary.json").read_text())["selected"]
        self.assertTrue(all(count > 0 for count in picked.values()), picked)
        self.assertEqual(localize.main(model_args), 0)
        scores = json.loads((out / "scores.json").read_text())
        self.assertEqual(scores["tokens"], picked | {"rehearsal": 3})
        self.assertEqual(scores["domain"], "sql")


if __name__ == "__main__":
    unittest.main()
