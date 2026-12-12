"""CPU tests for step 5 of experiment 051: the chosen and the random matrices, the LoRA pattern against the module
names of the model (and against PEFT on a random 2-layer model built here), the parameter count and the configs."""

import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import yaml
from peft import LoraConfig, get_peft_model

from competition_ft.uncloc import forks, localize, matrices, select, token_stats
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
CHANGED = {"lora_target_modules", "lora_r", "lora_alpha", "learning_rate", "output_dir", "run_name"}
BASE_TEXT = BASE_CONFIG.read_text()


def name_of(layer: int, kind: str) -> str:
    return f"model.language_model.layers.{layer}.{kind}"


def model_scores(
    layers: int = 34, best: tuple[tuple[int, str], ...] = (), sensitive: tuple[tuple[int, str], ...] = ()
) -> list[dict]:
    """Scores for every parameter of a language model with `layers` layers: the matrices in `best` rank first, in
    that order, and those in `sensitive` have the highest general sensitivity."""
    scores = []
    for layer in range(layers):
        for kind, shape in SHAPES.items():
            place = (layer, kind)
            share = 100.0 - best.index(place) if place in best else 1.0 + layer / 100
            scores.append(
                {
                    "name": name_of(layer, kind), "layer": layer, "kind": kind, "shape": shape,
                    "uncertainty_share": share, "agreement": 2.0,
                    "general_sensitivity": 50.0 if place in sensitive else 0.001 if place in best else 1.0,
                }
            )  # fmt: skip
        for norm in ("input_layernorm", "post_attention_layernorm"):
            scores.append(
                {"name": f"model.language_model.layers.{layer}.{norm}", "layer": None, "kind": None, "shape": [4096]}
            )
    for other in ("model.language_model.embed_tokens", "model.language_model.norm", "lm_head"):
        scores.append({"name": other, "layer": None, "kind": None, "shape": [131072, 4096]})
    return scores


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


BEST = (
    (3, "mlp.up_proj"), (13, "mlp.up_proj"), (33, "self_attn.q_proj"), (3, "self_attn.v_proj"),
    (30, "mlp.down_proj"), (1, "mlp.gate_proj"), (23, "self_attn.o_proj"), (0, "self_attn.k_proj"),
)  # fmt: skip


class ChoiceTest(unittest.TestCase):
    def test_the_arm_is_the_8_best_ranked_matrices(self):
        scores = model_scores(best=BEST)
        chosen = select.best_matrices(scores)
        self.assertEqual([(m["layer"], m["kind"]) for m in chosen], list(BEST))

    def test_a_matrix_in_the_most_sensitive_quarter_is_passed_over(self):
        sensitive = (BEST[0], BEST[4])
        chosen = select.best_matrices(model_scores(best=BEST, sensitive=sensitive))
        places = [(m["layer"], m["kind"]) for m in chosen]
        self.assertEqual(places[:6], [place for place in BEST if place not in sensitive])
        self.assertEqual(len(places), 8)
        self.assertFalse(set(places) & set(sensitive))

    def test_too_few_ranked_matrices_stop_the_choice(self):
        with self.assertRaisesRegex(ValueError, "needs 8"):
            select.best_matrices(model_scores(layers=1))

    def test_the_control_has_the_same_types_and_none_of_the_chosen(self):
        scores = model_scores(best=BEST)
        chosen = select.best_matrices(scores)
        control = select.random_control(scores, chosen, seed=51)
        self.assertEqual(Counter(m["kind"] for m in control), Counter(m["kind"] for m in chosen))
        self.assertEqual(len({m["name"] for m in control}), 8)
        self.assertFalse({m["name"] for m in control} & {m["name"] for m in chosen})
        self.assertTrue(all(matrices.lora_matrix(m["name"]) for m in control))
        self.assertEqual(control, select.random_control(scores, chosen, seed=51))
        self.assertNotEqual(control, select.random_control(scores, chosen, seed=52))

    def test_the_control_draws_from_every_layer(self):
        scores = model_scores(best=BEST)
        chosen = select.best_matrices(scores)
        layers = {m["layer"] for seed in range(200) for m in select.random_control(scores, chosen, seed)}
        self.assertEqual(layers, set(range(34)))

    def test_a_control_with_no_matrix_left_of_a_type_is_refused(self):
        scores = model_scores(layers=2)
        chosen = [m for m in scores if m["kind"] == "mlp.up_proj"]
        with self.assertRaisesRegex(ValueError, "mlp.up_proj"):
            select.random_control(scores, chosen, seed=1)


class PatternTest(unittest.TestCase):
    def test_the_pattern_matches_the_chosen_modules_and_no_other(self):
        scores = model_scores(best=BEST)
        chosen = select.best_matrices(scores)
        pattern = select.target_regex(chosen, [m["name"] for m in scores])
        matched = {name for name in module_names() if re.fullmatch(pattern, name)}
        self.assertEqual(matched, {name_of(layer, kind) for layer, kind in BEST})
        self.assertIsNone(re.fullmatch(pattern, name_of(3, "mlp.up_proj") + ".lora_A"))
        self.assertIsNotNone(re.fullmatch(pattern, "base_model.model." + name_of(3, "mlp.up_proj")))
        self.assertEqual(yaml.safe_load(f"p: '{pattern}'")["p"], pattern)

    def test_the_base_pattern_matches_all_238_matrices(self):
        base = yaml.safe_load(BASE_TEXT)["lora_target_modules"]
        matched = [name for name in module_names() if re.fullmatch(base, name)]
        self.assertEqual(sorted(matched), sorted(name_of(layer, kind) for layer in range(34) for kind in SHAPES))

    def test_a_pattern_that_would_match_another_module_is_refused(self):
        scores = model_scores(layers=2)
        twin = dict(scores[0], name="other.language_model.layers.0.self_attn.q_proj")
        with self.assertRaisesRegex(ValueError, "not the 1 chosen"):
            select.target_regex([scores[0]], [m["name"] for m in scores] + [twin["name"]])

    def test_peft_trains_exactly_the_chosen_matrices(self):
        model = tiny_model(vocab_size=40)
        scores = [
            {"name": name.removesuffix(".weight"), "shape": list(parameter.shape)}
            for name, parameter in model.named_parameters()
            if "vision_tower" not in name and "multi_modal_projector" not in name
        ]
        for score in scores:
            layer, kind = matrices.lora_matrix(score["name"]) or (None, None)
            score |= {"layer": layer, "kind": kind}
        chosen = [
            s
            for s in scores
            if (s["layer"], s["kind"]) in {(0, "mlp.up_proj"), (1, "self_attn.q_proj"), (1, "mlp.down_proj")}
        ]
        self.assertEqual(len(chosen), 3)
        pattern = select.target_regex(chosen, [score["name"] for score in scores])
        peft_model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=pattern))
        trained = {name: p.numel() for name, p in peft_model.named_parameters() if p.requires_grad}
        modules = {name.removeprefix("base_model.model.").split(".lora_")[0] for name in trained}
        self.assertEqual(modules, {score["name"] for score in chosen})
        self.assertEqual(sum(trained.values()), select.lora_parameters(chosen, 8))


class ParameterCountTest(unittest.TestCase):
    def test_counts_of_the_8b_model(self):
        scores = model_scores()
        every = [m for m in scores if m["kind"]]
        self.assertEqual(len(every), 238)
        self.assertEqual(select.lora_parameters(every, 32), 89_128_960)
        mlp = [m for m in every if m["kind"].startswith("mlp.")][:8]
        self.assertEqual(select.lora_parameters(mlp, 8), 1_179_648)
        attention = [m for m in every if m["kind"] in ("self_attn.k_proj", "self_attn.v_proj")][:8]
        self.assertEqual(select.lora_parameters(attention, 8), 8 * 8 * 5120)
        self.assertLess(select.lora_parameters(mlp, 8), select.MAX_SHARE * 89_128_960)


class RateTest(unittest.TestCase):
    def test_a_rate_is_written_as_a_yaml_float_and_named_in_short(self):
        for rate, text, label in (
            (3e-5, "3.0e-05", "3e-5"),
            (1e-4, "1.0e-04", "1e-4"),
            (3e-4, "3.0e-04", "3e-4"),
            (2.5e-5, "2.5e-05", "2.5e-5"),
        ):
            self.assertEqual((select.rate_text(rate), select.rate_label(rate)), (text, label))
            self.assertEqual(yaml.safe_load(f"learning_rate: {text}")["learning_rate"], rate)
        with self.assertRaisesRegex(ValueError, "digits"):
            select.rate_text(1.23456789e-5)


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.pattern = r".*language_model\.layers\.(?:3\.mlp\.up_proj|13\.self_attn\.q_proj)"

    def test_only_the_listed_keys_differ_from_the_036_config(self):
        base = yaml.safe_load(BASE_TEXT)
        name, text = select.arm_config(BASE_TEXT, "U8-sql", self.pattern, 1e-4, None)
        config = yaml.safe_load(text)
        self.assertEqual(name, "051-uncloc-U8-sql-lr1e-4")
        self.assertEqual({key for key in base.keys() | config.keys() if base.get(key) != config.get(key)}, CHANGED)
        self.assertEqual(list(config), list(base))
        self.assertEqual((config["lora_r"], config["lora_alpha"], config["learning_rate"]), (8, 16, 1e-4))
        self.assertEqual(config["lora_target_modules"], self.pattern)
        self.assertEqual((config["output_dir"], config["run_name"]), (f"checkpoints/{name}", name))
        self.assertEqual((config["dataset"], config["seed"], config["num_train_epochs"]), (base["dataset"], 42, 3.0))

    def test_every_other_line_of_the_body_is_kept(self):
        _, text = select.arm_config(BASE_TEXT, "R8-sql", self.pattern, 3e-5, None)
        old, new = (body.partition("\n\n")[2].splitlines() for body in (BASE_TEXT, text))
        self.assertEqual(len(old), len(new))
        differing = {line.split(":")[0] for line, other in zip(old, new, strict=True) if line != other}
        self.assertEqual(differing, CHANGED - {"learning_rate"})
        header = text.partition("\n\n")[0].splitlines()
        self.assertTrue(all(line.startswith("# ") for line in header))
        self.assertIn("competition_ft/configs/051-uncloc-R8-sql-lr3e-5.yaml", header[1])
        self.assertIn("--report_to=none", header[-1])

    def test_a_math_config_also_names_its_dataset(self):
        base = yaml.safe_load(BASE_TEXT)
        name, text = select.arm_config(BASE_TEXT, "U8-math", self.pattern, 3e-5, "someone/math-rows:mix@train")
        config = yaml.safe_load(text)
        self.assertEqual(name, "051-uncloc-U8-math-lr3e-5")
        self.assertEqual(config["dataset"], "someone/math-rows:mix@train")
        self.assertEqual(
            {key for key in base if base[key] != config[key]}, (CHANGED - {"learning_rate"}) | {"dataset"}
        )

    def test_a_base_config_without_a_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, "0 lines for lora_alpha"):
            select.arm_config(BASE_TEXT.replace("lora_alpha: 64\n", ""), "U8-sql", self.pattern, 3e-5, None)


class RunTest(unittest.TestCase):
    def run_select(self, domain: str, *extra: str) -> tuple[Path, dict]:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        (out / "scores.json").write_text(json.dumps({"domain": domain, "matrices": model_scores(best=BEST)}))
        argv = ["--out", str(out), "--base-config", str(BASE_CONFIG), "--configs-dir", str(out / "configs"), *extra]
        self.assertEqual(select.main(argv), 0)
        return out, json.loads((out / "selection.json").read_text())

    def test_sql_gives_two_arms_at_three_rates(self):
        out, selection = self.run_select("sql")
        files = sorted(path.name for path in (out / "configs").iterdir())
        expected = sorted(
            f"051-uncloc-{arm}-sql-lr{rate}.yaml" for arm in ("U8", "R8") for rate in ("3e-5", "1e-4", "3e-4")
        )
        self.assertEqual(files, expected)
        self.assertEqual(list(selection["arms"]), ["U8-sql", "R8-sql"])
        self.assertEqual((selection["base_matrices"], selection["base_trainable_parameters"]), (238, 89_128_960))
        chosen = selection["arms"]["U8-sql"]
        self.assertEqual([(m["layer"], m["kind"]) for m in chosen["matrices"]], list(BEST))
        expected_parameters = 8 * sum(sum(SHAPES[kind]) for _, kind in BEST)
        self.assertEqual(chosen["trainable_parameters"], expected_parameters)
        self.assertEqual(selection["arms"]["R8-sql"]["trainable_parameters"], expected_parameters)
        self.assertAlmostEqual(chosen["share_of_base_trainable_parameters"], expected_parameters / 89_128_960)
        self.assertTrue(chosen["within_parameter_rule"])
        for arm in selection["arms"].values():
            for file in arm["configs"]:
                config = yaml.safe_load((out / "configs" / file).read_text())
                self.assertEqual(config["lora_target_modules"], arm["lora_target_modules"])
                matched = [name for name in module_names() if re.fullmatch(config["lora_target_modules"], name)]
                self.assertEqual(sorted(matched), sorted(m["name"] for m in arm["matrices"]))

    def test_the_same_scores_and_seed_give_the_same_files(self):
        first_out, first = self.run_select("sql")
        second_out, second = self.run_select("sql")
        self.assertEqual(first, second)
        for path in (first_out / "configs").iterdir():
            self.assertEqual(path.read_bytes(), (second_out / "configs" / path.name).read_bytes())
        _, other = self.run_select("sql", "--seed", "7")
        self.assertEqual(other["arms"]["U8-sql"], first["arms"]["U8-sql"])
        self.assertNotEqual(other["arms"]["R8-sql"]["matrices"], first["arms"]["R8-sql"]["matrices"])

    def test_a_second_pass_names_its_model_its_rows_and_its_arms(self):
        out, selection = self.run_select(
            "sql", "--model", "runs/merged", "--dataset", "runs/second_pass_rows.jsonl", "--tag", "c",
            "--learning-rates", "1e-4",
        )  # fmt: skip
        self.assertEqual(list(selection["arms"]), ["U8c-sql", "R8c-sql"])
        first = yaml.safe_load(
            select.arm_config(BASE_TEXT, "U8c-sql", selection["arms"]["U8c-sql"]["lora_target_modules"], 1e-4, None)[1]
        )
        second = yaml.safe_load((out / "configs" / "051-uncloc-U8c-sql-lr1e-4.yaml").read_text())
        self.assertEqual({key for key in first if first[key] != second[key]}, {"dataset", "model_name_or_path"})
        self.assertEqual(
            (second["model_name_or_path"], second["dataset"]), ("runs/merged", "runs/second_pass_rows.jsonl")
        )

    def test_the_uncertainty_rule_takes_the_matrices_with_the_largest_gradient_on_wrong_branch_tokens(self):
        scores = model_scores(best=BEST)
        loud = [
            ("model.language_model.layers.2.mlp.down_proj", 900.0),
            ("model.language_model.layers.1.self_attn.v_proj", 800.0),
        ]
        for matrix in scores:
            matrix["mean_squared_gradient"] = {
                "wrong_branch": dict(loud).get(matrix["name"], 1.0 + (matrix["layer"] or 0) / 100)
            }
        chosen = select.most_uncertain(scores, "uncertainty", layers=2)
        self.assertEqual([m["name"] for m in chosen[:2]], [name for name, _ in loud])
        self.assertEqual(len(chosen), select.MATRICES)
        self.assertEqual({m["layer"] for m in chosen[2:]}, {33})  # the next largest values sit in the last layer
        in_layers = select.most_uncertain(scores, "layers", layers=2)
        self.assertEqual({m["layer"] for m in in_layers}, {2, 1})
        self.assertEqual(len(in_layers), 14)

    def test_an_arm_is_named_by_its_number_of_matrices(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        scores = model_scores(best=BEST)
        for matrix in scores:
            matrix["mean_squared_gradient"] = {"wrong_branch": 1.0 + (matrix["layer"] in (4, 7))}
        (out / "scores.json").write_text(json.dumps({"domain": "sql", "matrices": scores}))
        argv = ["--out", str(out), "--base-config", str(BASE_CONFIG), "--configs-dir", str(out / "configs")]
        self.assertEqual(select.main([*argv, "--rule", "layers", "--tag", "l", "--learning-rates", "1e-4"]), 0)
        selection = json.loads((out / "selection.json").read_text())
        self.assertEqual((selection["rule"], list(selection["arms"])), ("layers", ["U14l-sql", "R14l-sql"]))
        self.assertEqual({m["layer"] for m in selection["arms"]["U14l-sql"]["matrices"]}, {4, 7})

    def test_math_needs_its_dataset_and_reuses_one_rate(self):
        with self.assertRaises(SystemExit):
            self.run_select("math")
        out, selection = self.run_select(
            "math", "--dataset", "someone/math-rows:mix@train", "--learning-rates", "1e-4"
        )
        files = sorted(path.name for path in (out / "configs").iterdir())
        self.assertEqual(files, ["051-uncloc-R8-math-lr1e-4.yaml", "051-uncloc-U8-math-lr1e-4.yaml"])
        self.assertEqual(list(selection["arms"]), ["U8-math", "R8-math"])
        sql = yaml.safe_load(
            select.arm_config(BASE_TEXT, "U8-sql", selection["arms"]["U8-math"]["lora_target_modules"], 1e-4, None)[1]
        )
        math = yaml.safe_load((out / "configs" / "051-uncloc-U8-math-lr1e-4.yaml").read_text())
        self.assertEqual({key for key in sql if sql[key] != math[key]}, {"dataset", "output_dir", "run_name"})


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
            mock.patch.object(select, "MATRICES", 1),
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
        self.assertEqual(
            select.main(["--out", str(out), "--base-config", str(BASE_CONFIG), "--configs-dir", str(out / "configs")]),
            0,
        )
        selection = json.loads((out / "selection.json").read_text())
        best = next(matrix for matrix in scores["matrices"] if matrix["rank"] == 1)
        chosen, control = selection["arms"]["U8-sql"], selection["arms"]["R8-sql"]
        self.assertEqual([matrix["name"] for matrix in chosen["matrices"]], [best["name"]])
        self.assertEqual(control["matrices"][0]["kind"], best["kind"])
        self.assertNotEqual(control["matrices"][0]["layer"], best["layer"])
        self.assertEqual(len(list((out / "configs").iterdir())), 6)


if __name__ == "__main__":
    unittest.main()
