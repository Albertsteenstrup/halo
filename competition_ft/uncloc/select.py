"""Step 5: take the 8 best-ranked matrices of step 4 and 8 random ones of the same types, and write one Halo config
per arm and learning rate: the 036 config with only the LoRA placement, rank, rate and names changed.

    python -m competition_ft.uncloc.select --out OUT     # reads OUT/scores.json, writes OUT/selection.json and configs
"""

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from competition_ft.uncloc import matrices
from competition_ft.uncloc.artifacts import LOG_FORMAT, write_atomic, write_json
from competition_ft.uncloc.domains import DOMAINS

logger = logging.getLogger(__name__)

MATRICES = 8
LORA_RANK = 8
LORA_ALPHA = 16
# Rule line 1 of the experiment: an arm trains at most this share of the base recipe's parameters.
MAX_SHARE = 0.02
BASE_CONFIG = Path("competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml")
CONFIG_PREFIX = "051-uncloc"

Matrix = dict[str, Any]


def best_matrices(scores: list[Matrix]) -> list[Matrix]:
    """The `MATRICES` best-ranked LoRA-able matrices, best first."""
    by_name = {matrix["name"]: matrix for matrix in scores}
    ranked = matrices.rank_matrices(scores)
    if len(ranked) < MATRICES:
        raise ValueError(f"the scores rank {len(ranked)} matrices and an arm needs {MATRICES}")
    return [by_name[name] for name in ranked[:MATRICES]]


def most_uncertain(scores: list[Matrix], rule: str, layers: int) -> list[Matrix]:
    """The matrices that hold the most epistemic uncertainty on the wrong-branch tokens: the `MATRICES` highest
    (`uncertainty`), or every LoRA-able matrix of the `layers` highest layers (`layers`)."""
    by_name = {matrix["name"]: matrix for matrix in scores}
    if rule == "uncertainty":
        return [by_name[name] for name in matrices.uncertain_matrices(scores)[:MATRICES]]
    top = set(matrices.uncertain_layers(scores)[:layers])
    return [matrix for matrix in scores if matrix["kind"] is not None and matrix["layer"] in top]


def random_control(scores: list[Matrix], chosen: list[Matrix], seed: int) -> list[Matrix]:
    """As many random LoRA-able matrices of each type as `chosen` holds, none of them in `chosen`."""
    taken = {matrix["name"] for matrix in chosen}
    rng = random.Random(seed)
    control = []
    for kind, count in sorted(Counter(matrix["kind"] for matrix in chosen).items()):
        pool = sorted((m for m in scores if m["kind"] == kind and m["name"] not in taken), key=lambda m: m["name"])
        if len(pool) < count:
            raise ValueError(f"only {len(pool)} {kind} matrices are left for a control that needs {count}")
        control += rng.sample(pool, count)
    return sorted(control, key=lambda matrix: (matrix["layer"], matrix["kind"]))


def target_regex(chosen: list[Matrix], names: list[str]) -> str:
    """The `lora_target_modules` pattern that matches the modules of `chosen` in full and no other of `names`."""
    places = sorted((matrix["layer"], matrix["kind"]) for matrix in chosen)
    pattern = (
        r".*language_model\.layers\.(?:" + "|".join(rf"{layer}\.{re.escape(kind)}" for layer, kind in places) + ")"
    )
    matched = sorted(name for name in names if re.fullmatch(pattern, name))
    if matched != sorted(matrix["name"] for matrix in chosen):
        raise ValueError(f"{pattern} matches {matched}, not the {len(chosen)} chosen matrices")
    return pattern


def lora_parameters(chosen: list[Matrix], rank: int) -> int:
    """Trainable parameters of a rank-`rank` LoRA on `chosen`: rank x (inputs + outputs) per matrix."""
    return sum(rank * sum(matrix["shape"]) for matrix in chosen)


def rate_text(rate: float) -> str:
    """`rate` as YAML reads a float: a mantissa with a decimal point and a signed exponent, like 3.0e-05."""
    mantissa, exponent = f"{rate:.6e}".split("e")
    mantissa = mantissa.rstrip("0")
    text = f"{mantissa}{'0' if mantissa.endswith('.') else ''}e{exponent}"
    if float(text) != rate:
        raise ValueError(f"learning rate {rate!r} needs more than 7 digits")
    return text


def rate_label(rate: float) -> str:
    """`rate` as it goes into a file name: 3e-5."""
    mantissa, exponent = rate_text(rate).split("e")
    return f"{mantissa.removesuffix('.0')}e{int(exponent)}"


def arm_config(
    base_text: str,
    arm: str,
    pattern: str,
    rate: float,
    dataset: str | None,
    model: str | None = None,
    rank: int = LORA_RANK,
    alpha: int = LORA_ALPHA,
) -> tuple[str, str]:
    """(name, YAML text) of one arm at one learning rate: `base_text` with a new header and new values for the LoRA
    pattern, rank, alpha, rate, output folder and run name, and for the dataset and the model to start from when
    given. Every other line stays as it is; raises when the text does not parse to exactly that change."""
    name = f"{CONFIG_PREFIX}-{arm}-lr{rate_label(rate)}"
    values = {
        "lora_target_modules": (pattern, f"'{pattern}'"),
        "lora_r": (rank, str(rank)),
        "lora_alpha": (alpha, str(alpha)),
        "learning_rate": (rate, rate_text(rate)),
        "output_dir": (f"checkpoints/{name}", f"checkpoints/{name}"),
        "run_name": (name, name),
    }
    if dataset is not None:
        values["dataset"] = (dataset, dataset)
    if model is not None:
        values["model_name_or_path"] = (model, model)
    header, _, body = base_text.partition("\n\n")
    if not all(line.startswith("#") for line in header.splitlines()):
        raise ValueError("the base config does not start with a comment block and a blank line")
    for key, (_, written) in values.items():
        body, count = re.subn(rf"^{key}:.*$", lambda _, line=f"{key}: {written}": line, body, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"the base config holds {count} lines for {key}, not 1")
    changed = ", ".join(values)
    text = (
        f"# Experiment 051, arm {arm}: the 036 recipe with a rank-{rank} LoRA on a few matrices of the language model.\n"
        f"# Runs with: scripts/training/distillation/self_distill.py competition_ft/configs/{name}.yaml\n"
        f"# Differs from {BASE_CONFIG.name} only in: {changed}.\n"
        f"# Written by python -m competition_ft.uncloc.select from the matrix scores of competition_ft.uncloc.localize.\n"
        f"# Pass the training seed at launch, with its own names: --seed=1001 --output_dir=checkpoints/{name}-s1001"
        f" --run_name={name}-s1001\n"
        f"# Override --report_to=none for offline judge reruns.\n\n{body}"
    )
    wanted = yaml.safe_load(base_text) | {key: value for key, (value, _) in values.items()}
    if yaml.safe_load(text) != wanted:
        raise ValueError(f"the config of {name} does not read back as the base config with {changed} changed")
    return name, text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write the Halo configs that train the chosen matrices.")
    parser.add_argument("--out", type=Path, required=True, help="Folder of the run: reads OUT/scores.json.")
    parser.add_argument("--dataset", default=None, help="Dataset of the configs, when it is not the base config's.")
    parser.add_argument(
        "--model", default=None, help="Model the configs start from, when it is not the base config's."
    )
    parser.add_argument("--tag", default="", help="Added to the arm names: c gives U8c and R8c.")
    parser.add_argument(
        "--rule",
        choices=("agreement", "uncertainty", "layers"),
        default="agreement",
        help="How the U arm is chosen: uncertainty share x agreement (default), the 8 most uncertain matrices, or "
        "every matrix of the most uncertain layers.",
    )
    parser.add_argument("--layers", type=int, default=2, help="Layers of the U arm under --rule layers.")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4])
    parser.add_argument("--seed", type=int, default=51, help="Seed of the random control.")
    parser.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--configs-dir", type=Path, default=BASE_CONFIG.parent)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    scores = json.loads((args.out / "scores.json").read_text(encoding="utf-8"))
    domain = scores["domain"]
    if DOMAINS[domain].rows_file is None and args.dataset is None:
        parser.error(f"the base config trains on other rows than the {domain} ones: pass --dataset")
    base_text = args.base_config.read_text(encoding="utf-8")
    base = yaml.safe_load(base_text)
    names = [matrix["name"] for matrix in scores["matrices"]]
    base_matrices = [m for m in scores["matrices"] if re.fullmatch(base["lora_target_modules"], m["name"])]
    base_parameters = lora_parameters(base_matrices, base["lora_r"])

    selection: dict[str, Any] = {}
    if args.rule == "agreement":
        chosen = best_matrices(scores["matrices"])
    else:
        chosen = most_uncertain(scores["matrices"], args.rule, args.layers)
    control = random_control(scores["matrices"], chosen, args.seed)
    size = f"{len(chosen) if args.rule == 'layers' else 8}{args.tag}"
    arms = {f"U{size}-{domain}": chosen, f"R{size}-{domain}": control}
    selection["rule"] = args.rule
    selection |= {"domain": domain, "seed": args.seed, "base_config": args.base_config.name}
    selection |= {"base_matrices": len(base_matrices), "base_trainable_parameters": base_parameters, "arms": {}}
    for arm, picked in arms.items():
        pattern = target_regex(picked, names)
        parameters = lora_parameters(picked, LORA_RANK)
        configs = []
        for rate in args.learning_rates:
            name, text = arm_config(base_text, arm, pattern, rate, args.dataset, args.model)
            write_atomic(
                args.configs_dir / f"{name}.yaml", lambda handle, text=text: handle.write(text.encode("utf-8"))
            )
            configs.append(f"{name}.yaml")
        selection["arms"][arm] = {
            "matrices": picked,
            "lora_target_modules": pattern,
            "trainable_parameters": parameters,
            "share_of_base_trainable_parameters": parameters / base_parameters,
            "within_parameter_rule": parameters <= MAX_SHARE * base_parameters,
            "configs": configs,
        }
        logger.info(
            "%s: %s; %d trainable parameters = %.2f%% of the base recipe's %d (the rule allows %.0f%%); configs %s",
            arm, [matrix["name"] for matrix in picked], parameters, 100 * parameters / base_parameters,
            base_parameters, 100 * MAX_SHARE, configs,
        )  # fmt: skip
    write_json(args.out / "selection.json", selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
