"""The full-update arm of experiment 051: the output rows that hold the most epistemic uncertainty on the wrong-branch
tokens, the random rows of its control, and the adapter start values that make a LoRA a full update of those rows.

    python -m competition_ft.uncloc.rows --out OUT     # reads OUT/rows.npz and OUT/scores.json, writes rows and configs
"""

import argparse
import json
import logging
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from competition_ft.uncloc import select
from competition_ft.uncloc.artifacts import LOG_FORMAT, write_atomic, write_json

logger = logging.getLogger(__name__)

ROW_SCORE = "wrong_branch_squared_gradient"
ROWS = 150

Rows = dict[str, list[int]]


def uncertain_rows(row_scores: Mapping[str, np.ndarray], count: int) -> Rows:
    """{matrix: row indices} of the `count` rows with the largest uncertainty over all matrices."""
    names = sorted(row_scores)
    values = np.concatenate([row_scores[name] for name in names])
    owner = np.concatenate([np.full(len(row_scores[name]), index) for index, name in enumerate(names)])
    first = np.cumsum([0, *(len(row_scores[name]) for name in names)])
    rows: Rows = {}
    for flat in np.argsort(-values, kind="stable")[:count]:
        rows.setdefault(names[owner[flat]], []).append(int(flat - first[owner[flat]]))
    return {name: sorted(indices) for name, indices in sorted(rows.items())}


def random_rows(chosen: Rows, matrices: list[dict[str, Any]], seed: int) -> Rows:
    """For every matrix of `chosen`, another matrix of the same type that is not in `chosen`, with as many rows drawn
    at random."""
    by_name = {matrix["name"]: matrix for matrix in matrices}
    picked = [by_name[name] for name in chosen]
    control = select.random_control(matrices, picked, seed)
    rng = random.Random(seed)
    rows: Rows = {}
    for kind in sorted({matrix["kind"] for matrix in picked}):
        ours = sorted((m["name"] for m in picked if m["kind"] == kind), key=lambda name: -len(chosen[name]))
        theirs = sorted(m["name"] for m in control if m["kind"] == kind)
        for mine, other in zip(ours, theirs, strict=True):
            rows[other] = sorted(rng.sample(range(by_name[other]["shape"][0]), len(chosen[mine])))
    return dict(sorted(rows.items()))


def row_weights(rows: Rows, matrices: list[dict[str, Any]]) -> int:
    """Weights in `rows`: each row is as long as its matrix has inputs."""
    inputs = {matrix["name"]: matrix["shape"][1] for matrix in matrices}
    return sum(len(indices) * inputs[name] for name, indices in rows.items())


@torch.no_grad()
def apply_row_update(model: torch.nn.Module, rows: Rows) -> int:
    """Turn the LoRA adapters of `model` into a full update of `rows` and return how many weights then train.

    For a matrix with rows i_1..i_k, B becomes the frozen 0/1 matrix with B[i_j, j] = 1 and A starts at 0, so the
    update B A holds row j of A at row i_j of the matrix and 0 elsewhere. Raises when the adapters and `rows` name
    different matrices, an adapter's rank is below its number of rows, or its scale is not 1.
    """
    adapters = {
        name.split("model.language_model", 1)[-1]: module
        for name, module in model.named_modules()
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and len(module.lora_A)
    }
    wanted = {name.split("model.language_model", 1)[-1]: indices for name, indices in rows.items()}
    if set(adapters) != set(wanted):
        raise ValueError(f"the adapters sit on {sorted(adapters)} and the rows name {sorted(wanted)}")
    trained = 0
    for name, module in adapters.items():
        (adapter,) = module.lora_A.keys()
        a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
        indices = wanted[name]
        if len(indices) > a.shape[0] or module.scaling[adapter] != 1.0:
            raise ValueError(
                f"{name}: {len(indices)} rows need lora_r >= {len(indices)} and lora_alpha = lora_r; the adapter has "
                f"rank {a.shape[0]} and scale {module.scaling[adapter]}"
            )
        a.zero_()
        b.zero_()
        b[indices, range(len(indices))] = 1.0
        b.requires_grad_(False)
        trained += len(indices) * a.shape[1]
    return trained


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Choose the rows of the full-update arm and write its configs.")
    parser.add_argument("--out", type=Path, required=True, help="Folder of the run: reads rows.npz and scores.json.")
    parser.add_argument("--count", type=int, default=ROWS, help="Rows of the arm.")
    parser.add_argument("--dataset", default=None, help="Dataset of the configs, when it is not the base config's.")
    parser.add_argument(
        "--model", default=None, help="Model the configs start from, when it is not the base config's."
    )
    parser.add_argument("--tag", default="", help="Added to the arm names.")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4])
    parser.add_argument("--seed", type=int, default=51, help="Seed of the random control.")
    parser.add_argument("--base-config", type=Path, default=select.BASE_CONFIG)
    parser.add_argument("--configs-dir", type=Path, default=select.BASE_CONFIG.parent)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    scores = json.loads((args.out / "scores.json").read_text(encoding="utf-8"))
    matrices = [matrix for matrix in scores["matrices"] if matrix["kind"] is not None]
    with np.load(args.out / "rows.npz") as arrays:
        suffix = f"/{ROW_SCORE}"
        row_scores = {key.removesuffix(suffix): arrays[key] for key in arrays.files if key.endswith(suffix)}
    chosen = uncertain_rows(row_scores, args.count)
    total = float(sum(values.sum() for values in row_scores.values()))
    held = float(sum(row_scores[name][indices].sum() for name, indices in chosen.items()))
    arms = {
        f"UF{args.count}{args.tag}-{scores['domain']}": chosen,
        f"RF{args.count}{args.tag}-{scores['domain']}": random_rows(chosen, matrices, args.seed),
    }
    base_text = args.base_config.read_text(encoding="utf-8")
    names = [matrix["name"] for matrix in scores["matrices"]]
    by_name = {matrix["name"]: matrix for matrix in matrices}
    selection: dict[str, Any] = {"domain": scores["domain"], "count": args.count, "seed": args.seed, "arms": {}}
    selection["share_of_row_uncertainty_in_the_chosen_rows"] = held / total
    for arm, rows in arms.items():
        rank = max(len(indices) for indices in rows.values())
        pattern = select.target_regex([by_name[name] for name in rows], names)
        configs = []
        for rate in args.learning_rates:
            name, text = select.arm_config(base_text, arm, pattern, rate, args.dataset, args.model, rank, rank)
            write_atomic(
                args.configs_dir / f"{name}.yaml", lambda handle, text=text: handle.write(text.encode("utf-8"))
            )
            configs.append(f"{name}.yaml")
        write_json(args.configs_dir / f"{select.CONFIG_PREFIX}-{arm}.rows.json", rows)
        selection["arms"][arm] = {
            "rows": {name: len(indices) for name, indices in rows.items()},
            "weights": row_weights(rows, matrices),
            "lora_r": rank,
            "rows_file": f"{select.CONFIG_PREFIX}-{arm}.rows.json",
            "configs": configs,
        }
        logger.info("%s: %s", arm, json.dumps(selection["arms"][arm]))
    write_json(args.out / "rows_selection.json", selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
