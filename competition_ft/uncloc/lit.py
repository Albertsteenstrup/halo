"""Experiment 063 v4: random sparse coordinate fine-tuning (LiT, arXiv:2611.41224) of the text tower's matrices.

A fixed, uniformly random set of weight entries of every adapted matrix trains, each as a scalar that starts at 0
and adds to its entry; nothing else trains. The budget is the size of a rank-1 LoRA on the same matrices, split over
the matrices by their number of entries. `export` adds the trained values to a saved model's weights.

    python -m competition_ft.uncloc.lit export MODEL_DIR COORDINATES_FILE OUT_DIR
"""

import argparse
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback

COORDINATES_FILE = "lit_coordinates.safetensors"
_MATRIX = re.compile(
    r"language_model\.(?:model\.)?layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"(?:\.weight)?$"
)


def matrix_name(name: str) -> str | None:
    """`layers.N.BLOCK.PROJ` for a text-tower matrix's module or weight name, whatever the checkpoint's prefix; None
    for any other name."""
    found = _MATRIX.search(name.replace(".base_layer", ""))
    return None if found is None else "layers.{}.{}.{}".format(*found.groups())


def rank1_budget(shapes: Mapping[str, tuple[int, int]]) -> int:
    """The number of entries of a rank-1 LoRA on matrices of these (out, in) shapes."""
    return sum(rows + cols for rows, cols in shapes.values())


def coordinate_counts(shapes: Mapping[str, tuple[int, int]], budget: int) -> dict[str, int]:
    """Entries per matrix: `budget` split by the matrices' sizes with Hamilton's largest remainder."""
    names = sorted(shapes)
    sizes = np.array([shapes[name][0] * shapes[name][1] for name in names], dtype=np.float64)
    quotas = budget * sizes / sizes.sum()
    counts = np.floor(quotas).astype(np.int64)
    for at in sorted(range(len(names)), key=lambda i: (-(quotas[i] - counts[i]), i))[: budget - int(counts.sum())]:
        counts[at] += 1
    return {name: int(count) for name, count in zip(names, counts, strict=True)}


def draw_coordinates(shapes: Mapping[str, tuple[int, int]], seed: int) -> dict[str, np.ndarray]:
    """Per matrix, the sorted flat indices of its trained entries: uniform, without repeats, from `seed` alone."""
    rng = np.random.default_rng(seed)
    counts = coordinate_counts(shapes, rank1_budget(shapes))
    return {
        name: np.sort(rng.choice(shapes[name][0] * shapes[name][1], size=counts[name], replace=False))
        for name in sorted(shapes)
    }


class Coordinates:
    """The trained entries of a model: per matrix its flat indices, (out, in) shape and values, and how many times a
    matrix added them."""

    def __init__(self):
        self.indices: dict[str, torch.Tensor] = {}
        self.shapes: dict[str, tuple[int, int]] = {}
        self.values: dict[str, torch.nn.Parameter] = {}
        self.calls = 0

    def save(self, path: Path, seed: int) -> None:
        tensors = {}
        for name in sorted(self.values):
            tensors[f"{name}.index"] = self.indices[name].cpu()
            tensors[f"{name}.shape"] = torch.tensor(self.shapes[name], dtype=torch.int64)
            tensors[f"{name}.value"] = self.values[name].detach().float().cpu()
        save_file(tensors, path, metadata={"format": "pt", "seed": str(seed)})


def install_coordinates(model: torch.nn.Module, seed: int) -> Coordinates:
    """Give every LoRA layer's base matrix W its trained entries v, so it computes x (W + S(v))^T with S(v) the
    entries scattered into a zero matrix; v starts at 0. The LoRA layers are frozen, and raise unless their B is 0, so
    they add nothing. Returns the coordinates, whose values are the parameters."""
    layers = {}
    for module_name, module in model.named_modules():
        name = matrix_name(module_name)
        if name is not None and hasattr(module, "base_layer") and hasattr(module, "lora_A"):
            if name in layers:
                raise ValueError(f"two LoRA layers map to {name}")
            for adapter in module.lora_B.values():
                weight = adapter.weight.to_local() if hasattr(adapter.weight, "to_local") else adapter.weight
                if weight.count_nonzero():
                    raise ValueError(f"the LoRA B of {name} is not 0, so a frozen LoRA would change the model")
            module.lora_A.requires_grad_(False)
            module.lora_B.requires_grad_(False)
            layers[name] = module.base_layer
    if not layers:
        raise ValueError("the model has no LoRA layer on a text-tower matrix")
    shapes = {name: tuple(layer.weight.shape) for name, layer in layers.items()}
    coordinates = Coordinates()
    for name, flat in draw_coordinates(shapes, seed).items():
        layer = layers[name]
        device = layer.weight.device
        index = torch.from_numpy(flat)
        rows = (index // shapes[name][1]).to(device)
        cols = (index % shapes[name][1]).to(device)
        value = torch.nn.Parameter(torch.zeros(len(flat), dtype=torch.float32, device=device))
        layer.register_parameter("lit_value", value)
        coordinates.indices[name], coordinates.shapes[name], coordinates.values[name] = index, shapes[name], value

        def added(module, inputs, output, rows=rows, cols=cols):
            coordinates.calls += 1
            update = inputs[0].index_select(-1, cols) * module.lit_value
            return output.index_add(-1, rows, update.to(output.dtype))

        layer.register_forward_hook(added)
    return coordinates


class SaveCoordinates(TrainerCallback):
    """Write the trained entries into every checkpoint folder the trainer saves."""

    def __init__(self, coordinates: Coordinates, seed: int):
        self.coordinates, self.seed = coordinates, seed

    def on_save(self, args, state, control, **kwargs):
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        folder.mkdir(parents=True, exist_ok=True)
        self.coordinates.save(folder / COORDINATES_FILE, self.seed)


def export(model_dir: Path, coordinates_file: Path, out_dir: Path) -> int:
    """Write the model of `model_dir` with the trained entries of `coordinates_file` added to its weights into
    `out_dir`; every other file is copied. Returns the number of matrices changed. Raises when a matrix of the file is
    not found exactly once, or its shape differs."""
    saved = load_file(coordinates_file)
    names = {key.rsplit(".", 1)[0] for key in saved}
    out_dir.mkdir(parents=True, exist_ok=False)
    for path in model_dir.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy(path, out_dir / path.name)
    done = set()
    for shard in sorted(model_dir.glob("*.safetensors")):
        tensors = load_file(shard)
        for key, tensor in tensors.items():
            name = matrix_name(key)
            if name is None or name not in names:
                continue
            if name in done:
                raise ValueError(f"{name} is in {model_dir} twice")
            if tuple(tensor.shape) != tuple(saved[f"{name}.shape"].tolist()):
                raise ValueError(f"{name}: the model holds {tuple(tensor.shape)}, the file {saved[f'{name}.shape']}")
            flat = tensor.float().flatten()
            flat[saved[f"{name}.index"]] += saved[f"{name}.value"]
            tensors[key] = flat.view_as(tensor).to(tensor.dtype)
            done.add(name)
        save_file(tensors, out_dir / shard.name, metadata={"format": "pt"})
    if done != names:
        raise ValueError(f"{len(names - done)} matrices of {coordinates_file} are not in {model_dir}")
    return len(done)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exporting = sub.add_parser("export", help="Add the trained entries to a saved model.")
    exporting.add_argument("model_dir", type=Path)
    exporting.add_argument("coordinates_file", type=Path)
    exporting.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    changed = export(args.model_dir, args.coordinates_file, args.out_dir)
    sys.stdout.write(f"[lit] added the trained entries to {changed} matrices of {args.model_dir} in {args.out_dir}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
