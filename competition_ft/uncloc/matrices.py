"""The matrices a LoRA can sit on in the language model, and the rule that ranks them. Standard library only."""

import math
import re
from typing import Any

LORA_KINDS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_LORA_MATRIX = re.compile(rf"(?:^|\.)language_model\.layers\.(\d+)\.({'|'.join(map(re.escape, LORA_KINDS))})$")


def lora_matrix(name: str) -> tuple[int, str] | None:
    """(layer, kind) when the module `name` is one of the language model's seven projections per layer, else None."""
    match = _LORA_MATRIX.search(name)
    return (int(match.group(1)), match.group(2)) if match else None


def rank_matrices(matrices: list[dict[str, Any]]) -> list[str]:
    """Names of the LoRA-able matrices, best first by uncertainty share x agreement, without the quarter of them
    with the highest general sensitivity. Raises on a score that is not a finite number."""
    lora = [matrix for matrix in matrices if matrix["kind"] is not None]
    for matrix in lora:
        values = (matrix["uncertainty_share"], matrix["agreement"], matrix["general_sensitivity"])
        if not all(value is not None and math.isfinite(value) for value in values):
            raise ValueError(
                f"{matrix['name']} has no finite scores {values}: a token set of step 4 was empty or left this matrix "
                f"without gradient, so the ranking cannot use it."
            )
    by_sensitivity = sorted(lora, key=lambda matrix: (-matrix["general_sensitivity"], matrix["name"]))
    skipped = {matrix["name"] for matrix in by_sensitivity[: len(lora) // 4]}
    kept = [matrix for matrix in lora if matrix["name"] not in skipped]
    return [m["name"] for m in sorted(kept, key=lambda m: (-m["uncertainty_share"] * m["agreement"], m["name"]))]


def _uncertainty(matrix: dict[str, Any]) -> float:
    """The matrix's part of the epistemic uncertainty on the wrong-branch tokens: the mean squared gradient of
    p(sampled token) there."""
    return matrix["mean_squared_gradient"]["wrong_branch"]


def uncertain_matrices(matrices: list[dict[str, Any]]) -> list[str]:
    """Names of the LoRA-able matrices, the most uncertain first."""
    lora = [matrix for matrix in matrices if matrix["kind"] is not None]
    return [m["name"] for m in sorted(lora, key=lambda m: (-_uncertainty(m), m["name"]))]


def uncertain_layers(matrices: list[dict[str, Any]]) -> list[int]:
    """The layers, the most uncertain first: by the uncertainty summed over a layer's LoRA-able matrices."""
    totals: dict[int, float] = {}
    for matrix in matrices:
        if matrix["kind"] is not None:
            totals[matrix["layer"]] = totals.get(matrix["layer"], 0.0) + _uncertainty(matrix)
    return sorted(totals, key=lambda layer: (-totals[layer], layer))
