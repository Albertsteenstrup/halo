"""Experiment 052: epistemic uncertainty decides how far each weight row moves.

Each output row of a LoRA update is scaled by the root of the row's measured epistemic uncertainty per weight; the
scale is folded into the saved adapter, which stays a plain LoRA. Experiment 053 adds the scale per matrix or within a
matrix only, and a gate that drops the responses on which the hint teacher is least confident. Experiment 055 adds a
second stage that starts from a trained adapter. Experiment 060 adds rows that end in an option spliced into the
model's own failed answer: only the option's tokens train. Experiment 063 adds responses that open with the answer
tag: the answer trains, the choice to skip the steps does not.
"""

import dataclasses
import re
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from competition_ft.uncloc.artifacts import ROW_SCORE

FOLDED_MARK = "row_scales_folded"
LOSS_PARTS = ("drop", "splice", "opening", "lit")
_MARK_TOKENS_AT_MOST = 48
OPTION_MARK = "\u27e6option "
ANSWER_TAG = "<answer>"
_OPTION_TAIL = re.compile(re.escape(OPTION_MARK) + r"(\d+) ([0-9.]+)\u27e7\s*$")


def matrix_key(name: str) -> str:
    """The part of a module or tensor name that names its matrix: after `language_model`, before any `.lora_`."""
    return name.split("language_model", 1)[-1].split(".lora_", 1)[0]


class ConfidenceGate:
    """Decides which responses train: one is dropped when the hint teacher's mean top-token probability on it is
    below the `drop` quantile of the last `window` responses, itself included (CARE-OPD, arXiv:2611.34756, Eq. 5
    and 6; the window stands in for the minibatch, which holds one response here)."""

    def __init__(self, drop: float, window: int = 64):
        if not 0.0 < drop < 1.0:
            raise ValueError(f"the share of responses a confidence gate drops is in (0, 1), got {drop}")
        self.drop = drop
        self.seen: deque[float] = deque(maxlen=window)
        self.rows = 0
        self.dropped = 0

    @torch.no_grad()
    def __call__(self, teacher_logits: torch.Tensor) -> bool:
        confidence = float(teacher_logits.float().softmax(-1).amax(-1).mean())
        self.seen.append(confidence)
        keeps = confidence >= float(np.quantile(self.seen, self.drop))
        self.rows += 1
        self.dropped += not keeps
        return keeps


def install_confidence_gate(trainer_module, trainer, drop: float) -> ConfidenceGate:
    """Take the cross-entropy and the hint-teacher term of a response out of the loss when the gate drops it."""
    if trainer.sdpg.sdpg_beta_base == 0.0:
        raise ValueError("the confidence gate reads the hint teacher: set sdpg_beta_base above 0")
    gate = ConfidenceGate(drop)

    def kept(_logits, rows, targets):
        return rows[0].new_tensor(float(gate(targets[0].project(*targets[0].rows)))).expand(rows[0].shape[0])

    _install_term_scale(trainer_module, trainer, kept)
    return gate


def option_mark(chars: int, weight: float) -> str:
    """The text that ends the answer of a row that holds a spliced option: the option's length in characters and its
    weight among the options of one failed answer."""
    return f"{OPTION_MARK}{chars} {weight:.4f}\u27e7"


class OptionRows:
    """Rows whose answer ends in an option spliced into the model's own failed answer (SPLICE, arXiv:2611.34777,
    §4.2). Every term counts on the option's tokens only, as its mean; the cross-entropy and the hint-teacher term
    also take the option's weight. The answer before the option is history and trains nothing."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.rows = 0
        self.unmarked = 0
        self.option_tokens = 0
        self.history_tokens = 0
        self.weight = 0.0

    def find(self, labels: torch.Tensor) -> tuple[int, int, float] | None:
        """(trailing labels the mark takes, labels of the option before it, weight), or None without a mark."""
        ids = [int(token) for token in labels if int(token) >= 0]
        tail = ids[-_MARK_TOKENS_AT_MOST:]
        found = _OPTION_TAIL.search(self.tokenizer.decode(tail, skip_special_tokens=True))
        if found is None:
            return None
        taken = next(
            (
                n
                for n in range(1, len(tail) + 1)
                if OPTION_MARK in self.tokenizer.decode(tail[-n:], skip_special_tokens=True)
            ),
            None,
        )
        if taken is None:
            raise ValueError("an option mark ends the answer but its start is not in the last tokens")
        answer, chars = ids[: len(ids) - taken], int(found.group(1))
        for count in range(1, len(answer) + 1):
            if len(self.tokenizer.decode(answer[-count:], skip_special_tokens=True).strip()) >= chars:
                return taken, count, float(found.group(2))
        raise ValueError("an option row holds fewer characters before its mark than the mark says the option has")


def install_option_rows(trainer_module, trainer, tokenizer) -> OptionRows:
    """Give rows that end in an option mark their loss (`OptionRows`). Call it after the other loss parts: it cuts
    the mark off before any of them sees the row."""
    if not trainer.use_chunked_distillation_loss:
        raise ValueError("option rows hook the chunked loss: set use_chunked_distillation_loss: true")
    if trainer.args.per_device_train_batch_size != 1:
        raise ValueError("option rows are read one response per batch: set per_device_train_batch_size to 1")
    options = OptionRows(tokenizer)
    inner_terms = trainer_module.projected_distillation_terms
    trained = slice(0, 1 + (trainer.sdpg.sdpg_beta_base != 0.0))

    def option_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs):
        found = options.find(hard_labels)
        if found is None:
            options.unmarked += 1
            return inner_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs)
        taken, count, weight = found
        kept = len(hard_labels) - taken
        cut = [dataclasses.replace(target, rows=[rows[:kept] for rows in target.rows]) for target in targets]
        terms = inner_terms(
            student_logits, [rows[:kept] for rows in student_rows], cut, hard_labels[:kept], *args, **kwargs
        )
        option = terms[kept - count :] * (len(hard_labels) / count)
        option[:, trained] = option[:, trained] * weight
        whole = terms.new_zeros((len(hard_labels), terms.shape[1]))
        whole[kept - count : kept] = option
        options.rows += 1
        options.option_tokens += count
        options.history_tokens += kept - count
        options.weight += weight
        return whole

    trainer_module.projected_distillation_terms = option_terms
    return options


class OpeningTags:
    """Responses that open with the answer tag, no step before it. The tag's tokens are the choice to skip the steps:
    they take no cross-entropy and no hint-teacher term, so the answer after the tag trains and the choice does not;
    the anchor to the reference model still holds them at the reference's own choice."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.rows = 0
        self.opened = 0
        self.tag_tokens = 0

    def find(self, labels: torch.Tensor) -> int:
        """The count of leading labels that spell the opening answer tag, 0 when the response does not open with it."""
        ids = [token for token in labels[:_MARK_TOKENS_AT_MOST].tolist() if token >= 0]
        for count in range(1, len(ids) + 1):
            text = self.tokenizer.decode(ids[:count], skip_special_tokens=True).lstrip()
            if text.startswith(ANSWER_TAG):
                return count
            if not ANSWER_TAG.startswith(text):
                return 0
        return 0


def install_opening_tags(trainer_module, trainer, tokenizer) -> OpeningTags:
    """Take the opening answer tag of a response out of its cross-entropy and hint-teacher terms (`OpeningTags`)."""
    if not trainer.use_chunked_distillation_loss:
        raise ValueError("opening tags hook the chunked loss: set use_chunked_distillation_loss: true")
    if trainer.args.per_device_train_batch_size != 1:
        raise ValueError("opening tags are read one response per batch: set per_device_train_batch_size to 1")
    tags = OpeningTags(tokenizer)
    inner_terms = trainer_module.projected_distillation_terms
    trained = slice(0, 1 + (trainer.sdpg.sdpg_beta_base != 0.0))

    def opening_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs):
        terms = inner_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs)
        count = tags.find(hard_labels)
        tags.rows += 1
        if not count:
            return terms
        keep = torch.ones_like(terms)
        keep[:count, trained] = 0.0
        tags.opened += 1
        tags.tag_tokens += count
        return terms * keep

    trainer_module.projected_distillation_terms = opening_terms
    return tags


def _install_term_scale(trainer_module, trainer, scale_of) -> None:
    """Multiply the cross-entropy and, when it is on, the hint-teacher term of each supervised token by
    `scale_of(student_logits, student_rows, targets)`, a `[N]` tensor."""
    if not trainer.use_chunked_distillation_loss:
        raise ValueError("the confidence gate hooks the chunked loss: set use_chunked_distillation_loss: true")
    plain_terms = trainer_module.projected_distillation_terms
    has_teacher = trainer.sdpg.sdpg_beta_base != 0.0
    chosen = slice(0, 1 + has_teacher)

    def scaled_terms(student_logits, student_rows, targets, *args, **kwargs):
        terms = plain_terms(student_logits, student_rows, targets, *args, **kwargs)
        with torch.no_grad():
            token = scale_of(student_logits, student_rows, targets)
        scale = torch.ones_like(terms)
        scale[:, chosen] = token[:, None].to(terms.dtype)
        return terms * scale

    trainer_module.projected_distillation_terms = scaled_terms


def loss_parts(text: str) -> dict[str, float]:
    """{part: value} of a LOSS_PARTS argument; a bare name has the value 1."""
    parts = {}
    for item in text.split(","):
        name, _, value = item.partition(":")
        if name not in LOSS_PARTS:
            raise ValueError(f"{name!r} is not a loss part; the parts are {', '.join(LOSS_PARTS)}")
        parts[name] = float(value) if value else 1.0
    if len(parts) != len(text.split(",")):
        raise ValueError(f"a loss part is named twice in {text!r}")
    return {name: value for name, value in parts.items() if value}


def row_scales(
    row_scores: Mapping[str, np.ndarray], inputs: Mapping[str, int], unit: str = "mean", level: str = "row"
) -> dict[str, np.ndarray]:
    """Per matrix, the step scale of each output row: the root of the row's uncertainty per weight, over the mean of
    that root over all rows of all matrices (`unit="mean"`), or over its root mean square (`unit="rms"`), which keeps
    the size of the whole update. `inputs` gives each matrix's number of inputs (weights per row). `level="matrix"`
    gives every row the mean scale of its matrix; `level="within"` divides each row's scale by that mean, so every
    matrix has a mean scale of 1. The product of the two is `level="row"`."""
    if unit not in ("mean", "rms"):
        raise ValueError(f"the unit of the row scales is mean or rms, got {unit!r}")
    if level not in ("row", "matrix", "within"):
        raise ValueError(f"the level of the row scales is row, matrix or within, got {level!r}")
    roots = {name: np.sqrt(np.asarray(values, dtype=np.float64) / inputs[name]) for name, values in row_scores.items()}
    every = np.concatenate(list(roots.values()))
    one = float(every.mean() if unit == "mean" else np.sqrt(np.square(every).mean()))
    if not one > 0:
        raise ValueError("the row uncertainties are all 0, so there is no scale to take")
    scales = {name: values / one for name, values in roots.items()}
    if level == "row":
        return scales
    if level == "matrix":
        return {name: np.full_like(values, values.mean()) for name, values in scales.items()}
    if not all(values.mean() > 0 for values in scales.values()):
        raise ValueError("a matrix without uncertainty has no scale within it")
    return {name: values / values.mean() for name, values in scales.items()}


def load_row_scales(
    rows_npz: Path, model: torch.nn.Module, unit: str = "mean", level: str = "row"
) -> dict[str, np.ndarray]:
    """{matrix key: scale per output row} for the adapters of `model`, from the row file of the measurement.
    Raises when the file and the adapters name different matrices or row counts."""
    suffix = f"/{ROW_SCORE}"
    with np.load(rows_npz) as arrays:
        scores = {matrix_key(key.removesuffix(suffix)): arrays[key] for key in arrays.files if key.endswith(suffix)}
    shapes = {key: module.lora_A[adapter].weight.shape[1] for key, module, adapter in _adapters(model)}
    rows = {key: module.lora_B[adapter].weight.shape[0] for key, module, adapter in _adapters(model)}
    if set(scores) != set(shapes) or any(len(scores[key]) != rows[key] for key in scores):
        raise ValueError(
            f"{rows_npz} holds rows for {len(scores)} matrices and the model has {len(shapes)} adapters; "
            "both must name the same matrices with the same number of output rows"
        )
    return row_scales(scores, shapes, unit, level)


def install_row_scales(model: torch.nn.Module, scales: Mapping[str, np.ndarray]) -> Callable[[], int]:
    """Multiply the output of every adapter's B matrix by its row scales, so the update is diag(scale) B A.
    Returns a function that gives how many times a scaled B has run."""
    calls = [0]
    for key, module, adapter in _adapters(model):
        weight = module.lora_B[adapter].weight
        scale = torch.as_tensor(scales[key], dtype=weight.dtype, device=weight.device)

        def scaled(_module, _inputs, output, scale=scale):
            calls[0] += 1
            return output * scale.to(output.device)

        module.lora_B[adapter].register_forward_hook(scaled)
    return lambda: calls[0]


def load_adapter(
    model: torch.nn.Module, checkpoint: Path, scales: Mapping[str, np.ndarray] | None, plain: bool = False
) -> int:
    """Copy the A and B matrices of the adapter saved in `checkpoint` into the adapters of `model` and return the
    number of matrices. A checkpoint with folded row scales holds diag(scale) B: with `scales`, B is divided by them
    again, so that the scaled adapter gives the same update; without, the checkpoint is refused. `plain` names a
    checkpoint that no row scales trained, whose B also holds its whole update: it loads with or without `scales`."""
    folded = (checkpoint / FOLDED_MARK).exists()
    if plain and folded:
        raise ValueError(f"{checkpoint} holds folded row scales, so it is not plain: start from it without `plain`")
    if not plain and folded != (scales is not None):
        raise ValueError(
            f"{checkpoint} {'holds' if folded else 'does not hold'} folded row scales and the run "
            f"{'has none' if scales is None else 'scales its rows'}: both or neither"
        )
    tensors = {
        (matrix_key(key), ".lora_B." in key): value
        for key, value in load_file(checkpoint / "adapter_model.safetensors").items()
    }
    adapters = _adapters(model)
    if {key for key, _ in tensors} != {key for key, _, _ in adapters} or len(tensors) != 2 * len(adapters):
        raise ValueError(f"{checkpoint} and the model name different adapter matrices")
    with torch.no_grad():
        for key, module, adapter in adapters:
            for is_b, layer in ((False, module.lora_A[adapter]), (True, module.lora_B[adapter])):
                value = tensors[(key, is_b)].float()
                if is_b and scales is not None:
                    value = value / torch.as_tensor(scales[key], dtype=torch.float32)[:, None]
                if value.shape != layer.weight.shape:
                    raise ValueError(
                        f"{key}: the checkpoint holds {tuple(value.shape)}, the model {tuple(layer.weight.shape)}"
                    )
                layer.weight.copy_(value.to(layer.weight.dtype))
    return len(adapters)


def fold_row_scales(checkpoint: Path, scales: Mapping[str, np.ndarray]) -> int:
    """Multiply every B row of the adapter saved in `checkpoint` by its scale and return the number of matrices
    changed. The file then holds diag(scale) B, the update that trained. Raises on a checkpoint already folded."""
    mark = checkpoint / FOLDED_MARK
    if mark.exists():
        raise ValueError(f"{checkpoint} is already folded")
    path = checkpoint / "adapter_model.safetensors"
    tensors = load_file(path)
    folded = 0
    for key, tensor in tensors.items():
        if ".lora_B." not in key:
            continue
        scale = torch.as_tensor(scales[matrix_key(key)], dtype=torch.float32)
        tensors[key] = (tensor.float() * scale[:, None]).to(tensor.dtype)
        folded += 1
    if folded != len(scales):
        raise ValueError(f"{path} holds {folded} B matrices and the scales name {len(scales)}")
    save_file(tensors, path, metadata={"format": "pt"})
    mark.write_text(f"{folded} B matrices multiplied by their row scales\n", encoding="utf-8")
    return folded


def _adapters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module, str]]:
    """(matrix key, LoRA layer, adapter name) of every LoRA layer of `model` that holds one adapter."""
    found = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and len(module.lora_A):
            (adapter,) = module.lora_A.keys()
            found.append((matrix_key(name), module, adapter))
    return found
