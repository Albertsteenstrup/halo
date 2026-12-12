"""Experiment 052: epistemic uncertainty decides which tokens train and how far each weight row moves.

Tokens: a response token's cross-entropy and hint-teacher terms are weighted by the last-layer epistemic uncertainty of
the model's own most likely token at that state. Rows: each output row of a LoRA update is scaled by the root of the
row's measured epistemic uncertainty per weight; the scale is folded into the saved adapter, which stays a plain LoRA.
Experiment 053 adds the scale per matrix or within a matrix only, and a gate that drops the responses on which the
hint teacher is least confident. Experiment 055 adds a response weight by length, a second stage that starts from a
trained adapter, and rows that hold the model's own failed answer: the hint teacher is followed along it and the
answer is made less likely than it was, most at the tokens where the model was uncertain. Experiment 060 adds rows
that end in an option spliced into the model's own failed answer: only the option's tokens train. Experiment 063
adds responses that open with the answer tag: the answer trains, the choice to skip the steps does not.
"""

import dataclasses
import logging
import re
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from competition_ft.uncloc.rows import ROW_SCORE
from competition_ft.uncloc.token_stats import cheap_epistemic

logger = logging.getLogger(__name__)

FOLDED_MARK = "row_scales_folded"
_LOG_EVERY_ROWS = 400
LOSS_PARTS = ("tokens", "drop", "length", "own", "splice", "opening", "lit")
OWN_ROLLOUT_MARK = "\u27e6own-rollout "
_OWN_ROLLOUT_TAIL = re.compile(re.escape(OWN_ROLLOUT_MARK) + r"([0-9.]+)\u27e7\s*$")
_MARK_TOKENS_AT_MOST = 48
OPTION_MARK = "\u27e6option "
ANSWER_TAG = "<answer>"
_OPTION_TAIL = re.compile(re.escape(OPTION_MARK) + r"(\d+) ([0-9.]+)\u27e7\s*$")


def matrix_key(name: str) -> str:
    """The part of a module or tensor name that names its matrix: after `language_model`, before any `.lora_`."""
    return name.split("language_model", 1)[-1].split(".lora_", 1)[0]


@torch.no_grad()
def last_layer_epistemic(logits: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """`[N]` squared gradient norm of p(most likely token) with respect to the output matrix W of `logits = W hidden`:
    the output-matrix part of U_E for the token greedy decoding takes at each state."""
    logp = logits.float().log_softmax(-1)
    return cheap_epistemic(logp, hidden.float(), logp.argmax(-1))


class TokenWeights:
    """Weight of each supervised token: `share` of it is the token's uncertainty over the mean uncertainty of every
    supervised token seen so far, the rest is 1. A model that is certain everywhere gets weights of `1 - share`."""

    def __init__(self, share: float):
        if not 0.0 < share <= 1.0:
            raise ValueError(f"the uncertainty share of a token weight is in (0, 1], got {share}")
        self.share = share
        self.total = 0.0
        self.tokens = 0
        self.rows = 0

    @torch.no_grad()
    def __call__(self, logits: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        uncertainty = last_layer_epistemic(logits, hidden)
        self.total += float(uncertainty.sum())
        self.tokens += uncertainty.numel()
        self.rows += 1
        mean = self.total / max(self.tokens, 1)
        relative = uncertainty / mean if mean > 0 else torch.zeros_like(uncertainty)
        if self.rows % _LOG_EVERY_ROWS == 1 and uncertainty.numel():
            logger.info(
                "[routed] row %d: %d tokens, mean uncertainty so far %.4g, this row's relative mean %.3f, "
                "largest token weight %.1f",
                self.rows,
                uncertainty.numel(),
                mean,
                float(relative.mean()),
                float(relative.max()),
            )
        return (1.0 - self.share) + self.share * relative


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


class RunningShare:
    """A value over the mean of every value seen so far in the run, this call's values included."""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    @torch.no_grad()
    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        self.total += float(values.sum())
        self.count += values.numel()
        mean = self.total / max(self.count, 1)
        return values / mean if mean > 0 else torch.zeros_like(values)

    @property
    def mean(self) -> float:
        return self.total / max(self.count, 1)


class LengthWeight:
    """Weight of a response in the loss: its number of supervised tokens to the power `alpha`, over the mean of that
    power over the responses seen so far (square-root length reweighting at `alpha = 0.5`, arXiv:2611.40926; the
    run's mean stands in for the batch sum, since a batch holds one response)."""

    def __init__(self, alpha: float):
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"the length power of a response weight is in (0, 1], got {alpha}")
        self.alpha = alpha
        self.share = RunningShare()

    @torch.no_grad()
    def __call__(self, tokens: int) -> float:
        return float(self.share(torch.tensor([float(tokens) ** self.alpha])))


def own_rollout_mark(support: float) -> str:
    """The text that ends the answer of a row that holds the model's own failed answer. `support` is the share of
    the sampled answers to that question that passed."""
    return f"{OWN_ROLLOUT_MARK}{support:.4f}\u27e7"


class OwnRollouts:
    """The cross-entropy of a row whose answer is the model's own failed answer, replaced by a loss that makes the
    answer less likely (NOPO, arXiv:2611.17287, Eq. 3, 10 and 11).

    The loss is `support * (2 / beta) log(1 + exp(beta D))`. D is the log-probability of the answer now minus the
    same when the row was first seen: the stage starts from the model that wrote the answer, as the source's
    training starts from its reference model. So the pull is 1 at first and fades once the answer is less likely
    than it was. `support`, read from the row's mark, is the share of the sampled answers to the question that
    passed, so a question the model never solved gives no such loss. The loss is divided by the number of answer
    tokens, because the trainer's other terms are token means.

    Each token's part of D is weighted by its epistemic uncertainty over the mean of the answer: the squared
    gradient of the probability of the token over the output matrix (arXiv:2603.29466), measured when the row was
    first seen. A token the model was sure of gets no weight, so the loss acts where the answer could have gone
    another way."""

    def __init__(self, tokenizer, beta: float):
        if not beta > 0.0:
            raise ValueError(f"the inverse temperature of the suppression loss is above 0, got {beta}")
        self.tokenizer = tokenizer
        self.beta = beta
        self.support: float | None = None
        self.first: dict[bytes, tuple[torch.Tensor, torch.Tensor]] = {}
        self.rows = 0
        self.suppressed = 0
        self.later = 0
        self.later_ratio = 0.0
        self.later_pull = 0.0

    def find(self, labels: torch.Tensor) -> tuple[int, float] | None:
        """(number of trailing labels the mark takes, support), or None for a row without a mark."""
        ids = [int(token) for token in labels[-_MARK_TOKENS_AT_MOST:] if int(token) >= 0]
        found = _OWN_ROLLOUT_TAIL.search(self.tokenizer.decode(ids, skip_special_tokens=True))
        if found is None:
            return None
        for taken in range(1, len(ids) + 1):
            if OWN_ROLLOUT_MARK in self.tokenizer.decode(ids[-taken:], skip_special_tokens=True):
                return taken, float(found.group(1))
        raise ValueError("an own-rollout mark ends the answer but its start is not in the last tokens")

    def suppress(self, terms: torch.Tensor, logits, rows, labels: torch.Tensor) -> torch.Tensor:
        """`terms` with the cross-entropy column replaced; the row's mark is already cut off."""
        self.rows += 1
        changed = terms.clone()
        changed[:, 0] = 0.0
        if self.support == 0.0:
            return changed
        log_prob = -terms[:, 0].float()
        key = labels.detach().cpu().numpy().tobytes()
        if key not in self.first:
            with torch.no_grad():
                logp = logits(*rows).float().log_softmax(-1)
                uncertainty = cheap_epistemic(logp, rows[0].float(), labels)
                mean = uncertainty.mean()
                share = uncertainty / mean if float(mean) > 0 else torch.ones_like(uncertainty)
            self.first[key] = (log_prob.detach().cpu(), share.cpu())
        else:
            self.later += 1
        before, share = (value.to(log_prob.device) for value in self.first[key])
        ratio = (share * (log_prob - before)).sum()
        loss = (2.0 / self.beta) * torch.nn.functional.softplus(self.beta * ratio)
        changed[:, 0] = (self.support * loss / len(labels)).to(terms.dtype)
        self.suppressed += 1
        if key in self.first and float(ratio.detach()) != 0.0:
            self.later_ratio += float(ratio.detach())
            self.later_pull += 2.0 * float(torch.sigmoid(self.beta * ratio.detach()))
        return changed


def install_token_weights(trainer_module, trainer, share: float) -> TokenWeights:
    """Weight the cross-entropy and, when it is on, the hint-teacher term of every supervised token of the
    self-distillation trainer; the anchor to the reference model keeps its plain token mean. `trainer_module` is the
    module that holds the trainer's `projected_distillation_terms`."""
    weights = TokenWeights(share)
    _install_term_scale(trainer_module, trainer, lambda logits, rows, _targets: weights(logits(*rows), rows[0]))
    return weights


def install_confidence_gate(trainer_module, trainer, drop: float) -> ConfidenceGate:
    """Take the cross-entropy and the hint-teacher term of a response out of the loss when the gate drops it."""
    if trainer.sdpg.sdpg_beta_base == 0.0:
        raise ValueError("the confidence gate reads the hint teacher: set sdpg_beta_base above 0")
    gate = ConfidenceGate(drop)

    def kept(_logits, rows, targets):
        return rows[0].new_tensor(float(gate(targets[0].project(*targets[0].rows)))).expand(rows[0].shape[0])

    _install_term_scale(trainer_module, trainer, kept)
    return gate


def install_own_rollouts(trainer_module, trainer, tokenizer, beta: float) -> OwnRollouts:
    """Give rows that hold the model's own failed answer their loss (`OwnRollouts`). Call it before the other loss
    parts and `install_own_rollout_marks` after them: this one replaces the cross-entropy of such a row, that one
    cuts the mark off before any part sees the row."""
    if not trainer.use_chunked_distillation_loss:
        raise ValueError("own-rollout rows hook the chunked loss: set use_chunked_distillation_loss: true")
    if trainer.sdpg.sdpg_beta_base == 0.0:
        raise ValueError("own-rollout rows follow the hint teacher: set sdpg_beta_base above 0")
    if trainer.args.per_device_train_batch_size != 1:
        raise ValueError("own-rollout rows are read one response per batch: set per_device_train_batch_size to 1")
    own = OwnRollouts(tokenizer, beta)
    plain_terms = trainer_module.projected_distillation_terms

    def own_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs):
        terms = plain_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs)
        if own.support is None:
            return terms
        return own.suppress(terms, student_logits, student_rows, hard_labels)

    trainer_module.projected_distillation_terms = own_terms
    return own


def install_own_rollout_marks(trainer_module, own: OwnRollouts) -> None:
    """Cut the mark off an own-rollout row before the loss parts installed so far see it. The mark's tokens get a
    loss of 0, and the other tokens are scaled so that the trainer's token mean is the mean over the answer."""
    inner_terms = trainer_module.projected_distillation_terms

    def marked_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs):
        found = own.find(hard_labels)
        if found is None:
            return inner_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs)
        taken, support = found
        kept = len(hard_labels) - taken
        if kept < 1:
            raise ValueError("an own-rollout row holds no answer token before its mark")
        cut = [dataclasses.replace(target, rows=[rows[:kept] for rows in target.rows]) for target in targets]
        own.support = support
        try:
            terms = inner_terms(
                student_logits, [rows[:kept] for rows in student_rows], cut, hard_labels[:kept], *args, **kwargs
            )
        finally:
            own.support = None
        whole = terms.new_zeros((len(hard_labels), terms.shape[1]))
        whole[:kept] = terms * (len(hard_labels) / kept)
        return whole

    trainer_module.projected_distillation_terms = marked_terms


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


def install_length_weight(trainer_module, trainer, alpha: float) -> LengthWeight:
    """Multiply every loss term of a response by its length weight. Needs one response per batch."""
    if trainer.args.per_device_train_batch_size != 1:
        raise ValueError("the length weight reads one response per batch: set per_device_train_batch_size to 1")
    weight = LengthWeight(alpha)
    _install_term_scale(
        trainer_module,
        trainer,
        lambda _logits, rows, _targets: rows[0].new_full((rows[0].shape[0],), weight(rows[0].shape[0])),
        "all",
    )
    return weight


def _install_term_scale(trainer_module, trainer, scale_of, columns: str = "trained") -> None:
    """Multiply loss terms of each supervised token by `scale_of(student_logits, student_rows, targets)`, a `[N]`
    tensor. `columns` names the terms: `trained` is the cross-entropy and, when it is on, the hint-teacher term;
    `all` is every term."""
    if not trainer.use_chunked_distillation_loss:
        raise ValueError("token weights hook the chunked loss: set use_chunked_distillation_loss: true")
    plain_terms = trainer_module.projected_distillation_terms
    has_teacher = trainer.sdpg.sdpg_beta_base != 0.0
    chosen = {"trained": slice(0, 1 + has_teacher), "all": slice(None)}[columns]

    def scaled_terms(student_logits, student_rows, targets, *args, **kwargs):
        terms = plain_terms(student_logits, student_rows, targets, *args, **kwargs)
        with torch.no_grad():
            token = scale_of(student_logits, student_rows, targets)
        scale = torch.ones_like(terms)
        scale[:, chosen] = token[:, None].to(terms.dtype)
        return terms * scale

    trainer_module.projected_distillation_terms = scaled_terms


def loss_parts(text: str) -> dict[str, float]:
    """{part: value} of a LOSS_PARTS argument; a bare number is the token share, a bare name has the value 1."""
    parts = {}
    for item in text.split(","):
        name, _, value = item.partition(":")
        if name not in LOSS_PARTS:
            name, value = "tokens", name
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
