"""Step 4: at the tokens step 3 picked, take the gradient of p(sampled token) with respect to every parameter of the
language model and split its squared norm by matrix and by output row. At the wrong-branch tokens, also sum the
gradient of log p(better token) - log p(sampled token), to see whether the corrections of different tokens agree.

    python -m competition_ft.uncloc.localize --out OUT     # reads OUT/forks.jsonl and the traces, writes OUT/scores.json
"""

import argparse
import functools
import hashlib
import json
import logging
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

from competition_ft import eval_vllm
from competition_ft.uncloc import matrices, profiles
from competition_ft.uncloc.artifacts import LOG_FORMAT, Progress, question_path, write_atomic, write_json, write_jsonl
from competition_ft.uncloc.domains import DOMAINS, add_arguments
from competition_ft.uncloc.token_stats import (
    BASE_MODEL,
    cheap_epistemic,
    completion_ids,
    load_model,
    next_token_logprobs,
    prompt_ids,
)

logger = logging.getLogger(__name__)

# The token sets that get the uncertainty pass (E), in the order they run. Only the first also gets the contrast pass.
TOKEN_SETS = ("wrong_branch", "good_control", "random", "rehearsal")
REHEARSAL_TOKENS = 500
# Parameters under these modules never see a text token: they are frozen and left out of every sum.
VISION_MODULES = ("vision_tower", "multi_modal_projector")
STATE_FILE = "localize_state.npz"
SIGNED_SUM_PREFIX = "localize_signed_sum-"

Parameters = list[tuple[str, torch.nn.Parameter]]


def text_parameters(model: torch.nn.Module) -> Parameters:
    """(name, parameter) of the language model, its embedding and its output matrix: every parameter that is not
    under one of `VISION_MODULES`."""
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if not any(part in VISION_MODULES for part in name.split("."))
    ]


def row_squares(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    """The squared gradient summed over each output row (the first axis) of each parameter, as one float64 vector."""
    return torch.cat([g.float().square().reshape(g.shape[0], -1).sum(1, dtype=torch.float64) for g in grads])


class Sums:
    """The running sums over tokens. Per output row of every parameter: the squared uncertainty gradient (E) of each
    token set and the squared contrast gradient (C). Per parameter, at full size in float32: the signed sum of the
    contrast gradients. A parameter's own sum is the sum over its rows."""

    def __init__(self, parameters: Parameters) -> None:
        self.names = [name for name, _ in parameters]
        self.shapes = [tuple(parameter.shape) for _, parameter in parameters]
        self.bounds = np.cumsum([0, *(shape[0] for shape in self.shapes)]).tolist()
        device = parameters[0][1].device
        self.squared = {kind: torch.zeros(self.bounds[-1], dtype=torch.float64, device=device) for kind in TOKEN_SETS}
        self.contrast_squared = torch.zeros(self.bounds[-1], dtype=torch.float64, device=device)
        self.contrast_sum = [torch.zeros(shape, dtype=torch.float32, device=device) for shape in self.shapes]
        self.counts = dict.fromkeys(TOKEN_SETS, 0)
        self.tokens: list[dict[str, Any]] = []
        self._signed_sum_at: int | None = None

    def add_uncertainty(self, kind: str, grads: Sequence[torch.Tensor]) -> torch.Tensor:
        """Add one token's (E) gradient to the set `kind`; returns its squared norm per row."""
        rows = row_squares(grads)
        self.squared[kind] += rows
        self.counts[kind] += 1
        return rows

    def add_contrast(self, grads: Sequence[torch.Tensor]) -> None:
        """Add one wrong-branch token's (C) gradient to the signed sum and to the squared sum."""
        self.contrast_squared += row_squares(grads)
        for total, grad in zip(self.contrast_sum, grads, strict=True):
            total += grad

    def rows(self, values: torch.Tensor, index: int) -> torch.Tensor:
        """The part of a per-row vector that belongs to parameter `index`."""
        return values[self.bounds[index] : self.bounds[index + 1]]

    def save(self, folder: Path, done: int, work: str, signed_sum_changed: bool) -> None:
        """Checkpoint after `done` tokens of the work list `work`. The signed sum goes to its own folder, written in
        full before the state file names it, and only when it changed; older copies are then removed."""
        if signed_sum_changed:
            target = folder / f"{SIGNED_SUM_PREFIX}{done}"
            target.mkdir(parents=True, exist_ok=True)
            for index, total in enumerate(self.contrast_sum):
                np.save(target / f"{index}.npy", total.cpu().numpy())
            self._signed_sum_at = done
        meta = {
            "done": done,
            "work": work,
            "counts": self.counts,
            "tokens": self.tokens,
            "signed_sum_at": self._signed_sum_at,
        }
        arrays = {kind: values.cpu().numpy() for kind, values in self.squared.items()}
        arrays |= {"contrast_squared": self.contrast_squared.cpu().numpy(), "meta": np.array(json.dumps(meta))}
        write_atomic(folder / STATE_FILE, lambda handle: np.savez(handle, **arrays))
        for stale in folder.glob(f"{SIGNED_SUM_PREFIX}*"):
            if stale.name != f"{SIGNED_SUM_PREFIX}{self._signed_sum_at}":
                shutil.rmtree(stale)

    def restore(self, folder: Path, work: str) -> int:
        """Load the checkpoint in `folder`, if there is one, and return how many tokens it covers; raises when it
        belongs to another work list."""
        path = folder / STATE_FILE
        if not path.exists():
            return 0
        with np.load(path) as arrays:
            meta = json.loads(str(arrays["meta"]))
            if meta["work"] != work:
                raise ValueError(
                    f"{path} holds the sums of another token list (other forks.jsonl, --limit or --seed). Finish that "
                    f"run with its own arguments, or delete the file and the {SIGNED_SUM_PREFIX}* folder beside it."
                )
            device = self.contrast_squared.device
            for kind in TOKEN_SETS:
                self.squared[kind] = torch.from_numpy(arrays[kind]).to(device)
            self.contrast_squared = torch.from_numpy(arrays["contrast_squared"]).to(device)
        self.counts, self.tokens, self._signed_sum_at = meta["counts"], meta["tokens"], meta["signed_sum_at"]
        if self._signed_sum_at is not None:
            source = folder / f"{SIGNED_SUM_PREFIX}{self._signed_sum_at}"
            self.contrast_sum = [
                torch.from_numpy(np.load(source / f"{i}.npy")).to(device) for i in range(len(self.names))
            ]
        return meta["done"]


def token_pass(
    model: torch.nn.Module,
    parameters: Parameters,
    sums: Sums,
    kind: str,
    prefix: list[int],
    token: int,
    better: int | None,
) -> dict[str, float]:
    """One forward over `prefix` and the backward passes at its next token: (E) the gradient of p(token), added to
    the set `kind`, and, with a `better` token, (C) the gradient of log p(better) - log p(token). Returns p(token),
    the full squared (E) norm, its part in the output matrix and the cheap epistemic value of the same forward."""
    tensors = [parameter for _, parameter in parameters]
    logp, hidden = next_token_logprobs(model, prefix, 1)
    token_logp = logp[0, token]
    grads = torch.autograd.grad(token_logp.exp(), tensors, retain_graph=better is not None)
    rows = sums.add_uncertainty(kind, grads)
    del grads
    if better is not None:
        sums.add_contrast(torch.autograd.grad(logp[0, better] - token_logp, tensors))
    output_matrix = model.get_output_embeddings().weight
    head = next(index for index, tensor in enumerate(tensors) if tensor is output_matrix)
    cheap = cheap_epistemic(logp.detach(), hidden.detach(), torch.tensor([token], device=logp.device))
    return {
        "p": token_logp.exp().item(),
        "ue_full": rows.sum().item(),
        "ue_output_matrix": sums.rows(rows, head).sum().item(),
        "ue_cheap": cheap.item(),
    }


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    """None when a side is missing or the denominator is 0."""
    return numerator / denominator if numerator is not None and denominator else None


def matrix_scores(sums: Sums) -> list[dict[str, Any]]:
    """Per parameter: the mean squared (E) gradient of each token set, the uncertainty share (wrong-branch over
    good-trace tokens), the general sensitivity (rehearsal tokens) and the agreement of the contrast gradients
    (|sum of gradients|^2 over the sum of |gradient|^2: 1 when unrelated, the token count when identical). A score
    whose token set is empty is None."""
    scores = []
    for index, name in enumerate(sums.names):
        mean = {
            kind: ratio(sums.rows(sums.squared[kind], index).sum().item(), sums.counts[kind]) for kind in TOKEN_SETS
        }
        module = name.removesuffix(".weight")
        placed = matrices.lora_matrix(module)
        scores.append(
            {
                "name": module,
                "shape": list(sums.shapes[index]),
                "parameters": int(np.prod(sums.shapes[index])),
                "layer": placed[0] if placed else None,
                "kind": placed[1] if placed else None,
                "mean_squared_gradient": mean,
                "uncertainty_share": ratio(mean["wrong_branch"], mean["good_control"]),
                "agreement": ratio(
                    sums.contrast_sum[index].square().sum(dtype=torch.float64).item(),
                    sums.rows(sums.contrast_squared, index).sum().item(),
                ),
                "general_sensitivity": mean["rehearsal"],
            }
        )
    return scores


def ranked_scores(sums: Sums) -> list[dict[str, Any]]:
    """`matrix_scores` with each LoRA-able matrix's `rank`, or `skipped` for the most sensitive quarter."""
    scores = matrix_scores(sums)
    place = {name: position for position, name in enumerate(matrices.rank_matrices(scores), start=1)}
    for score in scores:
        score["rank"] = place.get(score["name"])
        score["skipped"] = score["kind"] is not None and score["rank"] is None
    return scores


def layer_scores(sums: Sums, scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same sums per layer, over its seven matrices."""
    layers = []
    for layer in sorted({score["layer"] for score in scores if score["layer"] is not None}):
        members = [index for index, score in enumerate(scores) if score["layer"] == layer]
        mean = {
            kind: ratio(sum(sums.rows(sums.squared[kind], index).sum().item() for index in members), sums.counts[kind])
            for kind in TOKEN_SETS
        }
        signed = sum(sums.contrast_sum[index].square().sum(dtype=torch.float64).item() for index in members)
        squared = sum(sums.rows(sums.contrast_squared, index).sum().item() for index in members)
        layers.append(
            {
                "layer": layer,
                "mean_squared_gradient": mean,
                "uncertainty_share": ratio(mean["wrong_branch"], mean["good_control"]),
                "agreement": ratio(signed, squared),
                "general_sensitivity": mean["rehearsal"],
            }
        )
    return layers


def row_scores(sums: Sums, scores: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Per output row of every LoRA-able matrix: uncertainty share, agreement, general sensitivity and the mean
    squared (E) gradient on wrong-branch tokens, under `<matrix>/<score>`. A row without gradient gives nan."""
    arrays = {}
    for index, score in enumerate(scores):
        if score["kind"] is None:
            continue
        mean = {
            kind: (sums.rows(sums.squared[kind], index) / max(sums.counts[kind], 1)).cpu().numpy()
            for kind in TOKEN_SETS
        }
        signed = sums.contrast_sum[index].square().sum(1, dtype=torch.float64).cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            arrays[f"{score['name']}/uncertainty_share"] = mean["wrong_branch"] / mean["good_control"]
            arrays[f"{score['name']}/agreement"] = signed / sums.rows(sums.contrast_squared, index).cpu().numpy()
        arrays[f"{score['name']}/general_sensitivity"] = mean["rehearsal"]
        arrays[f"{score['name']}/wrong_branch_squared_gradient"] = mean["wrong_branch"]
    return arrays


def epistemic_check(tokens: list[dict[str, Any]], tied: bool) -> dict[str, Any]:
    """How well the cheap epistemic value tracks the full squared gradient norm: Spearman's correlation over the
    random tokens, over the random tokens a measure flagged, and over the wrong-branch tokens. The cheap value is
    the output matrix's part alone; with an untied output matrix the two must agree, and the largest gap says so."""

    def correlation(chosen: list[dict[str, Any]]) -> dict[str, Any]:
        rho = profiles.spearman([t["ue_cheap"] for t in chosen], [t["ue_full"] for t in chosen])
        return {"tokens": len(chosen), "spearman": rho}

    random = [token for token in tokens if token["set"] == "random"]
    check = {
        "random_tokens": correlation(random),
        "random_tokens_flagged_uncertain": correlation([token for token in random if token["flags"]]),
        "wrong_branch_tokens": correlation([token for token in tokens if token["set"] == "wrong_branch"]),
        "output_matrix_tied_to_input_embedding": tied,
    }
    if not tied and tokens:
        gaps = [
            abs(t["ue_cheap"] - t["ue_output_matrix"]) / t["ue_output_matrix"] for t in tokens if t["ue_output_matrix"]
        ]
        check["largest_relative_gap_between_cheap_value_and_output_matrix_gradient"] = max(gaps, default=None)
    return check


@functools.lru_cache(maxsize=64)
def load_question(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def trace_turn(record: dict[str, Any], traces: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The episode and the turn of a token step 3 picked."""
    episode = load_question(question_path(traces, record["id"], ".json"))["episodes"][record["episode"]]
    return episode, episode["turns"][record["turn"]]


def trace_prefix(record: dict[str, Any], traces: Path, tokenizer: PreTrainedTokenizerFast) -> tuple[list[int], int]:
    """The ids before a picked trace token, and the token; raises when the traces no longer hold that token."""
    episode, turn = trace_turn(record, traces)
    completion = completion_ids(turn, tokenizer.eos_token_id)
    if record["pos"] >= len(completion) or completion[record["pos"]] != record["token"]:
        raise ValueError(
            f"forks.jsonl names token {record['token']} at turn {record['turn']}, place {record['pos']} of episode "
            f"{record['episode']} of {record['id']}, and the traces hold another one: rerun steps 2 and 3 on these traces."
        )
    return prompt_ids(tokenizer, episode["messages"][: turn["message_index"]]) + completion[: record["pos"]], record[
        "token"
    ]


def rehearsal_picks(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """`count` tokens of the rehearsal rows: the rows in a seeded order, again from the start when they run out, each
    with a `place` in [0, 1) along its answer."""
    if not rows:
        raise ValueError(
            "the rows file holds no rehearsal row (a row with a blank hint): general sensitivity needs them"
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    picks = []
    for number in range(count):
        row = int(order[number % len(rows)])
        picks.append(
            {"set": "rehearsal", "id": rows[row]["id"], "row": row, "place": float(rng.random()), "flags": None}
        )
    return picks


def rehearsal_prefix(
    pick: dict[str, Any], rows: list[dict[str, Any]], tokenizer: PreTrainedTokenizerFast
) -> tuple[list[int], int]:
    """The ids before a picked token of a rehearsal row's answer, and the token."""
    messages = rows[pick["row"]]["messages"]
    prompt = prompt_ids(tokenizer, messages[:-1])
    closed = list(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"])
    if closed[: len(prompt)] != prompt:
        raise ValueError(f"the chat template does not render row {pick['id']} as its prompt followed by its answer")
    place = len(prompt) + int(pick["place"] * (len(closed) - len(prompt)))
    return closed[:place], closed[place]


def memory_estimate(model: torch.nn.Module, parameters: Parameters, longest_prefix: int) -> dict[str, int]:
    """Bytes on the device: the weights, one gradient of the text parameters, the float32 signed sum, and a rough
    figure for the activations a backward pass over the longest prefix keeps (16 hidden-size and 5 MLP-size tensors
    per layer and token)."""
    config = getattr(model.config, "text_config", model.config)
    element = parameters[0][1].element_size()
    per_token = config.num_hidden_layers * (16 * config.hidden_size + 5 * config.intermediate_size) * element
    parts = {
        "weights": sum(p.numel() * p.element_size() for p in model.parameters()),
        "one_gradient": sum(p.numel() * p.element_size() for _, p in parameters),
        "signed_sum": sum(p.numel() * 4 for _, p in parameters),
        "activations_of_the_longest_prefix": longest_prefix * per_token,
    }
    return parts | {"total": sum(parts.values())}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split the uncertainty gradient by matrix and by output row.")
    add_arguments(parser)
    parser.add_argument("--traces", type=Path, default=None, help="Folder of step 1. Default: OUT/traces/t1.0")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=51, help="Seed of the rehearsal tokens.")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Tokens between two checkpoints.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N tokens of each set: a smoke run.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    domain = DOMAINS[args.domain]
    traces = args.traces or args.out / "traces" / "t1.0"
    rehearsal_rows = [row for row in domain.load_rows(args.data_dir, args.rows_file) if not domain.has_hint(row)]
    picked = [record for record in eval_vllm.load_dataset_rows(str(args.out / "forks.jsonl")) if record["selected"]]
    picked += rehearsal_picks(rehearsal_rows, REHEARSAL_TOKENS, args.seed)
    by_set = {kind: [item for item in picked if item["set"] == kind][: args.limit] for kind in TOKEN_SETS}
    items = [item for kind in TOKEN_SETS for item in by_set[kind]]
    work = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    empty = [kind for kind, chosen in by_set.items() if not chosen and kind != "random"]
    if empty:
        raise ValueError(
            f"forks.jsonl gives no token for {empty}: uncertainty share, agreement and general sensitivity each need "
            f"their set. Check forks_summary.json for how many traces were bad and how many tokens were flagged."
        )
    from_traces = [item for item in items if item["set"] != "rehearsal"]
    longest = max((trace_turn(item, traces)[1]["prompt_tokens"] + item["pos"] for item in from_traces), default=0)

    model, tokenizer = load_model(args.model, args.device)
    parameters = text_parameters(model)
    for _, parameter in parameters:
        parameter.requires_grad_(True)
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    logger.info(
        "%d tokens %s; %d text parameters in %d tensors; longest prefix %d tokens; estimated GiB: %s",
        len(items), {kind: len(chosen) for kind, chosen in by_set.items()},
        sum(p.numel() for _, p in parameters), len(parameters), longest,
        {name: round(size / 2**30, 1) for name, size in memory_estimate(model, parameters, longest).items()},
    )  # fmt: skip

    sums = Sums(parameters)
    done = sums.restore(args.out, work)
    progress = Progress("tokens", len(items), done=done)
    started, signed_sum_changed = time.monotonic(), False
    for index in range(done, len(items)):
        item = items[index]
        if item["set"] == "rehearsal":
            prefix, token = rehearsal_prefix(item, rehearsal_rows, tokenizer)
        else:
            prefix, token = trace_prefix(item, traces, tokenizer)
        values = token_pass(model, parameters, sums, item["set"], prefix, token, item.get("better"))
        sums.tokens.append(
            {"set": item["set"], "id": item["id"], "flags": item["flags"], "prefix_tokens": len(prefix), **values}
        )
        signed_sum_changed |= "better" in item
        if (index + 1) % args.checkpoint_every == 0 or index + 1 == len(items):
            sums.save(args.out, index + 1, work, signed_sum_changed)
            signed_sum_changed = False
        if index + 1 - done == 3:
            each = (time.monotonic() - started) / 3
            logger.info(
                "the first 3 tokens took %.2f s each: about %.0f minutes for the other %d, checkpoints not counted",
                each, each * (len(items) - index - 1) / 60, len(items) - index - 1,
            )  # fmt: skip
        progress.step()

    scores = ranked_scores(sums)
    write_json(
        args.out / "scores.json",
        {
            "model": args.model,
            "domain": domain.name,
            "tokens": sums.counts,
            "matrices": scores,
            "layers": layer_scores(sums, scores),
            "epistemic_check": epistemic_check(sums.tokens, tied),
        },
    )
    rows = row_scores(sums, scores)
    write_atomic(args.out / "rows.npz", lambda handle: np.savez_compressed(handle, **rows))
    write_jsonl(args.out / "token_ue.jsonl", sums.tokens)
    best = sorted((s for s in scores if s["rank"]), key=lambda s: s["rank"])[:8]
    logger.info("top matrices: %s", [(s["rank"], s["name"]) for s in best])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
