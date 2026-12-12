"""Step 2: force every sampled turn through the model and keep, per assistant token, its entropy, committal and
cheap epistemic uncertainty and the two most likely tokens, then the same position under the hint teacher.

    python -m competition_ft.uncloc.token_stats --out OUT     # reads OUT/traces/t1.0, writes OUT/stats/<id>.npz

Needs torch, transformers and numpy, and Halo's collator module (trl, datasets, Pillow) for the teacher's hint.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jinja2
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, PreTrainedTokenizerFast

from competition_ft.uncloc import profiles
from competition_ft.uncloc.artifacts import LOG_FORMAT, Progress, question_path, write_atomic, write_json, write_jsonl
from competition_ft.uncloc.domains import DOMAINS, Domain, add_arguments
from halo.data.collators.self_distill import teacher_history

logger = logging.getLogger(__name__)

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def load_model(name: str, device: str) -> tuple[torch.nn.Module, PreTrainedTokenizerFast]:
    """The frozen bf16 model on `device` and its tokenizer. The tokenizer class is pinned to the one Halo trains with:
    with mistral_common installed, AutoTokenizer would pick a backend that renders chats without the hub template."""
    tokenizer = PreTrainedTokenizerFast.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    return model.requires_grad_(False), tokenizer


def prompt_ids(tokenizer: PreTrainedTokenizerFast, messages: list[dict[str, Any]]) -> list[int]:
    """The ids the model reads before it answers `messages`, which end on a user turn."""
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)
    return list(encoded["input_ids"])


def teacher_messages(messages: list[dict[str, Any]], row: dict[str, Any], domain: Domain) -> list[dict[str, Any]]:
    """`messages` as the hint teacher reads them: Halo appends the row's hint to the last user turn."""
    return teacher_history(
        messages,
        row,
        hint_template=domain.hint_template,
        answer_field=domain.answer_field,
        solution_field=domain.solution_field,
    )


def completion_ids(turn: dict[str, Any], eos_id: int) -> list[int]:
    """The ids the model sampled in `turn`. A turn that stopped ends on the stop token, which is put back when the
    server left it out of its reply."""
    ids = list(turn["token_ids"])
    if turn["finish_reason"] == "stop" and (not ids or ids[-1] != eos_id):
        ids.append(eos_id)
    return ids


def reads_back_as_sampled(
    tokenizer: PreTrainedTokenizerFast, messages: list[dict[str, Any]], prompt: list[int], completion: list[int]
) -> bool:
    """Whether the chat template turns the reply's text, the last of `messages`, back into the ids that were sampled.
    Later turns were conditioned on that rendering, and this step on the sampled ids."""
    try:
        closed = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"]
    except jinja2.TemplateError:  # the hub template refuses an empty assistant turn
        return False
    eos_id = tokenizer.eos_token_id
    return list(closed) == prompt + (completion if completion[-1] == eos_id else [*completion, eos_id])


def next_token_logprobs(model: torch.nn.Module, input_ids: list[int], count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For the last `count` positions of `input_ids`: the float32 log-probs [count, vocab] of the next token, and the
    hidden states [count, hidden] the output matrix reads there, after the last norm."""
    ids = torch.tensor([input_ids], device=model.device)
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state[0, -count:]
    logits = model.get_output_embeddings()(hidden).float()
    return logits.log_softmax(-1), hidden.float()


def cheap_epistemic(logp: torch.Tensor, hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """The squared norm of the gradient of p(token) with respect to the output matrix W, for logits W h:
    p_y^2 * (1 - 2 p_y + sum_v p_v^2) * |h|^2. The bracket is |e_y - p|^2, summed here from the other tokens alone,
    as (sum of their p_v)^2 plus the sum of their p_v^2, which keeps its digits when p_y is near 1."""
    rows = torch.arange(len(tokens), device=logp.device)
    others = logp.exp()
    others[rows, tokens] = 0.0
    spread = others.sum(-1).square() + others.square().sum(-1)
    return (2 * logp[rows, tokens]).exp() * spread * hidden.square().sum(-1)


def student_measures(logp: torch.Tensor, hidden: torch.Tensor, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per position: entropy in nats, p of the sampled token, committal uncertainty p(1-p), the cheap epistemic
    value, and the two most likely tokens with their p."""
    p = logp.exp()
    p_token = p[torch.arange(len(tokens), device=logp.device), tokens]
    top_p, top_id = p.topk(2, dim=-1)
    return {
        "entropy": -(p * logp).sum(-1),
        "p": p_token,
        "uc": p_token * (1 - p_token),
        "cheap": cheap_epistemic(logp, hidden, tokens),
        "top_id": top_id,
        "top_p": top_p,
    }


def teacher_measures(logp: torch.Tensor, tokens: torch.Tensor, top_id: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per position under the hint teacher: its top token and that token's log-prob, and its log-probs of the sampled
    token and of the student's two most likely tokens."""
    t_top_lp, t_top_id = logp.max(-1)
    rows = torch.arange(len(tokens), device=logp.device)
    return {
        "t_top_id": t_top_id,
        "t_top_lp": t_top_lp,
        "t_lp_token": logp[rows, tokens],
        "t_lp_top": logp.gather(1, top_id),
    }


@torch.no_grad()
def score_question(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerFast,
    question: dict[str, Any],
    row: dict[str, Any],
    domain: Domain,
) -> dict[str, np.ndarray]:
    """The arrays of one question's file: one entry per sampled assistant token, in order of episode, turn and
    position; one per turn (`turn_*`) for the checks against what the server reported: a prompt of another length,
    a text that does not read back as the sampled ids, a stop token put back, and the mean gap to its log-probs;
    and the episodes' `scores`."""
    token_columns: dict[str, list[np.ndarray]] = {}
    turn_columns: dict[str, list[Any]] = {}
    for episode in question["episodes"]:
        for turn_index, turn in enumerate(episode["turns"]):
            history = episode["messages"][: turn["message_index"]]
            completion = completion_ids(turn, tokenizer.eos_token_id)
            if not completion:  # a turn cut before its first token sampled nothing
                continue
            prompt = prompt_ids(tokenizer, history)
            tokens = torch.tensor(completion, device=model.device)
            logp, hidden = next_token_logprobs(model, prompt + completion[:-1], len(completion))
            measures = student_measures(logp, hidden, tokens)
            hinted = prompt_ids(tokenizer, teacher_messages(history, row, domain))
            teacher_logp, _ = next_token_logprobs(model, hinted + completion[:-1], len(completion))
            measures |= teacher_measures(teacher_logp, tokens, measures["top_id"])
            measures |= {
                "episode": torch.full_like(tokens, episode["sample"]),
                "turn": torch.full_like(tokens, turn_index),
                "pos": torch.arange(len(completion)),
                "token": tokens,
            }
            for name, values in measures.items():
                token_columns.setdefault(name, []).append(values.cpu().numpy())
            served = torch.tensor(turn["logprobs"], device=model.device)
            closed = episode["messages"][: turn["message_index"] + 1]
            checks = {
                "turn_episode": episode["sample"],
                "turn_index": turn_index,
                "turn_tokens": len(completion),
                "turn_prompt_bad": len(prompt) != turn["prompt_tokens"],
                "turn_retok_bad": not reads_back_as_sampled(tokenizer, closed, prompt, completion),
                "turn_stop_added": len(completion) > len(turn["token_ids"]),
                "turn_logprob_gap": (measures["p"].log()[: len(served)] - served).abs().mean().item(),
            }
            for name, value in checks.items():
                turn_columns.setdefault(name, []).append(value)
    arrays = {name: np.concatenate(parts) for name, parts in token_columns.items()}
    for name in ("episode", "turn", "pos", "token", "top_id", "t_top_id"):
        arrays[name] = arrays[name].astype(np.int32)
    arrays |= {name: np.array(values) for name, values in turn_columns.items()}
    arrays["scores"] = np.array([episode["score"] for episode in question["episodes"]], dtype=np.float32)
    arrays["id"] = np.array(question["id"])
    arrays["domain"] = np.array(question["domain"])
    return arrays


def summarize(stats: list[dict[str, np.ndarray]], table: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts, the share of turns that differ from what the server reported, and how the profiles go with the scores."""
    turns = sum(len(q["turn_tokens"]) for q in stats)
    tokens = sum(int(q["turn_tokens"].sum()) for q in stats)
    gaps = np.concatenate([q["turn_logprob_gap"] * q["turn_tokens"] for q in stats]) if stats else np.array([])
    differs = {
        name: sum(int(q[column].sum()) for q in stats) / max(turns, 1)
        for name, column in (
            ("prompt_length_differs", "turn_prompt_bad"),
            ("text_reads_back_differently", "turn_retok_bad"),
            ("stop_token_put_back", "turn_stop_added"),
        )
    }
    return {
        "questions": len(stats),
        "traces": sum(len(q["scores"]) for q in stats),
        "turns": turns,
        "tokens": tokens,
        "share_of_turns": differs,
        "mean_abs_gap_to_server_logprob": float(np.nansum(gaps) / max(tokens, 1)),
        "spearman_of_profile_with_mean_score": profiles.score_correlations(table),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Per-token uncertainty of every trace, student and hint teacher.")
    add_arguments(parser)
    parser.add_argument("--traces", type=Path, default=None, help="Folder of step 1. Default: OUT/traces/t1.0")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    domain = DOMAINS[args.domain]
    traces = sorted((args.traces or args.out / "traces" / "t1.0").glob("*.json"))
    folder = args.out / "stats"
    todo = [path for path in traces if not question_path(folder, path.stem, ".npz").exists()]
    logger.info("%d questions with traces, %d already scored", len(traces), len(traces) - len(todo))
    if todo:
        rows = {row["id"]: row for row in domain.load_rows(args.data_dir, args.rows_file)}
        model, tokenizer = load_model(args.model, args.device)
        progress = Progress("questions", len(traces), done=len(traces) - len(todo))
        for path in todo:
            question = json.loads(path.read_text(encoding="utf-8"))
            arrays = score_question(model, tokenizer, question, rows[question["id"]], domain)
            write_atomic(
                question_path(folder, path.stem, ".npz"), lambda handle, a=arrays: np.savez_compressed(handle, **a)
            )
            progress.step()

    stats = profiles.load_stats(folder)
    table = [profiles.question_profile(question) for question in stats]
    write_jsonl(args.out / "question_table.jsonl", table)
    summary = summarize(stats, table)
    write_json(args.out / "token_stats_summary.json", summary)
    logger.info("%s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
