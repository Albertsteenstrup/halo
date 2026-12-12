"""Step 3: mark the bad traces, find their wrong-branch tokens with the token the hint teacher prefers there, and
pick the tokens step 4 takes gradients at. numpy only.

    python -m competition_ft.uncloc.forks --out OUT     # reads OUT/stats, writes OUT/forks.jsonl
    python -m competition_ft.uncloc.forks --out OUT2 --stats OUT/stats --skip-opening     # tokens past each reply's opening
"""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from competition_ft.uncloc import profiles
from competition_ft.uncloc.artifacts import LOG_FORMAT, write_json, write_jsonl

logger = logging.getLogger(__name__)

# A trace this far below the best trace of its question is bad.
BAD_GAP = 0.5
# A token is uncertain when a measure puts it in this top share of all trace tokens.
TOP_SHARE = 0.2
# The sampled token and one other token each need this probability.
MIN_P = 0.05
PER_TRACE = 4
# The first tokens of a reply decide how it opens (a tag, a code fence, prose); `--skip-opening` leaves them out.
OPENING = 16
PLACES = (("first_4", 0, 4), ("4_to_15", 4, 16), ("16_to_63", 16, 64), ("64_on", 64, None))
WRONG_BRANCH_CAP = 3000
GOOD_CONTROL_CAP = 1000
RANDOM_CAP = 500
# The name each measure of step 2 flags a token under.
FLAG_NAMES = dict(zip(profiles.MEASURES, ("entropy", "committal", "epistemic"), strict=True))

Question = dict[str, np.ndarray]


def bad_traces(scores: np.ndarray) -> np.ndarray:
    """Per trace of one question: True when it scores at least `BAD_GAP` below the best trace, or below 1.0 when no
    trace reaches 1.0. With scores of 0 and 1 that is a trace that scores 0."""
    best = scores.max()
    return (best - scores >= BAD_GAP - 1e-9) | ((best < 1.0) & (scores < 1.0))


def uncertainty_limits(stats: list[Question]) -> dict[str, float]:
    """Per measure, the value from which a token is in the top `TOP_SHARE` of all trace tokens."""
    return {m: float(np.quantile(np.concatenate([q[m] for q in stats]), 1 - TOP_SHARE)) for m in profiles.MEASURES}


def uncertain(question: Question, limits: dict[str, float]) -> np.ndarray:
    """[tokens, measures] of bool: which measures put each token in the top share."""
    return np.stack([question[measure] >= limits[measure] for measure in profiles.MEASURES], axis=1)


def contested(question: Question) -> np.ndarray:
    """Per token: the sampled token and one other token both have p >= `MIN_P`."""
    sampled_is_top = question["token"] == question["top_id"][:, 0]
    other_p = np.where(sampled_is_top, question["top_p"][:, 1], question["top_p"][:, 0])
    return (question["p"] >= MIN_P) & (other_p >= MIN_P)


def shared_prefixes(question: Question, bad: np.ndarray) -> tuple[dict[int, list[int]], list[bool]]:
    """Compare every bad trace with every good trace of the question, token by token from the first turn.

    Returns the next tokens of the good traces that share the prefix of a bad trace's token, by that token's index,
    and, for each point where a bad and a good trace part, whether the hint teacher gives the good trace's token the
    higher log-prob. Two traces share a prefix while turn and token are equal, which also makes their earlier
    observations equal.
    """
    spans = {int(e): np.flatnonzero(question["episode"] == e) for e in np.unique(question["episode"])}
    key = question["turn"].astype(np.int64) * (int(question["token"].max()) + 1) + question["token"]
    next_tokens: dict[int, set[int]] = {}
    parting: dict[tuple[int, int], bool] = {}
    for b in (e for e in spans if bad[e]):
        for g in (e for e in spans if not bad[e]):
            ours, theirs = spans[b], spans[g]
            length = min(len(ours), len(theirs))
            differs = np.flatnonzero(key[ours[:length]] != key[theirs[:length]])
            shared = int(differs[0]) if len(differs) else length
            for offset in range(min(shared + 1, length)):
                if question["turn"][ours[offset]] == question["turn"][theirs[offset]]:
                    next_tokens.setdefault(int(ours[offset]), set()).add(int(question["token"][theirs[offset]]))
            if shared < length and question["turn"][ours[shared]] == question["turn"][theirs[shared]]:
                prefers_good = question["t_lp_token"][theirs[shared]] > question["t_lp_token"][ours[shared]]
                parting[int(ours[shared]), int(question["token"][theirs[shared]])] = bool(prefers_good)
    return {index: sorted(tokens) for index, tokens in next_tokens.items()}, list(parting.values())


def token_record(question: Question, index: int, kind: str, flags: np.ndarray) -> dict[str, Any]:
    """What step 4 needs to find a token again, with the values that made it a candidate."""
    return {
        "set": kind,
        "selected": True,
        "id": str(question["id"]),
        "domain": str(question["domain"]),
        "episode": int(question["episode"][index]),
        "turn": int(question["turn"][index]),
        "pos": int(question["pos"][index]),
        "token": int(question["token"][index]),
        "flags": [FLAG_NAMES[m] for m, flagged in zip(profiles.MEASURES, flags[index], strict=True) if flagged],
        "entropy": float(question["entropy"][index]),
        "p": float(question["p"][index]),
        "uc": float(question["uc"][index]),
        "cheap": float(question["cheap"][index]),
    }


def candidates(question: Question, limits: dict[str, float]) -> tuple[list[dict], list[dict], dict[str, int]]:
    """The wrong-branch tokens of the question's bad traces, the tokens of its good traces that are as uncertain and
    as contested, and counts for the summary.

    A wrong-branch token is uncertain, contested, and not the hint teacher's top token; that top token is its
    `better` token. `good_next` holds the next tokens of good traces that share its prefix, and `check` says whether
    the better token is one of them (None when no good trace shares the prefix).
    """
    bad = bad_traces(question["scores"])
    on_bad = bad[question["episode"]]
    flags = uncertain(question, limits)
    open_choice = flags.any(axis=1) & contested(question)
    wrong = on_bad & open_choice & (question["t_top_id"] != question["token"])
    next_tokens, parting = shared_prefixes(question, bad)
    wrong_records = []
    for index in np.flatnonzero(wrong):
        good_next = next_tokens.get(int(index))
        better = int(question["t_top_id"][index])
        record = token_record(question, int(index), "wrong_branch", flags)
        record |= {
            "better": better,
            "good_next": good_next or [],
            "check": None if good_next is None else better in good_next,
        }
        wrong_records.append(record)
    control_records = [
        token_record(question, int(i), "good_control", flags) for i in np.flatnonzero(~on_bad & open_choice)
    ]
    counts = {
        "traces": len(bad),
        "bad_traces": int(bad.sum()),
        "questions_with_a_bad_trace": int(bad.any()),
        "uncertain_tokens_on_bad_traces": int((on_bad & flags.any(axis=1)).sum()),
        "partings_of_a_bad_and_a_good_trace": len(parting),
        "partings_where_the_teacher_prefers_the_good_token": sum(parting),
    }
    return wrong_records, control_records, counts


def spread(records: list[dict], cap: int, rng: np.random.Generator, skip_opening: bool = False) -> list[dict]:
    """Up to `cap` of `records`: `PER_TRACE` of each trace, then one token per question in turn, the questions in a
    seeded order that goes through the domains one after another. A trace gives its earliest tokens; with
    `skip_opening` it gives tokens evenly spaced over those from place `OPENING` of their reply on."""
    per_trace: dict[tuple[str, int], list[dict]] = {}
    for record in sorted(records, key=lambda r: (r["turn"], r["pos"])):
        if not skip_opening or record["pos"] >= OPENING:
            per_trace.setdefault((record["id"], record["episode"]), []).append(record)
    for trace, kept in per_trace.items():
        picks = np.linspace(0, len(kept) - 1, PER_TRACE).round().astype(int) if skip_opening else range(PER_TRACE)
        per_trace[trace] = [kept[index] for index in sorted(set(picks)) if index < len(kept)]
    per_question: dict[str, list[tuple[int, int, dict]]] = {}
    for (question_id, episode), kept in per_trace.items():
        per_question.setdefault(question_id, []).extend((rank, episode, record) for rank, record in enumerate(kept))
    by_domain: dict[str, list[str]] = {}
    for question_id, entries in sorted(per_question.items()):
        by_domain.setdefault(entries[0][2]["domain"], []).append(question_id)
    ordered: list[tuple[int, int, str, dict]] = []
    for domain, question_ids in sorted(by_domain.items()):
        for place, position in enumerate(rng.permutation(len(question_ids))):
            entries = sorted(per_question[question_ids[position]], key=lambda entry: entry[:2])
            ordered.extend((round_, place, domain, entry[2]) for round_, entry in enumerate(entries))
    ordered.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in ordered[:cap]]


def random_tokens(
    stats: list[Question], limits: dict[str, float], taken: list[dict], cap: int, rng: np.random.Generator
) -> list[dict]:
    """Up to `cap` tokens drawn evenly from all trace tokens that are not in `taken`."""
    used = {(r["id"], r["episode"], r["turn"], r["pos"]) for r in taken}
    sizes = np.cumsum([len(question["token"]) for question in stats])
    picked: list[dict] = []
    for flat in rng.permutation(int(sizes[-1])):
        which = int(np.searchsorted(sizes, flat, side="right"))
        question = stats[which]
        record = token_record(
            question, int(flat - (sizes[which - 1] if which else 0)), "random", uncertain(question, limits)
        )
        if (record["id"], record["episode"], record["turn"], record["pos"]) not in used:
            picked.append(record)
        if len(picked) == cap:
            break
    return picked


def find_forks(stats: list[Question], seed: int, skip_opening: bool = False) -> tuple[list[dict], dict[str, Any]]:
    """Every wrong-branch token (`selected` on those step 4 uses), the selected control and random tokens, and the
    summary. `skip_opening` picks the wrong-branch and control tokens as `spread` describes."""
    rng = np.random.default_rng(seed)
    limits = uncertainty_limits(stats)
    wrong: list[dict] = []
    control: list[dict] = []
    counts: Counter[str] = Counter()
    for question in stats:
        wrong_records, control_records, question_counts = candidates(question, limits)
        wrong += wrong_records
        control += control_records
        counts.update(question_counts)
    chosen = spread(wrong, WRONG_BRANCH_CAP, rng, skip_opening)
    chosen_ids = {id(record) for record in chosen}
    for record in wrong:
        record["selected"] = id(record) in chosen_ids
    control = spread(control, GOOD_CONTROL_CAP, rng, skip_opening)
    random = random_tokens(stats, limits, chosen + control, RANDOM_CAP, rng)
    checked = [record for record in wrong if record["check"] is not None]
    partings = counts["partings_of_a_bad_and_a_good_trace"]
    summary = {
        "tokens": sum(len(question["token"]) for question in stats),
        "uncertainty_limits": {FLAG_NAMES[measure]: limit for measure, limit in limits.items()},
        **counts,
        "share_of_partings_where_the_teacher_prefers_the_good_token": (
            counts["partings_where_the_teacher_prefers_the_good_token"] / partings if partings else None
        ),
        "wrong_branch_tokens": len(wrong),
        "wrong_branch_tokens_by_flag": dict(Counter(flag for record in wrong for flag in record["flags"])),
        "wrong_branch_tokens_with_a_good_trace_on_the_same_prefix": len(checked),
        "of_those_the_better_token_is_a_good_trace_token": sum(record["check"] for record in checked),
        "of_those_a_good_trace_took_the_sampled_token": sum(
            record["token"] in record["good_next"] for record in checked
        ),
        "selected": {"wrong_branch": len(chosen), "good_control": len(control), "random": len(random)},
        "skip_opening": skip_opening,
        "selected_wrong_branch_by_place_in_reply": {
            name: sum(first <= record["pos"] and (last is None or record["pos"] < last) for record in chosen)
            for name, first, last in PLACES
        },
        "selected_wrong_branch_by_domain": dict(sorted(Counter(record["domain"] for record in chosen).items())),
        "selected_wrong_branch_questions": len({record["id"] for record in chosen}),
    }
    return wrong + control + random, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Find the wrong-branch tokens and pick the tokens of step 4.")
    parser.add_argument("--out", type=Path, required=True, help="Folder of the run: reads OUT/stats.")
    parser.add_argument("--stats", type=Path, default=None, help="Folder of step 2, when it is not OUT/stats.")
    parser.add_argument(
        "--skip-opening",
        action="store_true",
        help=f"Leave out the first {OPENING} tokens of every reply and spread a trace's tokens over the rest.",
    )
    parser.add_argument("--seed", type=int, default=51, help="Seed of the question order and of the random tokens.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    stats = profiles.load_stats(args.stats or args.out / "stats")
    records, summary = find_forks(stats, args.seed, args.skip_opening)
    write_jsonl(args.out / "forks.jsonl", records)
    write_json(args.out / "forks_summary.json", summary)
    logger.info("%s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
