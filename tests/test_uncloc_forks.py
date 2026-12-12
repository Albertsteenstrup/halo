"""CPU tests for step 3 of experiment 051 on hand-made traces: the bad-trace rule, each condition of the wrong-branch
rule, the better token and its check against good traces, and the capped selection."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from competition_ft.uncloc import forks

# Limits a token must reach to count as uncertain, in place of the 80th percentile of real traces.
LIMITS = {"entropy": 1.0, "uc": 0.2, "cheap": 5.0}
OTHER = 90


def sure(token: int, turn: int = 0) -> dict:
    """A token the model sampled with p 0.99, which the teacher also puts first."""
    return {
        "token": token, "turn": turn, "entropy": 0.05, "uc": 0.0099, "cheap": 0.01, "p": 0.99,
        "top_id": (token, OTHER), "top_p": (0.99, 0.005), "t_top_id": token, "t_lp_token": -0.01,
    }  # fmt: skip


def fork(token: int, turn: int = 0, **changes) -> dict:
    """A token that meets every condition of a wrong-branch token: high entropy, p 0.4 beside a token at 0.5 that
    the teacher puts first."""
    values = {
        "token": token, "turn": turn, "entropy": 1.5, "uc": 0.24, "cheap": 9.0, "p": 0.4,
        "top_id": (OTHER, token), "top_p": (0.5, 0.4), "t_top_id": OTHER, "t_lp_token": -2.0,
    }  # fmt: skip
    return values | changes


def question(question_id: str, scores: list[float], traces: list[list[dict]], domain: str = "toy") -> dict:
    """The arrays step 2 writes for one question, from one token list per trace."""
    columns: dict[str, list] = {name: [] for name in ("episode", "pos", *sure(0))}
    for episode, tokens in enumerate(traces):
        position = 0
        for index, token in enumerate(tokens):
            position = 0 if index and tokens[index - 1]["turn"] != token["turn"] else position
            columns["episode"].append(episode)
            columns["pos"].append(position)
            position += 1
            for name, value in token.items():
                columns[name].append(value)
    arrays = {name: np.array(values) for name, values in columns.items()}
    arrays |= {"scores": np.array(scores, dtype=np.float32), "id": np.array(question_id), "domain": np.array(domain)}
    return arrays


def found(question_arrays: dict) -> tuple[list[dict], list[dict], dict]:
    return forks.candidates(question_arrays, LIMITS)


class BadTraceTest(unittest.TestCase):
    def test_with_scores_of_0_and_1_a_bad_trace_scores_0(self):
        for scores, bad in (([1, 0, 1], [0, 1, 0]), ([0, 0, 0], [1, 1, 1]), ([1, 1, 1], [0, 0, 0])):
            self.assertEqual(forks.bad_traces(np.array(scores, dtype=np.float32)).tolist(), [bool(b) for b in bad])

    def test_the_general_rule_with_a_graded_scorer(self):
        def share_of_steps_right(steps: str) -> float:
            return steps.count("y") / len(steps)

        reaches_one = np.array([share_of_steps_right(s) for s in ("yyyy", "yyyn", "yynn", "ynnn")], dtype=np.float32)
        self.assertEqual(reaches_one.tolist(), [1.0, 0.75, 0.5, 0.25])
        self.assertEqual(forks.bad_traces(reaches_one).tolist(), [False, False, True, True])
        none_reaches_one = np.array([share_of_steps_right(s) for s in ("yyyn", "yynn", "nnnn")], dtype=np.float32)
        self.assertEqual(forks.bad_traces(none_reaches_one).tolist(), [True, True, True])


class WrongBranchRuleTest(unittest.TestCase):
    def wrong_tokens(self, token: dict, scores=(0.0, 1.0)) -> list[dict]:
        wrong, _, _ = found(question("q", list(scores), [[sure(1), token], [sure(2), sure(3)]]))
        return wrong

    def test_a_token_that_meets_every_condition_is_a_wrong_branch_token(self):
        (record,) = self.wrong_tokens(fork(7))
        self.assertEqual(
            (record["set"], record["id"], record["episode"], record["turn"], record["pos"]),
            ("wrong_branch", "q", 0, 0, 1),
        )
        self.assertEqual((record["token"], record["better"]), (7, OTHER))
        self.assertEqual(record["flags"], ["entropy", "committal", "epistemic"])
        self.assertEqual((record["good_next"], record["check"]), ([], None))

    def test_the_same_token_on_a_good_trace_is_a_control_token(self):
        wrong, control, _ = found(question("q", [1.0, 1.0], [[sure(1), fork(7)], [sure(2)]]))
        self.assertEqual(wrong, [])
        self.assertEqual([(r["set"], r["token"], r["pos"]) for r in control], [("good_control", 7, 1)])
        self.assertNotIn("better", control[0])

    def test_a_token_no_measure_flags_is_not_one(self):
        self.assertEqual(self.wrong_tokens(fork(7, entropy=0.9, uc=0.19, cheap=4.9)), [])

    def test_each_measure_alone_flags_a_token_and_is_recorded(self):
        low = {"entropy": 0.9, "uc": 0.19, "cheap": 4.9}
        high = {"entropy": 1.0, "uc": 0.2, "cheap": 5.0}
        for measure, name in (("entropy", "entropy"), ("uc", "committal"), ("cheap", "epistemic")):
            (record,) = self.wrong_tokens(fork(7, **(low | {measure: high[measure]})))
            self.assertEqual(record["flags"], [name])

    def test_the_sampled_token_needs_p_of_5_percent(self):
        self.assertEqual(self.wrong_tokens(fork(7, p=0.049, top_p=(0.9, 0.049))), [])
        self.assertEqual(len(self.wrong_tokens(fork(7, p=0.05, top_p=(0.9, 0.05)))), 1)

    def test_one_other_token_needs_p_of_5_percent(self):
        sampled_first = {"top_id": (7, OTHER), "t_top_id": OTHER}
        self.assertEqual(self.wrong_tokens(fork(7, p=0.96, top_p=(0.96, 0.04), **sampled_first)), [])
        self.assertEqual(len(self.wrong_tokens(fork(7, p=0.9, top_p=(0.9, 0.05), **sampled_first))), 1)

    def test_the_teacher_has_to_put_another_token_first(self):
        self.assertEqual(self.wrong_tokens(fork(7, t_top_id=7)), [])
        (record,) = self.wrong_tokens(fork(7, t_top_id=55))
        self.assertEqual(record["better"], 55)

    def test_a_trace_is_only_searched_when_it_is_bad(self):
        self.assertEqual(len(self.wrong_tokens(fork(7), scores=(0.0, 0.0))), 1)
        self.assertEqual(self.wrong_tokens(fork(7), scores=(1.0, 0.0)), [])


class LimitsTest(unittest.TestCase):
    def test_the_limit_starts_the_top_fifth_of_all_trace_tokens(self):
        tokens = [sure(i) | {"entropy": float(i), "uc": float(10 - i), "cheap": 1.0} for i in range(1, 11)]
        stats = [question("a", [1.0], [tokens[:5]]), question("b", [0.0], [tokens[5:]])]
        limits = forks.uncertainty_limits(stats)
        flagged = np.concatenate([forks.uncertain(q, limits) for q in stats])
        self.assertEqual(flagged[:, 0].tolist(), [False] * 8 + [True] * 2)
        self.assertEqual(flagged[:, 1].tolist(), [True] * 2 + [False] * 8)
        self.assertTrue(flagged[:, 2].all())


class SharedPrefixTest(unittest.TestCase):
    def test_good_traces_on_the_same_prefix_give_the_check(self):
        bad = [sure(5), sure(6), fork(7), fork(8)]
        good_a = [sure(5), sure(6), sure(OTHER) | {"t_lp_token": -0.5}, sure(8)]
        good_b = [sure(5), sure(6), sure(7), sure(3) | {"t_lp_token": -3.0}]
        wrong, _, counts = found(question("q", [0.0, 1.0, 1.0], [bad, good_a, good_b]))
        first, second = wrong
        self.assertEqual((first["token"], first["good_next"], first["check"]), (7, [7, OTHER], True))
        self.assertEqual((second["token"], second["good_next"], second["check"]), (8, [3], False))
        self.assertEqual(counts["partings_of_a_bad_and_a_good_trace"], 2)
        self.assertEqual(counts["partings_where_the_teacher_prefers_the_good_token"], 1)

    def test_no_good_trace_or_another_prefix_leaves_no_check(self):
        wrong, _, counts = found(question("q", [0.0, 1.0], [[sure(5), fork(7)], [sure(4), sure(OTHER)]]))
        self.assertEqual((wrong[0]["good_next"], wrong[0]["check"]), ([], None))
        self.assertEqual(counts["partings_of_a_bad_and_a_good_trace"], 1)
        wrong, _, counts = found(question("q", [0.0, 0.0], [[sure(5), fork(7)], [sure(5), sure(OTHER)]]))
        self.assertIsNone(wrong[0]["check"])
        self.assertEqual(counts["partings_of_a_bad_and_a_good_trace"], 0)

    def test_a_prefix_is_shared_across_a_turn_only_when_the_turns_end_alike(self):
        bad = [sure(5), sure(2), fork(7, turn=1)]
        same_turns = [sure(5), sure(2), sure(OTHER, turn=1)]
        longer_turn = [sure(5), sure(2), sure(OTHER, turn=0)]
        wrong, _, _ = found(question("q", [0.0, 1.0], [bad, same_turns]))
        self.assertEqual((wrong[0]["turn"], wrong[0]["pos"], wrong[0]["good_next"]), (1, 0, [OTHER]))
        wrong, _, counts = found(question("q", [0.0, 1.0], [bad, longer_turn]))
        self.assertEqual(wrong[0]["good_next"], [])
        self.assertEqual(counts["partings_of_a_bad_and_a_good_trace"], 0)


def many_questions(domains=("a", "b", "c"), per_domain=5, traces=2, tokens=6) -> list[dict]:
    """Questions whose every trace is bad and holds `tokens` wrong-branch tokens."""
    return [
        question(f"{domain}{number}", [0.0] * traces, [[fork(10 + i) for i in range(tokens)]] * traces, domain)
        for domain in domains
        for number in range(per_domain)
    ]


class SelectionTest(unittest.TestCase):
    def all_wrong(self, stats: list[dict]) -> list[dict]:
        return [record for q in stats for record in found(q)[0]]

    def test_a_trace_gives_its_four_earliest_tokens(self):
        tokens = [fork(1), fork(2), fork(3, turn=1), fork(4, turn=1), fork(5, turn=1), fork(6, turn=2)]
        records = self.all_wrong([question("q", [0.0], [tokens])])
        chosen = forks.spread(records[::-1], cap=100, rng=np.random.default_rng(0))
        self.assertEqual(sorted((r["turn"], r["pos"]) for r in chosen), [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_skip_opening_drops_the_opening_and_spaces_the_rest_evenly(self):
        records = self.all_wrong([question("q", [0.0], [[fork(i) for i in range(forks.OPENING + 10)]])])
        chosen = forks.spread(records[::-1], cap=100, rng=np.random.default_rng(0), skip_opening=True)
        first = forks.OPENING
        self.assertEqual(sorted(r["pos"] for r in chosen), [first, first + 3, first + 6, first + 9])

    def test_skip_opening_gives_nothing_for_a_trace_that_ends_in_its_opening(self):
        records = self.all_wrong([question("q", [0.0], [[fork(i) for i in range(forks.OPENING)]])])
        self.assertEqual(forks.spread(records, cap=100, rng=np.random.default_rng(0), skip_opening=True), [])

    def test_the_cap_is_spread_over_questions_and_domains(self):
        records = self.all_wrong(many_questions())
        self.assertEqual(len(records), 180)
        chosen = forks.spread(records, cap=20, rng=np.random.default_rng(0))
        self.assertEqual(len(chosen), 20)
        per_question = Counter(r["id"] for r in chosen)
        self.assertEqual(len(per_question), 15)
        self.assertEqual(sorted(set(per_question.values())), [1, 2])
        self.assertEqual(sorted(Counter(r["domain"] for r in chosen).values()), [6, 7, 7])
        self.assertEqual(max(Counter((r["id"], r["episode"]) for r in chosen).values()), 1)

    def test_without_a_binding_cap_every_trace_gives_at_most_four(self):
        chosen = forks.spread(self.all_wrong(many_questions()), cap=3000, rng=np.random.default_rng(0))
        self.assertEqual(len(chosen), 15 * 2 * 4)
        self.assertEqual(set(Counter((r["id"], r["episode"]) for r in chosen).values()), {4})

    def test_the_seed_fixes_the_choice(self):
        records = self.all_wrong(many_questions())
        picks = [
            [(r["id"], r["episode"], r["pos"]) for r in forks.spread(records, 7, np.random.default_rng(seed))]
            for seed in (3, 3, 4)
        ]
        self.assertEqual(picks[0], picks[1])
        self.assertNotEqual(picks[0], picks[2])


class FindForksTest(unittest.TestCase):
    def setUp(self):
        self.stats = many_questions(per_domain=2) + [question("g1", [1.0] * 3, [[sure(1), fork(7), sure(3)]] * 3, "a")]

    def test_caps_sets_and_summary(self):
        with (
            mock.patch.object(forks, "WRONG_BRANCH_CAP", 10),
            mock.patch.object(forks, "GOOD_CONTROL_CAP", 2),
            mock.patch.object(forks, "RANDOM_CAP", 5),
        ):
            records, summary = forks.find_forks(self.stats, seed=1)
        by_set = Counter((r["set"], r["selected"]) for r in records)
        self.assertEqual(by_set[("wrong_branch", True)], 10)
        self.assertEqual(by_set[("wrong_branch", False)], 72 - 10)
        self.assertEqual(by_set[("good_control", True)], 2)
        self.assertEqual(by_set[("random", True)], 5)
        self.assertEqual(summary["selected"], {"wrong_branch": 10, "good_control": 2, "random": 5})
        self.assertEqual((summary["tokens"], summary["traces"], summary["bad_traces"]), (81, 15, 12))
        self.assertEqual((summary["questions_with_a_bad_trace"], summary["wrong_branch_tokens"]), (6, 72))
        self.assertEqual(summary["wrong_branch_tokens_by_flag"], {"entropy": 72, "committal": 72, "epistemic": 72})
        self.assertEqual(sum(summary["selected_wrong_branch_by_domain"].values()), 10)
        self.assertIsNone(summary["share_of_partings_where_the_teacher_prefers_the_good_token"])
        place = lambda r: (r["id"], r["episode"], r["turn"], r["pos"])  # noqa: E731
        selected = [place(r) for r in records if r["selected"]]
        self.assertEqual(len(selected), len(set(selected)))

    def test_random_tokens_stop_at_the_pool(self):
        with mock.patch.object(forks, "RANDOM_CAP", 1000):
            records, summary = forks.find_forks(self.stats, seed=1)
        self.assertEqual(
            summary["selected"]["random"],
            81 - summary["selected"]["wrong_branch"] - summary["selected"]["good_control"],
        )
        self.assertEqual(summary["selected"]["wrong_branch"], 6 * 2 * 4)
        self.assertEqual(summary["selected"]["good_control"], 3)

    def test_main_writes_the_same_file_for_the_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "stats").mkdir()
            for arrays in self.stats:
                np.savez_compressed(out / "stats" / f"{arrays['id']}.npz", **arrays)
            self.assertEqual(forks.main(["--out", tmp, "--seed", "5"]), 0)
            first = (out / "forks.jsonl").read_bytes()
            self.assertEqual(forks.main(["--out", tmp, "--seed", "5"]), 0)
            self.assertEqual((out / "forks.jsonl").read_bytes(), first)
            records = [json.loads(line) for line in first.decode().splitlines()]
            summary = json.loads((out / "forks_summary.json").read_text())
        self.assertEqual(Counter(r["set"] for r in records), {"wrong_branch": 72, "good_control": 3, "random": 30})
        self.assertEqual(summary["wrong_branch_tokens"], 72)
        self.assertEqual(set(summary["uncertainty_limits"]), {"entropy", "committal", "epistemic"})


if __name__ == "__main__":
    unittest.main()
