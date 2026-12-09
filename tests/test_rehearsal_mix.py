"""CPU tests for the 034 `rehearse` and `rehearse-v2` mixes: DualDB rows unchanged, rehearsal rows target the base
answer, filters hold."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT.parent / "data_v1"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition_ft.build_diag_opsd_data import SYSTEM_PROMPT_SINGLE, extract_gold_sql  # noqa: E402
from competition_ft.data_gen import build_rehearsal_mix as m  # noqa: E402

DIAG = DATA / "diag_opsd.jsonl"
SQALE = DATA / "dense_clean" / "sqale2_train_clean_dense_clean.jsonl"
EVAL = DATA / "eval.jsonl"
BASE_ANSWERS = DATA / "rehearsal" / "base_answers.jsonl"
BASE_ANSWERS_V2 = DATA / "rehearsal" / "base_answers_v2.jsonl"
REF_PROMPTS = DATA / "adapter_edit" / "ref_prompts.jsonl"
REHEARSE_V1 = DATA / "diag_opsd_rehearse.jsonl"
REAL_DATA = DIAG.is_file() and SQALE.is_file() and EVAL.is_file()
REAL_V2_DATA = REAL_DATA and BASE_ANSWERS.is_file() and REF_PROMPTS.is_file() and REHEARSE_V1.is_file()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _answer(i: int, prompt: list[dict] | None = None, finish: str = "stop", text: str | None = None) -> dict:
    return {
        "id": f"sq{i}",
        "messages": prompt or [{"role": "system", "content": "sys"}, {"role": "user", "content": f"Task {i}"}],
        "answer_text": f"I join t.\n<final_sql>\nSELECT {i} AS base;\n</final_sql>" if text is None else text,
        "finish_reason": finish,
    }


class RehearsalRowsTest(unittest.TestCase):
    def test_drops_length_and_missing_block_and_keeps_order(self) -> None:
        answers = [
            _answer(0),
            _answer(1, finish="length"),
            _answer(2, text="SELECT 2;"),
            _answer(3, text="```sql\nSELECT 3;\n```"),
            _answer(4, text="<final_sql>  </final_sql>"),
            _answer(5),
            _answer(6),
        ]
        rows, counts = m.build_rehearsal_rows(answers, confidence=0.5, n=2)
        self.assertEqual([r["id"] for r in rows], ["sq0", "sq5"])
        self.assertEqual(counts, {"input": 7, "not_stop": 1, "no_final_sql": 3, "too_long": 0, "kept": 3})

    def test_row_fields_and_target_is_base_answer(self) -> None:
        a = _answer(7)
        (row,), _ = m.build_rehearsal_rows([a], confidence=0.6849, n=1)
        self.assertEqual(row["messages"][:2], a["messages"])
        self.assertEqual(row["messages"][2], {"role": "assistant", "content": a["answer_text"]})
        self.assertEqual(row["answer"], "SELECT 7 AS base;")
        self.assertEqual(row["privileged_solution"], "")
        self.assertEqual(row["confidence"], 0.6849)
        self.assertEqual(row["domain"], "rehearsal_sql")

    def test_over_budget_dropped_and_shortage_raises(self) -> None:
        long_prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": "x" * 9000}]
        with self.assertRaises(ValueError):
            m.build_rehearsal_rows([_answer(0, prompt=long_prompt)], confidence=1.0, n=1)

    def test_blank_solution_gives_no_hint(self) -> None:
        # The collator module needs torch, absent on CPU hosts, so its source and the config are read as text.
        config = (REPO_ROOT / "competition_ft" / "configs" / "diag-opsd-ministral3-8b-lora.yaml").read_text()
        self.assertIn("privileged_solution_field: privileged_solution\n", config)
        self.assertIn('sdpg_hint_template: "\\n[Diagnostic Reference]\\n{solution}\\nDo not mention this hint.\\n"', config)
        self.assertIn("confidence_power: 1.0\n", config)
        (row,), _ = m.build_rehearsal_rows([_answer(1)], confidence=1.0, n=1)
        self.assertFalse(str(row["privileged_solution"]).strip())
        src = (REPO_ROOT / "halo" / "data" / "collators" / "self_distill.py").read_text(encoding="utf-8")
        self.assertIn("if any(value is None or not str(value).strip() for value in named.values()):\n        return None", src)


def _v2_answer(i: int, kind: str = "chat", finish: str = "stop", text: str = "Paris.", calls=None) -> dict:
    rec = {
        "id": f"ref{i}",
        "kind": kind,
        "messages": [{"role": "user", "content": f"Question {i}"}],
        "answer_text": text,
        "tool_calls": calls or [],
        "finish_reason": finish,
    }
    if kind == "tools":
        rec["tools"] = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    return rec


_CALL = {"id": "abc123XYZ", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}}


class RehearsalV2RowsTest(unittest.TestCase):
    def test_filters_groups_and_counts(self) -> None:
        answers = [
            _v2_answer(0, "tools", finish="tool_calls", text="", calls=[_CALL]),
            _v2_answer(1, "tools", text="I cannot do that with these tools."),
            _v2_answer(2, "tools", finish="length", text="", calls=[_CALL]),
            _v2_answer(3, "tools", text="  "),
            _v2_answer(4, "chat"),
            _v2_answer(5, "code", text="Use SELECT name FROM users."),
            _v2_answer(6, "math", text="x" * 9000),
            _v2_answer(7, "sci"),
            _v2_answer(8, "if"),
        ]
        rows, counts = m.build_v2_rows(answers, confidence=0.5, n_per_group=2)
        self.assertEqual([r["id"] for r in rows], ["ref0", "ref1", "ref4", "ref7"])
        self.assertEqual(
            {k: counts[k] for k in ("input", "not_stop", "empty", "has_sql", "too_long")},
            {"input": 9, "not_stop": 1, "empty": 1, "has_sql": 1, "too_long": 1},
        )
        self.assertEqual(counts["tool_rows_with_tool_call"], 1)
        self.assertEqual(counts["kept_by_kind"]["chat"], {"kept": 1, "taken": 1})
        self.assertEqual(counts["kept_by_kind"]["if"], {"kept": 1, "taken": 0})

    def test_tool_row_carries_tools_and_base_call(self) -> None:
        a = _v2_answer(0, "tools", finish="tool_calls", text="", calls=[_CALL | {"index": 0}])
        b = _v2_answer(1, "chat")
        rows, _ = m.build_v2_rows([a, b], confidence=0.6849, n_per_group=1)
        tool_row, chat_row = rows
        self.assertEqual(tool_row["tools"], a["tools"])
        self.assertEqual(tool_row["messages"][:-1], a["messages"])
        self.assertEqual(tool_row["messages"][-1], {"role": "assistant", "content": "", "tool_calls": [_CALL]})
        self.assertEqual(tool_row["privileged_solution"], "")
        self.assertEqual(tool_row["confidence"], 0.6849)
        self.assertEqual(tool_row["domain"], "rehearsal_tools")
        self.assertNotIn("tools", chat_row)
        self.assertEqual(chat_row["messages"][-1], {"role": "assistant", "content": "Paris."})
        self.assertEqual(chat_row["domain"], "rehearsal_chat")

    def test_mapping_arguments_become_json_text(self) -> None:
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}
        rows, _ = m.build_v2_rows(
            [_v2_answer(0, "tools", finish="tool_calls", text="", calls=[call]), _v2_answer(1)],
            confidence=1.0,
            n_per_group=1,
        )
        self.assertEqual(rows[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"], '{"x": 1}')

    def test_shortage_raises(self) -> None:
        with self.assertRaises(ValueError):
            m.build_v2_rows([_v2_answer(0, "tools", text="ok")], confidence=1.0, n_per_group=1)

    def test_sql_pattern_matches_reference_prompt_filter(self) -> None:
        src = (REPO_ROOT / "competition_ft" / "adapter_edit.py").read_text(encoding="utf-8")
        self.assertIn(f"SQL_PATTERN = re.compile(r\"{m.SQL_PATTERN.pattern}\", re.IGNORECASE)", src)
        self.assertEqual(m.SQL_PATTERN.flags & 2, 2)


@unittest.skipUnless(REAL_DATA, "data_v1 files not present")
class RealDataMixTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sqale = _read(SQALE)
        self.prompts = m.select_rehearsal_prompts(self.sqale)
        self.gold = {r["id"]: extract_gold_sql(r) for r in self.sqale}
        self.tmp = Path(tempfile.mkdtemp())
        answers = [_answer(i, prompt=p["messages"]) | {"id": p["id"]} for i, p in enumerate(self.prompts)]
        answers[3]["finish_reason"] = "length"
        answers[5]["answer_text"] = "no block here"
        self.answers_path = self.tmp / "base_answers.jsonl"
        self.answers_path.write_text("".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8")

    def _build(self, name: str) -> tuple[Path, dict]:
        out = self.tmp / name
        return out, m.build_mix(DIAG, self.answers_path, out)

    def test_selection_is_deterministic_and_filtered(self) -> None:
        self.assertEqual(len(self.prompts), m.SELECT_N)
        self.assertEqual(self.prompts, m.select_rehearsal_prompts(self.sqale))
        self.assertEqual(len({p["id"] for p in self.prompts}), m.SELECT_N)
        for p in self.prompts:
            self.assertEqual(p["messages"][0]["content"], SYSTEM_PROMPT_SINGLE)
            self.assertLessEqual(len(p["messages"][1]["content"]) + 2 * len(self.gold[p["id"]]), 9000)

    def test_mix(self) -> None:
        out, summary = self._build("mix.jsonl")
        diag_lines = DIAG.read_bytes().splitlines(keepends=True)
        out_lines = out.read_bytes().splitlines(keepends=True)
        self.assertEqual(out_lines[: len(diag_lines)], diag_lines)
        self.assertEqual(len(diag_lines), 586)
        self.assertEqual(len(out_lines), 786)
        self.assertEqual(summary["base_answer_counts"]["not_stop"], 1)
        self.assertEqual(summary["base_answer_counts"]["no_final_sql"], 1)

        rehearsal = [json.loads(line) for line in out_lines[586:]]
        eval_ids = {r["id"] for r in _read(EVAL)}
        answers = {a["id"]: a for a in _read(self.answers_path)}
        dualdb_conf = [json.loads(line)["confidence"] for line in diag_lines]
        self.assertEqual(set(rehearsal[0]), set(json.loads(diag_lines[0])))
        for r in rehearsal:
            self.assertNotIn(r["id"], eval_ids)
            self.assertIn(r["id"], answers)
            self.assertEqual(answers[r["id"]]["finish_reason"], "stop")
            self.assertEqual(r["messages"][2]["content"], answers[r["id"]]["answer_text"])
            self.assertNotIn(self.gold[r["id"]], r["messages"][2]["content"])
            self.assertEqual(r["privileged_solution"], "")
            self.assertEqual(r["confidence"], round(sum(dualdb_conf) / len(dualdb_conf), 4))

    def test_output_is_deterministic(self) -> None:
        a, _ = self._build("a.jsonl")
        b, _ = self._build("b.jsonl")
        self.assertEqual(a.read_bytes(), b.read_bytes())


@unittest.skipUnless(REAL_DATA and BASE_ANSWERS.is_file(), "real base answers not generated yet")
class GeneratedAnswersTest(unittest.TestCase):
    def test_generated_answers_match_selection(self) -> None:
        prompts = m.select_rehearsal_prompts(_read(SQALE))
        answers = _read(BASE_ANSWERS)
        self.assertEqual([a["id"] for a in answers], [p["id"] for p in prompts])
        self.assertEqual([a["messages"] for a in answers], [p["messages"] for p in prompts])


@unittest.skipUnless(REAL_V2_DATA, "data_v1 files for rehearse-v2 not present")
class RealDataV2MixTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = _read(REF_PROMPTS)
        self.prompts = m.select_v2_prompts(self.ref)
        self.tmp = Path(tempfile.mkdtemp())
        answers = []
        for i, p in enumerate(self.prompts):
            if p["kind"] == "tools" and i % 3:
                name = p["tools"][0]["function"]["name"]
                call = {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}
                answers.append(p | {"answer_text": "", "tool_calls": [call], "finish_reason": "tool_calls"})
            else:
                answers.append(p | {"answer_text": f"Base answer {i}.", "tool_calls": [], "finish_reason": "stop"})
        answers[0]["finish_reason"] = "length"
        self.answers_path = self.tmp / "base_answers_v2.jsonl"
        self.answers_path.write_text("".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8")

    def _build(self, name: str) -> tuple[Path, dict]:
        out = self.tmp / name
        return out, m.build_mix(DIAG, BASE_ANSWERS, out, v2_answers=self.answers_path)

    def test_selection_is_deterministic_and_balanced(self) -> None:
        self.assertEqual(self.prompts, m.select_v2_prompts(self.ref))
        self.assertEqual(len({p["id"] for p in self.prompts}), 240)
        kinds = [p["kind"] for p in self.prompts]
        self.assertEqual(kinds[:120], ["tools"] * 120)
        self.assertEqual({k: kinds.count(k) for k in m.V2_GENERAL_KINDS}, dict.fromkeys(m.V2_GENERAL_KINDS, 24))
        self.assertEqual(set(kinds[120:220]), set(m.V2_GENERAL_KINDS))
        for p in self.prompts:
            self.assertEqual(bool(p.get("tools")), p["kind"] == "tools")

    def test_mix(self) -> None:
        out, summary = self._build("mix_v2.jsonl")
        v1_lines = REHEARSE_V1.read_bytes().splitlines(keepends=True)
        out_lines = out.read_bytes().splitlines(keepends=True)
        self.assertEqual(len(v1_lines), 786)
        self.assertEqual(out_lines[:786], v1_lines)
        self.assertEqual(len(out_lines), 786 + 2 * 70)
        self.assertEqual(summary["v2_answer_counts"]["not_stop"], 1)

        new = [json.loads(line) for line in out_lines[786:]]
        answers = {a["id"]: a for a in _read(self.answers_path)}
        ref_tools = {r["id"]: r["tools"] for r in self.ref if r.get("tools")}
        eval_ids = {r["id"] for r in _read(EVAL)}
        self.assertEqual([r["domain"] == "rehearsal_tools" for r in new], [True] * 70 + [False] * 70)
        for r in new:
            self.assertNotIn(r["id"], eval_ids)
            self.assertIsNone(m.SQL_PATTERN.search(json.dumps(r["messages"]) + json.dumps(r.get("tools") or [])))
            self.assertEqual(r["privileged_solution"], "")
            self.assertEqual(r["confidence"], summary["rehearsal_confidence"])
            assistant = r["messages"][-1]
            self.assertEqual(assistant["content"], answers[r["id"]]["answer_text"])
            self.assertEqual(assistant.get("tool_calls", []), answers[r["id"]]["tool_calls"])
            if r["domain"] == "rehearsal_tools":
                self.assertEqual(r["tools"], ref_tools[r["id"]])
            else:
                self.assertNotIn("tools", r)
        with_call = sum("tool_calls" in r["messages"][-1] for r in new)
        self.assertEqual(summary["v2_answer_counts"]["tool_rows_with_tool_call"], with_call)

    def test_output_is_deterministic(self) -> None:
        a, _ = self._build("a.jsonl")
        b, _ = self._build("b.jsonl")
        self.assertEqual(a.read_bytes(), b.read_bytes())


@unittest.skipUnless(REAL_V2_DATA and BASE_ANSWERS_V2.is_file(), "real rehearse-v2 base answers not generated yet")
class GeneratedV2AnswersTest(unittest.TestCase):
    def test_generated_answers_match_selection(self) -> None:
        prompts = m.select_v2_prompts(_read(REF_PROMPTS))
        answers = _read(BASE_ANSWERS_V2)
        self.assertEqual([{k: a[k] for k in p} for a, p in zip(answers, prompts)], prompts)
        self.assertEqual(len(answers), len(prompts))


if __name__ == "__main__":
    unittest.main()


BASE_ANSWERS_B2 = DATA / "rehearsal" / "base_answers_b2.jsonl"
DIAG_12DOM = DATA / "diag_opsd_12dom.jsonl"
REHEARSE_12DOM = DATA / "diag_opsd_12dom_rehearse.jsonl"


@unittest.skipUnless(REAL_DATA and BASE_ANSWERS_B2.is_file(), "needs data_v1/ with the batch-2 base answers")
class TwelveDomainMixTest(unittest.TestCase):
    def test_batch_two_is_disjoint_and_matches_its_answers(self) -> None:
        sqale = _read(SQALE)
        b1 = {p["id"] for p in m.select_rehearsal_prompts(sqale)}
        b2 = m.select_rehearsal_prompts_b2(sqale)
        self.assertEqual(len(b2), m.SELECT_N)
        self.assertFalse(b1 & {p["id"] for p in b2})
        self.assertEqual([p["messages"] for p in b2], [a["messages"] for a in _read(BASE_ANSWERS_B2)])

    @unittest.skipUnless(DIAG_12DOM.is_file() and REHEARSE_12DOM.is_file(), "needs the 12-domain files")
    def test_two_answer_files_rebuild_the_trained_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mix.jsonl"
            summary = m.build_mix(DIAG_12DOM, [BASE_ANSWERS, BASE_ANSWERS_B2], out, n=399)
            self.assertEqual(out.read_bytes(), REHEARSE_12DOM.read_bytes())
        self.assertEqual((summary["dualdb_rows"], summary["rehearsal_rows"]), (1168, 399))
