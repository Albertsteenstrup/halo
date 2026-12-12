"""The rows of a finance stage: a target is a right teacher reply that does not name the hint, the teacher prompt holds
the hint as Halo injects it, and the SQL rehearsal keeps 036's filter and share with one set of fields."""

import unittest

from competition_ft.data_gen import stage_rows


def finance_row(number: int, confidence: float) -> dict:
    return {
        "id": f"tatqa_{number}",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
        "answer": "1",
        "privileged_solution": "hint",
        "confidence": confidence,
        "ue": 3.0,
        "domain": "tatqa",
        "category": "span",
    }


def sql_answer(number: int, text: str, finish: str = "stop") -> dict:
    messages = [{"role": "system", "content": "sql"}, {"role": "user", "content": "task"}]
    return {"id": f"sqale_{number}", "messages": messages, "answer_text": text, "finish_reason": finish}


class TargetsTest(unittest.TestCase):
    item = {"id": "tatqa_0", "kind": "number", "answer_values": [-172.0], "scale": "thousand", "percent_forms": []}

    def reply(self, text: str, finish: str = "stop") -> dict:
        return {"id": "tatqa_0", "messages": [], "answer_text": text, "finish_reason": finish}

    def test_a_right_reply_is_the_target_and_the_student_prompt_holds_no_hint(self):
        row = finance_row(0, 1.0)
        row["messages"].append({"role": "assistant", "content": "<answer>-172</answer>"})
        reply = self.reply("1. 1,752 - 1,924 = -172\n<answer>-172</answer>")
        kept, summary = stage_rows.targets([row], {"tatqa_0": self.item}, [reply])
        self.assertEqual(
            kept[0]["messages"], [*row["messages"][:2], {"role": "assistant", "content": reply["answer_text"]}]
        )
        self.assertEqual(summary["kept"], 1)

    def test_wrong_cut_and_hint_naming_replies_are_dropped(self):
        verdicts = [
            stage_rows.target_verdict(self.item, self.reply(text, finish))
            for text, finish in (
                ("<answer>-150</answer>", "stop"),
                ("<answer>-172</answer>", "length"),
                ("The hint says -172.\n<answer>-172</answer>", "stop"),
            )
        ]
        self.assertEqual(verdicts, ["wrong", "not_stop", "names_hint"])

    def test_the_teacher_prompt_appends_the_hint_to_the_user_message(self):
        row = finance_row(0, 1.0)
        prompt = stage_rows.teacher_prompt(row, "\n[Diagnostic Reference]\n{solution}\nDo not mention this hint.\n")
        self.assertEqual(prompt["messages"][0], row["messages"][0])
        self.assertEqual(
            prompt["messages"][1]["content"], "q\n[Diagnostic Reference]\nhint\nDo not mention this hint.\n"
        )
        self.assertEqual(row["messages"][1]["content"], "q")


class MixTest(unittest.TestCase):
    def test_rows_hold_one_field_set_and_036s_filter_and_confidence(self):
        rows = [finance_row(i, c) for i, c in enumerate((0.25, 0.5, 0.75, 1.0))]
        answers = [sql_answer(i, f"plan\n<final_sql>SELECT {i}</final_sql>") for i in range(19)]
        answers.append(sql_answer(19, "no tag"))
        stage, summary = stage_rows.mix(rows, answers)
        self.assertEqual(len(stage), 4 + 19)
        self.assertTrue(all(set(row) == set(stage_rows.KEYS) for row in stage))
        rehearsal = stage[4:]
        self.assertEqual({row["privileged_solution"] for row in rehearsal}, {""})
        self.assertEqual({row["confidence"] for row in rehearsal}, {0.625})
        self.assertEqual(rehearsal[0]["answer"], "SELECT 0")
        self.assertEqual(rehearsal[0]["messages"][-1], {"role": "assistant", "content": answers[0]["answer_text"]})
        self.assertEqual(summary["no_final_sql"], 1)
        self.assertEqual(summary["rehearsal_share"], round(19 / 23, 4))

    def test_a_filter_that_keeps_too_few_answers_is_refused(self):
        answers = [sql_answer(i, "<final_sql>SELECT 1</final_sql>", "length" if i < 3 else "stop") for i in range(10)]
        with self.assertRaises(ValueError):
            stage_rows.mix([finance_row(0, 1.0)], answers)


if __name__ == "__main__":
    unittest.main()
