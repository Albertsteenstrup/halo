"""Experiment 060: options spliced into the model's own failed answers, without a gold answer."""

import dataclasses
import json
import types
import unittest

import torch

from competition_ft.uncloc import routed, splice

DDL = """CREATE TABLE species (species_id INTEGER PRIMARY KEY, taxon_group TEXT NOT NULL);
CREATE TABLE sightings (
    sighting_id INTEGER PRIMARY KEY,
    species_id INTEGER NOT NULL REFERENCES species(species_id),
    walk_id INTEGER NOT NULL
);
CREATE TABLE observing_nights (night_id INTEGER PRIMARY KEY, site TEXT NOT NULL);
CREATE TABLE "Order Lines" (ID TEXT, "Unit Price" REAL);"""
WRONG_ALIAS = (
    "SELECT s.taxon_group, COUNT(s.sighting_id) FROM species s "
    "JOIN sightings si ON si.species_id = s.species_id GROUP BY s.taxon_group"
)
RIGHT_ALIAS = WRONG_ALIAS.replace("COUNT(s.sighting_id)", "COUNT(si.sighting_id)")
KEYWORD_ALIAS = "SELECT on.site FROM observing_nights on WHERE on.night_id > 1"
NESTED = "SELECT taxon_group, AVG(MAX(species_id)) FROM species GROUP BY taxon_group"


class CompileTest(unittest.TestCase):
    def test_a_query_passes_on_an_empty_database_when_sqlite_compiles_it(self):
        self.assertIsNone(splice.compile_verdict(DDL, RIGHT_ALIAS))
        self.assertEqual(splice.compile_verdict(DDL, WRONG_ALIAS), ("schema_error", "no such column: s.sighting_id"))
        self.assertEqual(splice.compile_verdict(DDL, KEYWORD_ALIAS), ("syntax_error", 'near "on": syntax error'))
        self.assertEqual(splice.compile_verdict(DDL, NESTED), ("runtime_error", "misuse of aggregate function MAX()"))
        self.assertEqual(splice.compile_verdict(DDL, "DELETE FROM species")[0], "non_readonly")

    def test_the_sql_is_the_one_the_eval_reads_with_its_place_in_the_answer(self):
        text = f"<final_sql>\n{WRONG_ALIAS}\n</final_sql>"
        sql, start = splice.final_sql(text)
        self.assertEqual((sql, text[start : start + len(sql)]), (WRONG_ALIAS, WRONG_ALIAS))
        self.assertIsNone(splice.final_sql("<final_sql>\nSELECT s.taxon_group, COUNT("))


class ResumePointTest(unittest.TestCase):
    def resume(self, sql):
        return sql[splice.resume_point(DDL, sql, splice.compile_verdict(DDL, sql)[1]) :]

    def test_the_answer_is_cut_before_the_first_identifier_sqlite_rejects(self):
        self.assertTrue(self.resume(WRONG_ALIAS).startswith("s.sighting_id) FROM species s"))
        self.assertTrue(self.resume("SELECT taxon_group FROM species WHERE walk_count > 2").startswith("walk_count"))
        self.assertTrue(self.resume("SELECT * FROM sighting").startswith("sighting"))
        self.assertTrue(self.resume('SELECT ol."Unit Cost" FROM "Order Lines" ol').startswith('ol."Unit Cost"'))

    def test_an_ambiguous_column_is_cut_where_it_stands_without_an_alias(self):
        sql = "SELECT si.species_id, species_id FROM species s JOIN sightings si ON si.species_id = s.species_id"
        self.assertTrue(self.resume(sql).startswith("species_id FROM species s"))

    def test_a_keyword_used_as_an_alias_is_cut_at_its_first_use(self):
        self.assertTrue(self.resume(KEYWORD_ALIAS).startswith("on.site FROM"))
        self.assertEqual(splice.keyword_alias(KEYWORD_ALIAS), "on")
        self.assertIsNone(splice.keyword_alias(RIGHT_ALIAS))

    def test_an_aggregate_inside_an_aggregate_is_cut_at_the_inner_one(self):
        self.assertTrue(self.resume(NESTED).startswith("MAX(species_id))"))
        outer_first = "SELECT MAX(species_id), AVG(MAX(species_id)) FROM species"
        self.assertTrue(self.resume(outer_first).startswith("MAX(species_id)) FROM"))
        self.assertTrue(self.resume("SELECT GREATEST(1, 2)").startswith("GREATEST(1"))

    def test_a_message_that_names_nothing_in_the_text_gives_no_point(self):
        self.assertIsNone(splice.resume_point(DDL, WRONG_ALIAS, "no such column: x.y"))
        self.assertIsNone(splice.resume_point(DDL, WRONG_ALIAS, "incomplete input"))


class DiagnosisTest(unittest.TestCase):
    def test_it_names_the_table_of_the_alias_and_the_table_that_holds_the_column(self):
        told = " ".join(splice.diagnosis(DDL, WRONG_ALIAS, "no such column: s.sighting_id"))
        self.assertIn("Alias s is table species. Table species has no column sighting_id.", told)
        self.assertIn("Column sighting_id is in table sightings, which has the alias si here.", told)

    def test_a_column_of_no_table_lists_the_columns_of_the_aliased_table(self):
        sql = "SELECT s.common_name FROM species s"
        told = " ".join(splice.diagnosis(DDL, sql, "no such column: s.common_name"))
        self.assertIn("No table has a column named common_name.", told)
        self.assertIn("Columns of species: species_id, taxon_group.", told)

    def test_an_alias_of_a_subquery_is_named_as_one(self):
        sql = "WITH ranked AS (SELECT species_id FROM species) SELECT r.taxon_group FROM ranked r"
        told = " ".join(splice.diagnosis(DDL, sql, "no such column: r.taxon_group"))
        self.assertIn("r is ranked, a subquery of this query", told)

    def test_a_keyword_alias_and_a_nested_aggregate_get_their_rule(self):
        self.assertIn(
            "on is an SQL keyword", " ".join(splice.diagnosis(DDL, KEYWORD_ALIAS, 'near "on": syntax error'))
        )
        self.assertIn("MAX(a, b)", " ".join(splice.diagnosis(DDL, NESTED, "misuse of aggregate function MAX()")))

    def test_the_hint_holds_the_message_the_failed_sql_and_the_diagnosis_and_no_gold_answer(self):
        hint = splice.hint_of(DDL, WRONG_ALIAS, "schema_error", "no such column: s.sighting_id")
        self.assertEqual(hint.splitlines()[0], "Model failure mode: schema_error.")
        self.assertIn(f"Failed SQL: {WRONG_ALIAS}", hint)
        self.assertIn("What the schema says: Alias s is table species.", hint)
        self.assertNotIn("si.sighting_id)", hint)


class OptionWeightsTest(unittest.TestCase):
    def test_an_option_no_finish_of_which_compiles_gets_no_weight(self):
        self.assertEqual(splice.option_weights([0.0, 0.0]), [0.0, 0.0])
        self.assertEqual(splice.option_weights([0.0, 2 / 3, 0.0]), [0.0, 1.0, 0.0])

    def test_kept_options_are_standardized_and_passed_through_a_softmax(self):
        weights = splice.option_weights([1.0, 0.0, 1 / 3])
        self.assertAlmostEqual(weights[0], torch.tensor([1.0, -1.0]).softmax(0)[0].item(), places=4)
        self.assertEqual(weights[1], 0.0)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertEqual(splice.option_weights([1.0, 1.0]), [0.5, 0.5])


class FakeServer:
    """Answers by the shape of the request: 8 answers, then 3 options after a hint, then 3 finishes."""

    OPTIONS = (" si.sighting_id) FROM", " si.sighting_id) FROM  ", " s.walk_id) FROM")
    REST = " species s JOIN sightings si ON si.species_id = s.species_id GROUP BY s.taxon_group\n</final_sql>"

    def __init__(self, options=OPTIONS, rest=REST):
        self.requests, self.options, self.rest = [], list(options), rest

    def sample(self, requests):
        self.requests.append(requests)
        replies = []
        for request in requests:
            last = request["messages"][-1]
            if last["role"] != "assistant":
                wrong, right = f"<final_sql>\n{WRONG_ALIAS}\n</final_sql>", f"<final_sql>\n{RIGHT_ALIAS}\n</final_sql>"
                replies.append([wrong] * 5 + [right] * 3 if "taxon" in last["content"] else [right] * 8)
            elif "[Diagnostic Reference]" in request["messages"][-2]["content"]:
                replies.append(self.options)
            else:
                replies.append([self.rest, self.rest, "species s"])
        return replies


class BuildRowsTest(unittest.TestCase):
    TEMPLATE = "\n[Diagnostic Reference]\n{solution}\n"

    def items(self):
        system = {"role": "system", "content": "Write SQLite."}
        return [
            {"id": "q1", "ddl": DDL, "prompt": [system, {"role": "user", "content": "Sightings per taxon group."}]},
            {"id": "q2", "ddl": DDL, "prompt": [system, {"role": "user", "content": "Count the species."}]},
        ]

    def test_one_failed_answer_per_question_is_cut_spliced_and_valued(self):
        server = FakeServer()
        rows, counts = splice.build_rows(self.items(), server, self.TEMPLATE, seed=7)
        answers, options, finishes = server.requests
        self.assertEqual((len(answers), len(options), len(finishes)), (2, 1, 2))
        self.assertEqual(answers[0]["messages"], self.items()[0]["prompt"])
        hinted, prefix = options[0]["messages"][-2:]
        self.assertTrue(
            hinted["content"].startswith("Sightings per taxon group.\n[Diagnostic Reference]\nModel failure")
        )
        self.assertEqual(prefix, {"role": "assistant", "content": "<final_sql>\nSELECT s.taxon_group, COUNT("})
        self.assertEqual(finishes[0]["messages"][-2]["content"], "Sightings per taxon group.")
        self.assertEqual(finishes[0]["messages"][-1]["content"], prefix["content"] + " si.sighting_id) FROM")
        self.assertEqual(
            {key: counts[key] for key in ("answers_failed", "groups_with_a_failure", "options", "rows")},
            {"answers_failed": 5, "groups_with_a_failure": 1, "options": 2, "rows": 1},
        )
        self.assertEqual(counts["groups_with_a_kept_option"], 1)
        self.assertEqual(counts["rows_that_leave_the_failed_path"], 1)
        (row,) = rows
        self.assertEqual(row["id"], "q1#option0")
        self.assertEqual(row["answer"], " si.sighting_id) FROM")
        self.assertEqual(
            row["messages"][-1]["content"],
            "<final_sql>\nSELECT s.taxon_group, COUNT( si.sighting_id) FROM" + routed.option_mark(20, 1.0),
        )
        self.assertNotIn("Diagnostic Reference", json.dumps(row["messages"]))
        self.assertIn("alias si here", row["privileged_solution"])

    def test_an_option_with_a_comment_about_the_diagnosis_is_dropped(self):
        leak = " si.sighting_id) -- sighting_id does not exist in species\nFROM"
        rows, counts = splice.build_rows(self.items(), FakeServer(options=[leak] * 3), self.TEMPLATE, seed=7)
        self.assertEqual((rows, counts["options_that_name_the_hint"]), ([], 1))
        self.assertTrue(splice.names_the_hint("x /* assuming the alias is si */"))
        self.assertFalse(splice.names_the_hint("si.sighting_id) -- sightings per taxon group\nFROM"))
        self.assertFalse(splice.names_the_hint("WHERE note = 'does not exist'"))

    def test_a_finish_that_opens_a_second_block_gives_the_option_no_value(self):
        rewrite = f" x\n</final_sql>\n<final_sql>\n{RIGHT_ALIAS}\n</final_sql>"
        rows, counts = splice.build_rows(self.items(), FakeServer(rest=rewrite), self.TEMPLATE, seed=7)
        self.assertEqual((rows, counts["value:0.00"], counts["groups_with_a_kept_option"]), ([], 2, 0))


@dataclasses.dataclass
class Target:
    rows: list


class Pieces:
    """A tokenizer of nine tokens: three answer tokens, the five pieces of a mark, and the end token."""

    PIECES = ("SELECT", " COUNT(", " si.id)", "⟦op", "tion ", "6 ", "0.5", "000⟧", "")

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.PIECES[token] for token in ids)


class OptionRowsTest(unittest.TestCase):
    """A row that ends in a spliced option: history, option, mark, end token."""

    MARKED = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8])

    @staticmethod
    def trainer(beta: float = 1.0, batch: int = 1, chunked: bool = True):
        return types.SimpleNamespace(
            use_chunked_distillation_loss=chunked,
            sdpg=types.SimpleNamespace(sdpg_beta_base=beta),
            args=types.SimpleNamespace(per_device_train_batch_size=batch),
        )

    def install(self, beta: float = 1.0):
        self.seen = []

        def plain_terms(student_logits, student_rows, targets, hard_labels, *args, **kwargs):
            self.seen.append((len(hard_labels), [len(rows) for target in targets for rows in target.rows]))
            return torch.arange(1.0, len(hard_labels) + 1)[:, None] * torch.tensor([1.0, 10.0, 100.0])

        module = types.SimpleNamespace(projected_distillation_terms=plain_terms)
        return module, routed.install_option_rows(module, self.trainer(beta), Pieces())

    def targets(self, rows: int):
        return [Target([torch.zeros(rows, 2)]) for _ in range(2)]

    def test_the_mark_gives_its_length_the_option_tokens_and_the_weight(self):
        options = routed.OptionRows(Pieces())
        self.assertEqual(options.find(self.MARKED), (6, 1, 0.5))
        self.assertIsNone(options.find(torch.tensor([0, 1, 2, 8])))
        self.assertEqual(routed.option_mark(6, 0.5), "".join(Pieces.PIECES[3:8]))
        two_tokens = type("Longer", (Pieces,), {"PIECES": (*Pieces.PIECES[:5], "13 ", *Pieces.PIECES[6:])})()
        self.assertEqual(routed.OptionRows(two_tokens).find(self.MARKED), (6, 2, 0.5))

    def test_only_the_option_counts_and_the_trained_terms_take_its_weight(self):
        module, options = self.install()
        terms = module.projected_distillation_terms(None, [torch.zeros(9, 2)], self.targets(9), self.MARKED, 1.0)
        self.assertEqual(self.seen, [(3, [3, 3])])
        expected = torch.zeros(9, 3)
        expected[2] = torch.tensor([3.0 * 0.5, 30.0 * 0.5, 300.0]) * 9
        torch.testing.assert_close(terms, expected)
        self.assertEqual((options.rows, options.option_tokens, options.history_tokens), (1, 1, 2))

    def test_without_the_hint_term_the_second_column_is_left_as_the_anchor(self):
        module, _ = self.install(beta=0.0)
        terms = module.projected_distillation_terms(None, [torch.zeros(9, 2)], self.targets(9), self.MARKED, 1.0)
        torch.testing.assert_close(terms[:3, 1], torch.tensor([0.0, 0.0, 30.0 * 9]))
        torch.testing.assert_close(terms[:, 0], torch.tensor([0, 0, 3.0 * 0.5 * 9, 0, 0, 0, 0, 0, 0]))

    def test_a_row_without_a_mark_keeps_its_terms(self):
        module, options = self.install()
        labels = torch.tensor([0, 1, 2, 8])
        terms = module.projected_distillation_terms(None, [torch.zeros(4, 2)], self.targets(4), labels, 1.0)
        torch.testing.assert_close(terms[:, 0], torch.arange(1.0, 5.0))
        self.assertEqual((options.rows, options.unmarked), (0, 1))

    def test_the_full_logits_loss_or_a_larger_batch_is_refused(self):
        module = types.SimpleNamespace(projected_distillation_terms=None)
        with self.assertRaisesRegex(ValueError, "chunked"):
            routed.install_option_rows(module, self.trainer(chunked=False), Pieces())
        with self.assertRaisesRegex(ValueError, "one response per batch"):
            routed.install_option_rows(module, self.trainer(batch=2), Pieces())

    def test_the_parts_argument_names_the_option_rows(self):
        self.assertEqual(routed.loss_parts("drop:0.1,splice"), {"drop": 0.1, "splice": 1.0})


if __name__ == "__main__":
    unittest.main()
