"""Build the finance-skill rows of experiment 061 from TAT-QA train and the measured uncertainty of each question.

    python competition_ft/generality/finance/rows.py pool --tatqa tatqa_dataset_train.json \
        --tests tatqa_test.jsonl finqa_test.jsonl --size 6000 --seed 61 --out pool.jsonl
    python competition_ft/generality/finance/rows.py rows --tatqa tatqa_dataset_train.json --uncertainty ue.jsonl \
        --tests tatqa_test.jsonl finqa_test.jsonl --count 1200 --out rows.jsonl
`pool` writes a seeded sample of the train questions as eval items, from documents that share no table or paragraph
with a test document; the base model answers them and answer_uncertainty.py measures each answer. `rows` keeps the
`count` measured
questions with the highest U_E (competition_ft/uncloc/answer_uncertainty.py), and writes one row per question in
the format of recipe 036: the question's two messages and a target written from the gold answer and derivation; the
hint (answer, scale, derivation, where each fact sits) as `privileged_solution`; its U_E rank in (0, 1] as
`confidence`. Prints the counts. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.generality.finance import check, items  # noqa: E402

# A train table overlaps a test table when this share of its numeric cells (at least MIN_CELLS of them) is in it.
OVERLAP_SHARE = 0.5
MIN_CELLS = 6


def number_text(value: float) -> str:
    """17.7, -0.2, 1234567.5 or 3, never an exponent."""
    return f"{value:.4f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))


def span_text(answer: str) -> str:
    """A span answer as the prompt asks for it: a span that is one number loses its currency and percent signs."""
    return " ".join(answer.replace("$", "").replace("%", "").split()) if check.one_number(answer) else answer


def target(question: Mapping[str, Any]) -> str:
    """The answer a row trains: the derivation and its value for an arithmetic question, then the answer tag."""
    kind = question["answer_type"] if items.is_number_answer(question) else "span"
    if kind == "arithmetic":
        value = number_text(float(question["answer"]))
        derivation = " ".join(str(question.get("derivation", "")).split())
        return f"{derivation} = {value}\n<answer>{value}</answer>" if derivation else f"<answer>{value}</answer>"
    if kind == "count":
        return f"<answer>{number_text(float(question['answer']))}</answer>"
    return "<answer>" + " | ".join(span_text(a) for a in items.answer_strings(question["answer"])) + "</answer>"


def _cell_number(text: str) -> float | None:
    """The value of a table cell that is one number (signs, brackets, `$`, `%` and commas aside)."""
    cleaned = re.sub(r"[\s$%,()\u2212-]", "", str(text))
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def _header_rows(table: Sequence[Sequence[str]]) -> int:
    """How many leading rows are headers: rows with no number past the first cell, a year aside; at least one."""

    def is_header(line: Sequence[str]) -> bool:
        values = [_cell_number(cell) for cell in line[1:]]
        return all(v is None or (v == int(v) and 1900 <= v <= 2100) for v in values)

    count = 0
    while count < len(table) and is_header(table[count]):
        count += 1
    return max(count, 1)


def _cell_place(table: Sequence[Sequence[str]], header: int, row: int, column: int) -> str:
    value = str(table[row][column]).strip()
    if row < header:
        return f"'{value}' in the table's header"
    if column == 0:
        return f"'{value}' in the table, a row label"
    row_label = str(table[row][0]).strip()
    column_label = " ".join(
        cell for line in table[:header] if column < len(line) and (cell := str(line[column]).strip())
    )
    return f"{value} in the table, row '{row_label}', column '{column_label}'"


def _paragraph_order(document: Mapping[str, Any], question: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(number, text) of every paragraph, the question's relevant paragraphs first."""
    paragraphs = {str(p["order"]): p["text"] for p in document["paragraphs"]}
    relevant = [str(n) for n in question.get("rel_paragraphs") or [] if str(n) in paragraphs]
    return [(n, paragraphs[n]) for n in relevant] + [(n, t) for n, t in paragraphs.items() if n not in relevant]


def _derivation_numbers(derivation: str) -> list[str]:
    """The numbers a derivation reads, as written, without small constants (an integer below 10, or 100)."""
    found = []
    for text in re.findall(r"\d[\d,]*(?:\.\d+)?", derivation):
        value = float(text.replace(",", ""))
        if (value == int(value) and value < 10) or value == 100 or text in found:
            continue
        found.append(text)
    return found


def fact_places(document: Mapping[str, Any], question: Mapping[str, Any]) -> list[str]:
    """Where the facts of a question sit, found by matching: each number of the gold derivation against the table's
    cells (then the text), and each answer span or counted item against the cells (then the text, the question's
    relevant paragraphs first). TAT-QA's release holds no cell annotations."""
    table = document["table"]["table"]
    header = _header_rows(table)
    cells = [(r, c) for r in range(header, len(table)) for c in range(1, len(table[r]))]
    every_cell = [(r, c) for r in range(len(table)) for c in range(len(table[r]))]
    paragraphs = _paragraph_order(document, question)
    places: list[str] = []
    derivation = str(question.get("derivation") or "")
    if items.is_number_answer(question) and question["answer_type"] == "arithmetic":
        for text in _derivation_numbers(derivation):
            value = float(text.replace(",", ""))
            cell = next(
                ((r, c) for r, c in cells if (v := _cell_number(table[r][c])) is not None and v == value), None
            )
            if cell:
                places.append(_cell_place(table, header, *cell))
                continue
            number = next((n for n, t in paragraphs if text in t), None)
            if number:
                places.append(f"{text} in paragraph {number} of the text")
    else:
        spans = (
            derivation.split("##") if question["answer_type"] == "count" else items.answer_strings(question["answer"])
        )
        for span in (s.strip() for s in spans if s.strip()):
            key = check.normalize_text(span)
            cell = next(((r, c) for r, c in every_cell if key and check.normalize_text(table[r][c]) == key), None)
            if cell:
                places.append(_cell_place(table, header, *cell))
                continue
            number = next((n for n, t in paragraphs if span.lower() in t.lower()), None)
            if number:
                places.append(f"'{span}' in paragraph {number} of the text")
    return list(dict.fromkeys(places))


def hint(document: Mapping[str, Any], question: Mapping[str, Any]) -> str:
    """The privileged context of the teacher term: the reference answer, its scale, the derivation and the facts."""
    answer = question["answer"]
    shown = (
        number_text(float(answer))
        if items.is_number_answer(question)
        else " | ".join(span_text(a) for a in items.answer_strings(answer))
    )
    lines = [f"Reference answer: {shown}" + (f" (scale: {question['scale']})" if question.get("scale") else "")]
    if question.get("derivation"):
        lines.append(f"Derivation: {' '.join(str(question['derivation']).split())}")
    places = fact_places(document, question)
    if places:
        lines.append("Facts: " + "; ".join(places))
    return "\n".join(lines)


def _numeric_cells(cells: Iterable[str]) -> set[str]:
    """The figures of a table: one number per cell, at least 10, not 100 and not a year."""
    found = set()
    for cell in cells:
        numbers = check.read_numbers(str(cell))
        if len(numbers) != 1:
            continue
        value = numbers[0][0]
        year = value == int(value) and 1900 <= value <= 2100
        if abs(value) >= 10 and value != 100 and not year:
            found.add(number_text(round(value, 2)))
    return found


def _paragraph_key(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def test_documents(test_items: Iterable[Mapping[str, Any]]) -> tuple[list[set[str]], set[str]]:
    """The numeric cells of each test table and the normalized lines of every test text, read from the items'
    user messages (a table line starts with `|`)."""
    tables, lines = {}, set()
    for item in test_items:
        user = item["messages"][1]["content"]
        cells = [c for line in user.splitlines() if line.startswith("|") for c in line.strip("|").split("|")]
        tables[item["document"]] = _numeric_cells(cells)
        lines |= {_paragraph_key(line) for line in user.splitlines() if not line.startswith("|") and len(line) > 80}
    return [cells for cells in tables.values() if len(cells) >= MIN_CELLS], lines


def overlaps(document: Mapping[str, Any], tables: Sequence[set[str]], lines: set[str]) -> bool:
    """True when the document's table shares OVERLAP_SHARE of its numeric cells with a test table, or one of its
    paragraphs is a line of a test text."""
    cells = _numeric_cells(c for row in document["table"]["table"] for c in row)
    if len(cells) >= MIN_CELLS and any(len(cells & other) >= OVERLAP_SHARE * len(cells) for other in tables):
        return True
    return any(_paragraph_key(p["text"]) in lines for p in document["paragraphs"] if len(p["text"]) > 80)


def build_rows(
    documents: Sequence[Mapping[str, Any]],
    uncertainty: Mapping[str, float],
    tables: Sequence[set[str]],
    lines: set[str],
    count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The rows of the `count` measured questions with the highest U_E among documents that do not overlap a test
    document, highest first, and the counts of the selection."""
    kept, dropped_documents = [], 0
    for document in documents:
        if overlaps(document, tables, lines):
            dropped_documents += 1
            continue
        by_uid = {q["uid"]: q for q in document["questions"]}
        for item in items.tatqa_items([document], "train"):
            question = by_uid[item["id"].removeprefix("tatqa_train_")]
            if item["id"] in uncertainty:
                kept.append((uncertainty[item["id"]], item, document, question))
    kept.sort(key=lambda entry: -entry[0])
    chosen = kept[:count]
    rows = []
    for rank, (ue, item, document, question) in enumerate(chosen):
        answer_text = target(question)
        rows.append(
            {
                "id": item["id"],
                "messages": [*item["messages"], {"role": "assistant", "content": answer_text}],
                "answer": answer_text.rsplit("<answer>", 1)[1].removesuffix("</answer>"),
                "privileged_solution": hint(document, question),
                "confidence": round((len(chosen) - rank) / len(chosen), 6),
                "ue": ue,
                "domain": "tatqa",
                "category": question["answer_type"],
            }
        )
    counts = {
        "documents": len(documents),
        "documents_overlapping_a_test": dropped_documents,
        "measured_questions_kept": len(kept),
        "rows": len(rows),
        "rows_by_type": dict(Counter(row["category"] for row in rows)),
        "ue_threshold": chosen[-1][0] if chosen else None,
    }
    return rows, counts


def pool_items(
    documents: Sequence[Mapping[str, Any]], tables: Sequence[set[str]], lines: set[str], size: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """A seeded sample of `size` train questions as eval items, from documents that overlap no test document."""
    clean = [document for document in documents if not overlaps(document, tables, lines)]
    questions = list(items.tatqa_items(clean, "train"))
    chosen = sorted(random.Random(seed).sample(range(len(questions)), min(size, len(questions))))
    counts = {"documents": len(documents), "documents_overlapping_a_test": len(documents) - len(clean)}
    return [questions[i] for i in chosen], counts | {"questions_clean": len(questions), "pool": len(chosen)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("pool", "rows"))
    parser.add_argument("--tatqa", type=Path, required=True, help="tatqa_dataset_train.json")
    parser.add_argument("--tests", type=Path, nargs="+", required=True, help="test item files of items.py")
    parser.add_argument("--uncertainty", type=Path, help="rows: answer_uncertainty.py output (jsonl)")
    parser.add_argument("--count", type=int, default=1200, help="rows: how many rows")
    parser.add_argument("--size", type=int, default=6000, help="pool: how many questions")
    parser.add_argument("--seed", type=int, default=61, help="pool: sampling seed")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    test_items = [json.loads(line) for path in args.tests for line in path.read_text().splitlines() if line.strip()]
    tables, lines = test_documents(test_items)
    documents = json.loads(args.tatqa.read_text())
    if args.step == "pool":
        built, counts = pool_items(documents, tables, lines, args.size, args.seed)
    else:
        if args.uncertainty is None:
            parser.error("rows needs --uncertainty")
        measured = [json.loads(line) for line in args.uncertainty.read_text().splitlines() if line.strip()]
        uncertainty = {record["id"]: float(record["ue"]) for record in measured}
        built, counts = build_rows(documents, uncertainty, tables, lines, args.count)
    digest = items.write_items(built, args.out)
    print(json.dumps({**counts, "sha256": digest}, indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
