"""Build the finance items of experiment 061 from the released TAT-QA and FinQA files.

    python competition_ft/generality/finance/items.py --tatqa tatqa_dataset_test_gold.json --finqa test.json \
        --out-dir <dir>
writes tatqa_test.jsonl and finqa_test.jsonl: one question per line with its two chat messages, the reference answer,
`kind` (number or spans), its scale and `checker: finance`, which eval_public.py routes to finance/check.py.
TAT-QA is CC BY 4.0 (NExTplusplus/TAT-QA), FinQA is MIT (czyssrs/FinQA). Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

_HALO_PRIVATE = Path(__file__).resolve().parents[3]
if str(_HALO_PRIVATE) not in sys.path:
    sys.path.insert(0, str(_HALO_PRIVATE))

from competition_ft.generality.finance import check  # noqa: E402

SYSTEM = (
    "You are a careful financial analyst. Read the table and the text, then answer the question in short, clear "
    "steps. End your reply with the final answer on its own line as <answer>ANSWER</answer>. For a number, write it "
    "in the unit that the table or the text uses, without a currency sign, and write a percentage as a number such "
    "as 17.7. For an answer taken from the table or the text, copy its words exactly, and separate several answers "
    "with ' | '."
)


def table_text(rows: Sequence[Sequence[str]]) -> str:
    return "\n".join("| " + " | ".join(str(cell).strip() for cell in row) + " |" for row in rows)


def messages(table: Sequence[Sequence[str]], paragraphs: Sequence[str], question: str) -> list[dict[str, str]]:
    text = "\n".join(p.strip() for p in paragraphs if p.strip())
    user = f"Table:\n{table_text(table)}\n\nText:\n{text}\n\nQuestion: {question.strip()}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def is_number_answer(question: Mapping[str, Any]) -> bool:
    """A count or arithmetic question whose answer reads as a number (one train answer is a date)."""
    if question["answer_type"] not in ("arithmetic", "count"):
        return False
    try:
        float(question["answer"])
    except (TypeError, ValueError):
        return False
    return True


def answer_strings(answer: Any) -> list[str]:
    return [str(a) for a in answer] if isinstance(answer, list) else [str(answer)]


def tatqa_items(documents: Sequence[Mapping[str, Any]], split: str) -> Iterator[dict[str, Any]]:
    """One item per TAT-QA question. A count or arithmetic answer is a number; any other answer is a list of
    strings."""
    for document in documents:
        paragraphs = [p["text"] for p in sorted(document["paragraphs"], key=lambda p: p["order"])]
        for question in document["questions"]:
            number = is_number_answer(question)
            yield {
                "id": f"tatqa_{split}_{question['uid']}",
                "source": f"tatqa_{split}",
                "subject": question["answer_type"],
                "level": question["answer_from"],
                "document": document["table"]["uid"],
                "checker": "finance",
                "kind": "number" if number else "spans",
                "answer": float(question["answer"]) if number else answer_strings(question["answer"]),
                "answer_values": [float(question["answer"])] if number else None,
                "scale": question["scale"],
                "percent_forms": [0.01] if question["scale"] == "percent" else [],
                "derivation": question.get("derivation", ""),
                "messages": messages(document["table"]["table"], paragraphs, question["question"]),
            }


def finqa_items(examples: Sequence[Mapping[str, Any]], split: str) -> Iterator[dict[str, Any]]:
    """One item per FinQA question. The references of a number are the program's result and the annotators' answer;
    both admit 100 times and a hundredth of themselves, as a program often returns a percent as a fraction."""
    for example in examples:
        qa = example["qa"]
        result = qa["exe_ans"]
        number = isinstance(result, (int, float))
        values = [float(result)] if number else None
        human = check.read_numbers(str(qa.get("answer", "")))
        if number and len(human) == 1:
            values.append(human[0][0])
        yield {
            "id": f"finqa_{split}_{example['id']}",
            "source": f"finqa_{split}",
            "subject": "finqa",
            "level": None,
            "document": example["filename"],
            "checker": "finance",
            "kind": "number" if number else "spans",
            "answer": float(result) if number else [str(result)],
            "answer_values": values,
            "scale": "",
            "percent_forms": [100, 0.01],
            "derivation": qa.get("program", ""),
            "messages": messages(example["table"], [*example["pre_text"], *example["post_text"]], qa["question"]),
        }


def write_items(rows: Sequence[Mapping[str, Any]], path: Path) -> str:
    """Write `rows` as JSON lines and return the file's sha256."""
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tatqa", type=Path, required=True, help="tatqa_dataset_<split>.json")
    parser.add_argument("--tatqa-split", default="test")
    parser.add_argument("--finqa", type=Path, help="FinQA test.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    built = {f"tatqa_{args.tatqa_split}": list(tatqa_items(json.loads(args.tatqa.read_text()), args.tatqa_split))}
    if args.finqa:
        built["finqa_test"] = list(finqa_items(json.loads(args.finqa.read_text()), "test"))
    for name, rows in built.items():
        digest = write_items(rows, args.out_dir / f"{name}.jsonl")
        print(f"{name}: {len(rows)} items, sha256 {digest}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
