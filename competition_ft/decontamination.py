"""Decontamination auditor for Dual-DB SQLite train/eval splits and external benchmarks (stdlib-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


_WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^a-z0-9_\s]+")
_TABLE_IDENT = r"[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?"
_QUALIFIED_PREFIX = r"(?:[`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?\s*\.\s*)?"
_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    + _QUALIFIED_PREFIX
    + _TABLE_IDENT,
    re.IGNORECASE,
)
_CTE_NAME_RE = re.compile(
    r"(?:\bWITH\s+(?:RECURSIVE\s+)?|,\s*)([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(",
    re.IGNORECASE,
)
_FROM_JOIN_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+" + _QUALIFIED_PREFIX + _TABLE_IDENT,
    re.IGNORECASE,
)
_FROM_CLAUSE_RE = re.compile(
    r"\bFROM\b([^;]*?)(?=\b(?:WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT|UNION|EXCEPT|"
    r"INTERSECT)\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_COMMA_TABLE_RE = re.compile(r",\s*" + _QUALIFIED_PREFIX + _TABLE_IDENT, re.IGNORECASE)
_SQL_START_RE = re.compile(r"^\s*(?:\(|(?:WITH|SELECT|EXPLAIN|PRAGMA|VALUES)\b)", re.IGNORECASE)
_FINAL_SQL_RE = re.compile(r"<final_sql>\s*(.*?)\s*</final_sql>", re.IGNORECASE | re.DOTALL)
_SQL_FENCE_RE = re.compile(r"```sql\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SCHEMA_FENCE_RE = re.compile(r"Schema[^`]*```sql.*?```", re.IGNORECASE | re.DOTALL)
_TASK_MARKER_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:Task|Question|Prompt)[ \t]*:[ \t]*\n?(.*?)(?=\n[ \t]*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_SQL_KEYS = ("gold_sql", "SQL", "sql", "query")
# Eval-side text a training answer must not reproduce: gold fields, plus the faulty SQL of a bug-repair item.
_EVAL_ANSWER_KEYS = (*_SQL_KEYS, "answer", "ground_truth", "solution", "buggy_sql")
SCHEMA_JACCARD_THRESHOLD = 0.5


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace."""
    lowered = text.lower()
    cleaned = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", cleaned).strip()


def normalize_sql(sql: str) -> str:
    """Normalize SQL string for exact-match hashing (lowercase, strip comments/semicolons/extra spaces)."""
    no_line_comments = re.sub(r"--[^\n]*", " ", sql)
    no_block_comments = re.sub(r"/\*.*?\*/", " ", no_line_comments, flags=re.DOTALL)
    collapsed = _WS_RE.sub(" ", no_block_comments.strip().lower()).rstrip(";").strip()
    return collapsed


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


def word_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    tokens = tokenize_words(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def extract_ddl_tables(ddl: str) -> Set[str]:
    return {m.group(1).lower() for m in _CREATE_TABLE_RE.finditer(ddl or "")}


def _mask_parenthesized(text: str) -> str:
    """Replace parenthesized spans with spaces so top-level commas are visible."""
    chars: List[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
            chars.append(" ")
        elif char == ")":
            depth = max(depth - 1, 0)
            chars.append(" ")
        else:
            chars.append(" " if depth else char)
    return "".join(chars)


def _parenthesized_spans(text: str) -> Iterable[str]:
    """Yield the contents of each top-level parenthesized span."""
    depth = 0
    start = -1
    for idx, char in enumerate(text):
        if char == "(":
            if depth == 0:
                start = idx + 1
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            if depth == 0 and start != -1:
                yield text[start:idx]
                start = -1


def _collect_comma_tables(text: str, refs: Set[str]) -> None:
    """Add comma-joined tables from every FROM clause at this nesting level, then recurse into subqueries."""
    masked = _mask_parenthesized(text)
    for clause in _FROM_CLAUSE_RE.finditer(masked):
        start, end = clause.span(1)
        segment = _mask_parenthesized(text[start:end])
        refs.update(m.group(1).lower() for m in _COMMA_TABLE_RE.finditer(segment))
    for inner in _parenthesized_spans(text):
        _collect_comma_tables(inner, refs)


def extract_sql_tables(sql: str) -> Set[str]:
    """Extract table names from FROM/JOIN clauses, including comma lists, excluding CTE aliases."""
    text = sql or ""
    ctes = {m.group(1).lower() for m in _CTE_NAME_RE.finditer(text)}
    refs = {m.group(1).lower() for m in _FROM_JOIN_RE.finditer(text)}
    _collect_comma_tables(text, refs)
    return refs - ctes


def load_records(path: Path) -> List[Dict[str, Any]]:
    """Load records from a JSONL file or a JSON file (list of dicts or dict with 'data'/'items')."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
        if isinstance(obj, dict):
            for key in ("data", "items", "examples", "questions"):
                if isinstance(obj.get(key), list):
                    return [r for r in obj[key] if isinstance(r, dict)]
            return [obj]
        return []
    records: List[Dict[str, Any]] = []
    for line in text.split("\n"):  # str.splitlines also breaks at U+2028 and U+0085 inside JSON strings
        line = line.strip()
        if line:
            record = json.loads(line)
            if isinstance(record, dict):
                records.append(record)
    return records


def _strip_sql_leading_comments(sql: str) -> str:
    text = sql.lstrip()
    while text.startswith(("--", "/*")):
        if text.startswith("--"):
            newline = text.find("\n")
            if newline == -1:
                return ""
            text = text[newline + 1 :].lstrip()
        else:
            end = text.find("*/")
            if end == -1:
                return ""
            text = text[end + 2 :].lstrip()
    return text


def _looks_like_sql(text: str) -> bool:
    """Return True for a plausible SQL statement, so MCQ answers such as 'B' are not hashed as SQL."""
    if not isinstance(text, str):
        return False
    cleaned = _strip_sql_leading_comments(text).strip()
    if len(cleaned) < 8:
        return False
    return _SQL_START_RE.match(cleaned) is not None


def _question_from_text(text: str) -> str:
    """Strip a schema fence, then return the Task-marker question up to the first blank line."""
    without_schema = _SCHEMA_FENCE_RE.sub("", text).strip()
    marker = _TASK_MARKER_RE.search(without_schema)
    if marker and marker.group(1).strip():
        return marker.group(1).strip()
    return without_schema or text.strip()


def _question_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    user_parts: List[str] = []
    for message in messages:
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                user_parts.append(content.strip())
    if not user_parts:
        return ""
    return _question_from_text("\n".join(user_parts))


def _get_question(row: Dict[str, Any]) -> str:
    for key in ("question", "prompt_question", "nl_question", "problem", "instruction", "prompt", "input", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            if key == "prompt":
                return _question_from_text(val)
            return val.strip()
    for key in ("prompt", "messages"):
        val = row.get(key)
        if isinstance(val, list):
            extracted = _question_from_messages(val)
            if extracted:
                return extracted
    return ""


def _sql_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for message in reversed(messages):
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "assistant":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                finals = _FINAL_SQL_RE.findall(content)
                if finals:
                    candidates = [finals[-1]]
                else:
                    fenced = _SQL_FENCE_RE.findall(content)
                    candidates = [fenced[-1]] if fenced else [content]
                for candidate in candidates:
                    if _looks_like_sql(candidate):
                        return candidate.strip()
                return ""
            break
    return ""


def _get_sql(row: Dict[str, Any]) -> str:
    for key in _SQL_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip() and _looks_like_sql(val):
            return val.strip()
    answer = row.get("answer")
    if isinstance(answer, str) and answer.strip() and _looks_like_sql(answer):
        return answer.strip()
    return _sql_from_messages(row.get("messages"))


def _turn_texts(row: Dict[str, Any], role: str) -> List[str]:
    """Contents of the `role` turns in `messages` or a chat-list `prompt`; a scalar `prompt` counts as a user turn."""
    texts: List[str] = []
    for key in ("messages", "prompt"):
        val = row.get(key)
        if isinstance(val, list):
            texts.extend(
                m["content"]
                for m in val
                if isinstance(m, dict) and str(m.get("role", "")).lower() == role and isinstance(m.get("content"), str)
            )
        elif key == "prompt" and role == "user" and isinstance(val, str):
            texts.append(val)
    return texts


def _get_ddl(row: Dict[str, Any]) -> str:
    """Return the `ddl` field, else the user turns, whose schema block holds the CREATE TABLE statements."""
    ddl = row.get("ddl")
    if isinstance(ddl, str) and ddl.strip():
        return ddl
    return "\n".join(_turn_texts(row, "user"))


def _answer_text(row: Dict[str, Any]) -> str:
    """Training text outside the question: assistant turns, the teacher hint and non-schema SQL blocks of the prompt."""
    parts = _turn_texts(row, "assistant")
    hint = row.get("privileged_solution")
    if isinstance(hint, str):
        parts.append(hint)
    for user in _turn_texts(row, "user"):
        parts.extend(block for block in _SQL_FENCE_RE.findall(user) if not extract_ddl_tables(block))
    return "\n".join(p for p in parts if p.strip())


def _eval_reference_text(row: Dict[str, Any]) -> str:
    """Question plus every gold field (and faulty SQL) of an eval row."""
    parts = [_get_question(row)]
    for key in _EVAL_ANSWER_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip() and val.strip() not in parts:
            parts.append(val.strip())
    return "\n".join(p for p in parts if p)


def _ngram_overlap_audit(
    left_rows: Sequence[Dict[str, Any]],
    right_rows: Sequence[Dict[str, Any]],
    n: int,
    max_examples: int = 25,
    left_text: Callable[[Dict[str, Any]], str] = _get_question,
    right_text: Callable[[Dict[str, Any]], str] = _get_question,
) -> Dict[str, Any]:
    """Compute n-gram collisions, max pairwise Jaccard and the colliding left rows (questions unless told otherwise)."""
    left_index: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    left_sets: List[Set[Tuple[str, ...]]] = []
    for idx, row in enumerate(left_rows):
        ng = word_ngrams(left_text(row), n)
        left_sets.append(ng)
        for gram in ng:
            left_index[gram].append(idx)

    colliding_grams: Set[Tuple[str, ...]] = set()
    max_jaccard = 0.0
    max_pair: Optional[Dict[str, Any]] = None
    collision_examples: List[Dict[str, Any]] = []
    eval_items_with_collision = 0
    left_best_hit: Dict[int, Tuple[float, str]] = {}

    for r_idx, r_row in enumerate(right_rows):
        r_ng = word_ngrams(right_text(r_row), n)
        if not r_ng:
            continue
        candidate_left_indices: Set[int] = set()
        for gram in r_ng:
            if gram in left_index:
                colliding_grams.add(gram)
                candidate_left_indices.update(left_index[gram])

        if candidate_left_indices:
            eval_items_with_collision += 1

        for l_idx in candidate_left_indices:
            l_ng = left_sets[l_idx]
            inter = r_ng & l_ng
            union_sz = len(r_ng | l_ng)
            jac = (len(inter) / union_sz) if union_sz else 0.0
            if jac > left_best_hit.get(l_idx, (-1.0, ""))[0]:
                left_best_hit[l_idx] = (jac, str(r_row.get("id", f"right_{r_idx}")))
            if jac > max_jaccard:
                max_jaccard = jac
                max_pair = {
                    "train_id": left_rows[l_idx].get("id", f"left_{l_idx}"),
                    "eval_id": r_row.get("id", f"right_{r_idx}"),
                    "jaccard": round(jac, 4),
                    "shared_ngrams": [" ".join(g) for g in sorted(inter)[:5]],
                }
            if len(collision_examples) < max_examples:
                collision_examples.append(
                    {
                        "train_id": left_rows[l_idx].get("id", f"left_{l_idx}"),
                        "eval_id": r_row.get("id", f"right_{r_idx}"),
                        "jaccard": round(jac, 4),
                        "shared_sample": " ".join(sorted(inter)[0]),
                    }
                )

    return {
        "n": n,
        "unique_colliding_ngrams": len(colliding_grams),
        "eval_items_with_collision": eval_items_with_collision,
        "max_jaccard": round(max_jaccard, 4),
        "max_jaccard_pair": max_pair,
        "sample_collisions": collision_examples[:10],
        "train_items_with_collision": len(left_best_hit),
        "train_hits": [
            {"train_id": str(left_rows[l_idx].get("id", f"left_{l_idx}")), "eval_id": eval_id, "jaccard": round(jac, 4)}
            for l_idx, (jac, eval_id) in sorted(left_best_hit.items())[:200]
        ],
    }


def _schema_match_audit(
    train_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    threshold: float = SCHEMA_JACCARD_THRESHOLD,
) -> Dict[str, Any]:
    """Train rows whose schema (set of DDL table names) has Jaccard >= `threshold` with some eval schema."""
    eval_schemas: Dict[frozenset, str] = {}
    for idx, row in enumerate(eval_rows):
        tables = frozenset(extract_ddl_tables(_get_ddl(row)))
        if tables:
            eval_schemas.setdefault(tables, str(row.get("id", f"eval_{idx}")))
    max_jaccard = 0.0
    hits: List[Dict[str, Any]] = []
    for idx, row in enumerate(train_rows):
        tables = extract_ddl_tables(_get_ddl(row))
        if not tables or not eval_schemas:
            continue
        jac, eval_id = max((len(tables & s) / len(tables | s), eid) for s, eid in eval_schemas.items())
        max_jaccard = max(max_jaccard, jac)
        if jac >= threshold:
            hits.append({"train_id": str(row.get("id", f"train_{idx}")), "eval_id": eval_id, "jaccard": round(jac, 4)})
    return {
        "threshold": threshold,
        "eval_schema_count": len(eval_schemas),
        "count": len(hits),
        "max_jaccard": round(max_jaccard, 4),
        "hits": hits[:200],
    }


def audit_pair(
    train_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    pair_label: str = "train_vs_eval",
) -> Dict[str, Any]:
    """Run full decontamination checks between two datasets."""
    train_q_hashes: Dict[str, str] = {}
    train_sql_hashes: Dict[str, str] = {}
    train_domains: Set[str] = set()
    train_ddl_tables: Set[str] = set()
    train_sql_tables: Set[str] = set()

    for idx, row in enumerate(train_rows):
        rid = str(row.get("id", f"train_{idx}"))
        q = normalize_text(_get_question(row))
        if q:
            train_q_hashes[sha256_hex(q)] = rid
        s = normalize_sql(_get_sql(row))
        if s:
            train_sql_hashes[sha256_hex(s)] = rid
        if row.get("domain"):
            train_domains.add(str(row["domain"]).strip().lower())
        train_ddl_tables.update(extract_ddl_tables(_get_ddl(row)))
        if _get_sql(row):
            train_sql_tables.update(extract_sql_tables(_get_sql(row)))

    exact_q_overlaps: List[Dict[str, str]] = []
    exact_sql_overlaps: List[Dict[str, str]] = []
    eval_domains: Set[str] = set()
    eval_ddl_tables: Set[str] = set()
    eval_sql_tables: Set[str] = set()

    for idx, row in enumerate(eval_rows):
        eid = str(row.get("id", f"eval_{idx}"))
        q = normalize_text(_get_question(row))
        if q:
            qh = sha256_hex(q)
            if qh in train_q_hashes:
                exact_q_overlaps.append({"train_id": train_q_hashes[qh], "eval_id": eid, "hash": qh})
        s = normalize_sql(_get_sql(row))
        if s:
            sh = sha256_hex(s)
            if sh in train_sql_hashes:
                exact_sql_overlaps.append({"train_id": train_sql_hashes[sh], "eval_id": eid, "hash": sh})
        if row.get("domain"):
            eval_domains.add(str(row["domain"]).strip().lower())
        eval_ddl_tables.update(extract_ddl_tables(_get_ddl(row)))
        if _get_sql(row):
            eval_sql_tables.update(extract_sql_tables(_get_sql(row)))

    train_ids = {str(row["id"]) for row in train_rows if row.get("id") is not None}
    id_overlap = sorted(train_ids & {str(row["id"]) for row in eval_rows if row.get("id") is not None})
    domain_overlap = sorted(train_domains & eval_domains)
    ddl_table_overlap = sorted(train_ddl_tables & eval_ddl_tables)
    sql_table_overlap = sorted(train_sql_tables & eval_sql_tables)

    ngram6 = _ngram_overlap_audit(train_rows, eval_rows, n=6)
    ngram8 = _ngram_overlap_audit(train_rows, eval_rows, n=8)
    ngram13 = _ngram_overlap_audit(train_rows, eval_rows, n=13)
    answer_ngram = _ngram_overlap_audit(
        train_rows, eval_rows, n=13, left_text=_answer_text, right_text=_eval_reference_text
    )

    passed = (
        len(id_overlap) == 0
        and len(exact_q_overlaps) == 0
        and len(exact_sql_overlaps) == 0
        and len(domain_overlap) == 0
        and len(ddl_table_overlap) == 0
        and len(sql_table_overlap) == 0
    )

    return {
        "pair": pair_label,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "passed": passed,
        "id_overlap_count": len(id_overlap),
        "id_overlap": id_overlap[:20],
        "exact_question_overlap_count": len(exact_q_overlaps),
        "exact_question_overlaps": exact_q_overlaps[:20],
        "exact_sql_overlap_count": len(exact_sql_overlaps),
        "exact_sql_overlaps": exact_sql_overlaps[:20],
        "domain_overlap_count": len(domain_overlap),
        "domain_overlap": domain_overlap,
        "ddl_table_overlap_count": len(ddl_table_overlap),
        "ddl_table_overlap": ddl_table_overlap,
        "sql_table_overlap_count": len(sql_table_overlap),
        "sql_table_overlap": sql_table_overlap,
        "train_domains": sorted(train_domains),
        "eval_domains": sorted(eval_domains),
        "train_table_count": len(train_ddl_tables),
        "eval_table_count": len(eval_ddl_tables),
        "ngram_6": ngram6,
        "ngram_8": ngram8,
        "ngram_13": ngram13,
        "answer_ngram_13": answer_ngram,
        "schema_match": _schema_match_audit(train_rows, eval_rows),
    }


def audit_datasets(
    train_path: Path,
    eval_path: Path,
    external_paths: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Audit train vs eval plus optional external benchmark files."""
    train_rows = load_records(train_path)
    eval_rows = load_records(eval_path)
    primary_audit = audit_pair(train_rows, eval_rows, pair_label="train_vs_eval")

    external_audits: List[Dict[str, Any]] = []
    for ext_path in external_paths or []:
        ext_rows = load_records(ext_path)
        external_audits.append(
            audit_pair(train_rows, ext_rows, pair_label=f"train_vs_{ext_path.name}")
        )
        external_audits.append(
            audit_pair(eval_rows, ext_rows, pair_label=f"eval_vs_{ext_path.name}")
        )

    all_passed = primary_audit["passed"] and all(
        ea["exact_question_overlap_count"] == 0 and ea["exact_sql_overlap_count"] == 0
        for ea in external_audits
    )

    return {
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "external_paths": [str(p) for p in (external_paths or [])],
        "passed": all_passed,
        "train_vs_eval": primary_audit,
        "external_audits": external_audits,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a concise human-readable Markdown decontamination audit report."""
    tv = report["train_vs_eval"]
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"# Decontamination Audit Report ({status})",
        "",
        f"- **Train file:** `{report['train_path']}` ({tv['train_count']} items, {len(tv['train_domains'])} domains, {tv['train_table_count']} DDL tables)",
        f"- **Eval file:** `{report['eval_path']}` ({tv['eval_count']} items, {len(tv['eval_domains'])} domains, {tv['eval_table_count']} DDL tables)",
        "",
        "## Train vs Held-Out Eval Checks",
        "",
        "| Check | Result | Metric |",
        "| --- | --- | --- |",
        f"| Exact id overlap | {'PASS' if tv['id_overlap_count'] == 0 else 'FAIL'} | {tv['id_overlap_count']} |",
        f"| Exact normalized question hash overlap | {'PASS' if tv['exact_question_overlap_count'] == 0 else 'FAIL'} | {tv['exact_question_overlap_count']} |",
        f"| Exact normalized gold SQL hash overlap | {'PASS' if tv['exact_sql_overlap_count'] == 0 else 'FAIL'} | {tv['exact_sql_overlap_count']} |",
        f"| Domain intersection | {'PASS' if tv['domain_overlap_count'] == 0 else 'FAIL'} | {tv['domain_overlap_count']} |",
        f"| DDL table-name intersection | {'PASS' if tv['ddl_table_overlap_count'] == 0 else 'FAIL'} | {tv['ddl_table_overlap_count']} |",
        f"| SQL FROM/JOIN table intersection | {'PASS' if tv['sql_table_overlap_count'] == 0 else 'FAIL'} | {tv['sql_table_overlap_count']} |",
        f"| Question 6-gram collisions (max Jaccard) | INFO | {tv['ngram_6']['unique_colliding_ngrams']} unique n-grams ({tv['ngram_6']['eval_items_with_collision']} eval items), max Jaccard {tv['ngram_6']['max_jaccard']:.4f} |",
        f"| Question 8-gram collisions (max Jaccard) | INFO | {tv['ngram_8']['unique_colliding_ngrams']} unique n-grams ({tv['ngram_8']['eval_items_with_collision']} eval items), max Jaccard {tv['ngram_8']['max_jaccard']:.4f} |",
        f"| Question 13-gram collisions (train rows) | INFO | {tv['ngram_13']['train_items_with_collision']} train rows, {tv['ngram_13']['eval_items_with_collision']} eval items |",
        "",
        f"**Train domains ({len(tv['train_domains'])}):** {', '.join(tv['train_domains'])}",
        "",
        f"**Eval domains ({len(tv['eval_domains'])}):** {', '.join(tv['eval_domains'])}",
    ]

    if tv["ngram_6"]["sample_collisions"]:
        lines.extend(["", "### Sample 6-gram collisions", ""])
        for ex in tv["ngram_6"]["sample_collisions"][:5]:
            lines.append(
                f"- `{ex['train_id']}` vs `{ex['eval_id']}` (Jaccard {ex['jaccard']}): `\"{ex['shared_sample']}\"`"
            )

    if tv["ngram_8"]["sample_collisions"]:
        lines.extend(["", "### Sample 8-gram collisions", ""])
        for ex in tv["ngram_8"]["sample_collisions"][:5]:
            lines.append(
                f"- `{ex['train_id']}` vs `{ex['eval_id']}` (Jaccard {ex['jaccard']}): `\"{ex['shared_sample']}\"`"
            )

    if report["external_audits"]:
        lines.extend(["", "## External Benchmark Audits", ""])
        for ea in report["external_audits"]:
            lines.append(
                f"- **{ea['pair']}**: exact_q={ea['exact_question_overlap_count']}, "
                f"exact_sql={ea['exact_sql_overlap_count']}, "
                f"6gram_collisions={ea['ngram_6']['unique_colliding_ngrams']} (maxJ={ea['ngram_6']['max_jaccard']:.4f}), "
                f"8gram_collisions={ea['ngram_8']['unique_colliding_ngrams']} (maxJ={ea['ngram_8']['max_jaccard']:.4f})"
            )

    return "\n".join(lines) + "\n"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pair_flags(audit: Dict[str, Any], strict_schema: bool) -> Dict[str, int]:
    """Counts that fail a pair; table-name intersections fail only under the DualDB rule (`strict_schema`)."""
    flags = {
        "ids": audit["id_overlap_count"],
        "prompt exact": audit["exact_question_overlap_count"],
        "prompt 13-gram": audit["ngram_13"]["train_items_with_collision"],
        "gold SQL exact": audit["exact_sql_overlap_count"],
        "domains": audit["domain_overlap_count"],
        "schema J>=0.5": audit["schema_match"]["count"],
        "answer 13-gram": audit["answer_ngram_13"]["train_items_with_collision"],
    }
    if strict_schema:
        flags["DDL tables"] = audit["ddl_table_overlap_count"]
        flags["SQL tables"] = audit["sql_table_overlap_count"]
    return flags


def audit_matrix(train_paths: Sequence[Path], eval_sets: Sequence[Tuple[str, Path]]) -> Dict[str, Any]:
    """Audit every training file against every named eval set.

    The DualDB rule (no shared domain or table name) applies to eval sets whose rows carry a `domain`.
    """
    trains = [(path, load_records(path)) for path in train_paths]
    evals = []
    for name, path in eval_sets:
        rows = load_records(path)
        evals.append(
            {
                "name": name,
                "path": str(path),
                "sha256": _file_sha256(path),
                "rows": len(rows),
                "sql_rows": sum(1 for r in rows if any(isinstance(r.get(k), str) and r[k].strip() for k in _SQL_KEYS)),
                "ddl_rows": sum(1 for r in rows if extract_ddl_tables(_get_ddl(r))),
                "domain_rows": sum(1 for r in rows if r.get("domain")),
                "records": rows,
            }
        )
    pairs = []
    for train_path, train_rows in trains:
        for ev in evals:
            audit = audit_pair(train_rows, ev["records"], pair_label=f"{train_path.name}_vs_{ev['name']}")
            flags = _pair_flags(audit, strict_schema=ev["domain_rows"] > 0)
            pairs.append(
                {
                    "train": train_path.name,
                    "eval": ev["name"],
                    "flags": flags,
                    "clean": not any(flags.values()),
                    **audit,
                }
            )
    return {
        "train_files": [
            {"path": str(p), "name": p.name, "sha256": _file_sha256(p), "rows": len(rows)} for p, rows in trains
        ],
        "eval_sets": [{k: v for k, v in ev.items() if k != "records"} for ev in evals],
        "passed": all(pair["clean"] for pair in pairs),
        "pairs": pairs,
    }


def _table_cell(count: int, applies: bool, info: bool = False) -> str:
    if not applies and count == 0:
        return "n/a"
    return f"{count} (info)" if info and count else str(count)


def render_matrix_markdown(report: Dict[str, Any], notes: Sequence[str] = ()) -> str:
    """Render the training-file x eval-set table, every failing hit by id, and the method."""
    evals = {ev["name"]: ev for ev in report["eval_sets"]}
    lines = [
        f"# Decontamination of the final training files ({'PASS' if report['passed'] else 'FAIL'})",
        "",
        "Training files:",
        "",
    ]
    lines += [f"- `{t['path']}`: {t['rows']} rows, sha256 `{t['sha256']}`" for t in report["train_files"]]
    lines += ["", "Eval sets:", ""]
    lines += [
        f"- `{ev['name']}`: `{ev['path']}`, {ev['rows']} rows, sha256 `{ev['sha256'][:16]}`" for ev in evals.values()
    ]
    lines += [
        "",
        "| Training file | Eval set | ids | prompt exact | prompt 13-gram | gold SQL exact | domains | DDL tables | SQL tables | schema J>=0.5 | answer 13-gram |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in report["pairs"]:
        ev = evals[pair["eval"]]
        strict = ev["domain_rows"] > 0
        lines.append(
            "| "
            + " | ".join(
                [
                    pair["train"],
                    pair["eval"],
                    str(pair["id_overlap_count"]),
                    str(pair["exact_question_overlap_count"]),
                    str(pair["ngram_13"]["train_items_with_collision"]),
                    _table_cell(pair["exact_sql_overlap_count"], ev["sql_rows"] > 0),
                    _table_cell(pair["domain_overlap_count"], strict),
                    _table_cell(pair["ddl_table_overlap_count"], ev["ddl_rows"] > 0, info=not strict),
                    _table_cell(pair["sql_table_overlap_count"], ev["sql_rows"] > 0, info=not strict),
                    _table_cell(pair["schema_match"]["count"], ev["ddl_rows"] > 0),
                    str(pair["answer_ngram_13"]["train_items_with_collision"]),
                ]
            )
            + " |"
        )

    hit_lines: List[str] = []
    for pair in report["pairs"]:
        label = f"{pair['train']} x {pair['eval']}"
        hits = {
            "ids": [f"`{i}`" for i in pair["id_overlap"]],
            "prompt exact": [f"`{h['train_id']}` = `{h['eval_id']}`" for h in pair["exact_question_overlaps"]],
            "prompt 13-gram": [f"`{h['train_id']}` ~ `{h['eval_id']}`" for h in pair["ngram_13"]["train_hits"]],
            "gold SQL exact": [f"`{h['train_id']}` = `{h['eval_id']}`" for h in pair["exact_sql_overlaps"]],
            "domains": [f"`{d}`" for d in pair["domain_overlap"]],
            "DDL tables": [f"`{t}`" for t in pair["ddl_table_overlap"]],
            "SQL tables": [f"`{t}`" for t in pair["sql_table_overlap"]],
            "schema J>=0.5": [
                f"`{h['train_id']}` ~ `{h['eval_id']}` (J={h['jaccard']})" for h in pair["schema_match"]["hits"]
            ],
            "answer 13-gram": [f"`{h['train_id']}` ~ `{h['eval_id']}`" for h in pair["answer_ngram_13"]["train_hits"]],
        }
        for check, count in pair["flags"].items():
            if count:
                hit_lines.append(f"- {label}, {check} ({count}): {', '.join(hits[check])}")
    lines += ["", "## Hits", ""] + (hit_lines or ["None."])

    info = [
        f"- {p['train']} x {p['eval']}: {p['ddl_table_overlap_count']} DDL and "
        f"{p['sql_table_overlap_count']} SQL table names, "
        f"max schema Jaccard {p['schema_match']['max_jaccard']}: {', '.join(p['ddl_table_overlap'])}"
        for p in report["pairs"]
        if evals[p["eval"]]["domain_rows"] == 0 and (p["ddl_table_overlap_count"] or p["sql_table_overlap_count"])
    ]
    if info:
        lines += ["", "## Shared table names (info: no domain rule for these sets)", ""] + info

    lines += [
        "",
        "## Method",
        "",
        "- Prompt text: the question as `_get_question` extracts it (schema block, faulty-SQL block and the fixed "
        "instruction line removed), the text the earlier 6- and 8-gram check used.",
        "- ids, prompt exact and gold SQL exact count eval items: exact id; sha256 of the normalized question "
        "(lowercase, punctuation removed, whitespace collapsed); sha256 of the normalized SQL (lowercase, comments, "
        "whitespace and final semicolon removed) of the training row's final SQL against the eval gold SQL.",
        "- 13-gram columns count training rows: word tokens `[a-z0-9_]+`, lowercased; a row counts if it shares at "
        "least one 13-gram with any eval item (no Jaccard cut).",
        "- answer 13-gram: training answer text (assistant turns, the `privileged_solution` teacher hint, "
        "the faulty SQL of a bug-repair prompt) against the eval question, every gold field (`gold_sql`, `SQL`, "
        "`answer`, `ground_truth`, `solution`) and the eval faulty SQL.",
        "- domains, DDL tables, SQL tables: set intersections; DDL from the `ddl` field or the schema block of "
        "the user turn. They fail a pair for eval sets with a `domain` field (DualDB); for the others they are info.",
        f"- schema J>=0.5: training rows whose set of DDL table names has Jaccard >= {SCHEMA_JACCARD_THRESHOLD} with "
        "an eval schema.",
        "- `n/a`: the eval set has no field for that check.",
    ]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def write_audit_reports(
    report: Dict[str, Any],
    json_out: Optional[Path] = None,
    md_out: Optional[Path] = None,
) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown_report(report), encoding="utf-8")


def _parse_eval_set(spec: str) -> Tuple[str, Path]:
    name, sep, path = spec.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"--eval-set needs NAME=PATH, got {spec!r}")
    return name, Path(path)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run decontamination audit on train/eval SQL JSONL datasets.")
    parser.add_argument(
        "--train", type=Path, nargs="+", required=True, help="Train JSONL; several only with --eval-set."
    )
    parser.add_argument("--eval", dest="eval_path", type=Path, default=None, help="Path to held-out eval JSONL.")
    parser.add_argument("--external", type=Path, nargs="*", default=[], help="Optional external JSON/JSONL benchmark files.")
    parser.add_argument(
        "--eval-set", type=_parse_eval_set, action="append", default=[], metavar="NAME=PATH",
        help="Matrix mode: audit every --train file against each named eval set (repeatable).",
    )
    parser.add_argument("--note", action="append", default=[], help="Matrix mode: a line for the report's Notes.")
    parser.add_argument("--json-out", type=Path, default=None, help="Output path for JSON audit report.")
    parser.add_argument("--md-out", type=Path, default=None, help="Output path for Markdown audit report.")
    parser.add_argument("--fail-on-8gram", action="store_true", help="Exit non-zero if any 8-gram collision exists.")
    args = parser.parse_args(argv)
    if not args.eval_set and (len(args.train) != 1 or args.eval_path is None):
        parser.error("give one --train and --eval, or --eval-set NAME=PATH for matrix mode")
    return args


def _main_matrix(args: argparse.Namespace) -> int:
    report = audit_matrix(args.train, args.eval_set)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_matrix_markdown(report, args.note), encoding="utf-8")
    for pair in report["pairs"]:
        failing = {k: v for k, v in pair["flags"].items() if v}
        print(f"{'clean' if pair['clean'] else 'FLAGGED'} {pair['train']} x {pair['eval']} {failing or ''}")
    return 0 if report["passed"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.eval_set:
        return _main_matrix(args)
    report = audit_datasets(args.train[0], args.eval_path, external_paths=args.external)
    write_audit_reports(report, json_out=args.json_out, md_out=args.md_out)
    tv = report["train_vs_eval"]
    print(
        f"Decontamination {'PASS' if report['passed'] else 'FAIL'} | "
        f"exact_q={tv['exact_question_overlap_count']} exact_sql={tv['exact_sql_overlap_count']} "
        f"domain_overlap={tv['domain_overlap_count']} ddl_tbl_overlap={tv['ddl_table_overlap_count']} "
        f"sql_tbl_overlap={tv['sql_table_overlap_count']} "
        f"6gram={tv['ngram_6']['unique_colliding_ngrams']} (maxJ={tv['ngram_6']['max_jaccard']:.4f}) "
        f"8gram={tv['ngram_8']['unique_colliding_ngrams']} (maxJ={tv['ngram_8']['max_jaccard']:.4f})"
    )
    if not report["passed"]:
        return 1
    if args.fail_on_8gram:
        audits = [tv] + report["external_audits"]
        if any(a["ngram_8"]["unique_colliding_ngrams"] > 0 for a in audits):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
