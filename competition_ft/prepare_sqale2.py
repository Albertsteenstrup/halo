"""Curator for the 2026 MIT-licensed SQaLe-2 text-to-SQL dataset.

Joins `trl-lab/SQaLe-2-text-to-SQL-Queries` with `trl-lab/SQaLe-2-text-to-SQL-Schemas`
on `schema_id`, filters to multi-table `hard`/`extra_hard` queries, prunes oversized
DDLs to relevant tables plus bounded distractors, cycles across five realistic
business phrasing styles, validates single read-only SQLite statements, and emits
JSONL rows compatible with Dual-DB / Halo SFT pipelines.

Works in three modes:
  1. Fast parquet mode when `pyarrow` + `huggingface_hub` (or `datasets`) are installed
     (reads only `schema_id`, `full_schema` from schema shards, skipping the multi-GB
     `schema_content` column).
  2. Pure-stdlib mode via the Hugging Face Datasets Server REST API (zero external
     dependencies, deterministic seeded sampling).
  3. Fully offline mode via `--local-queries` and `--local-schemas` JSON/JSONL files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sqlite3
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    from competition_ft.decontamination import extract_sql_tables
    from competition_ft.sql_env import SYSTEM_PROMPT_SINGLE
    from competition_ft.sql_verifier import is_single_readonly_statement
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from decontamination import extract_sql_tables  # type: ignore
    from sql_env import SYSTEM_PROMPT_SINGLE  # type: ignore
    from sql_verifier import is_single_readonly_statement  # type: ignore

QUERIES_DATASET = "trl-lab/SQaLe-2-text-to-SQL-Queries"
SCHEMAS_DATASET = "trl-lab/SQaLe-2-text-to-SQL-Schemas"
SOURCE_TAG = "trl-lab/SQaLe-2"
DATASETS_SERVER_BASE = "https://datasets-server.huggingface.co"

PHRASING_STYLES: Tuple[str, ...] = (
    "evidence_supported",
    "structured",
    "requirements_list",
    "verbose",
    "casual",
)

FALLBACK_PHRASING_STYLES: Tuple[str, ...] = (
    "short_high_level",
    "short_ambiguous",
    "spelling_grammar_mistakes",
)

DEFAULT_DIFFICULTIES: Tuple[str, ...] = ("hard", "extra_hard")

_CREATE_TABLE_START_RE = re.compile(
    r"CREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:(?:`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|\w+)\.)?"
    r"(?:`([^`]+)`|\"([^\"]+)\"|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_$]*))",
    re.IGNORECASE,
)


def _build_ssl_context() -> ssl.SSLContext:
    """Create a verified TLS context, preferring SSL_CERT_FILE or certifi on macOS."""
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile and Path(cafile).exists():
        return ssl.create_default_context(cafile=cafile)
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _http_get_json(url: str, timeout: float = 45.0, retries: int = 3) -> Dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "halo-sqale2-curator/1.0"}
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {hf_token}"

    ssl_ctx = _build_ssl_context() if parsed.scheme == "https" else None
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            status = exc.code
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {status} from {url}: {body}")
            if status in (408, 429) or status >= 500:
                if attempt < retries:
                    time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = RuntimeError(f"Request error ({type(exc).__name__}): {exc}")
            if attempt < retries:
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            raise last_err from None
    assert last_err is not None
    raise last_err


def clean_schema_ddl(raw_ddl: str) -> str:
    """Normalize SQaLe-2 `full_schema` strings (unwrap outer JSON string quotes if present)."""
    if not isinstance(raw_ddl, str):
        return ""
    text = raw_ddl.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            decoded = json.loads(text)
            if isinstance(decoded, str):
                text = decoded.strip()
        except json.JSONDecodeError:
            if text.startswith('"CREATE ') or text.startswith('"create '):
                text = text[1:-1].strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def split_create_table_statements(ddl: str) -> List[Tuple[str, str]]:
    """Parse individual `CREATE TABLE ...;` statements into `(table_name_lower, stmt)` pairs."""
    cleaned = clean_schema_ddl(ddl)
    if not cleaned:
        return []

    results: List[Tuple[str, str]] = []
    n = len(cleaned)
    pos = 0

    while pos < n:
        match = _CREATE_TABLE_START_RE.search(cleaned, pos)
        if not match:
            break

        table_name = next(g for g in match.groups() if g is not None)
        start_idx = match.start()

        # Scan forward to the terminating semicolon outside quotes/comments/parens.
        i = match.end()
        depth = 0
        in_quote: Optional[str] = None
        end_idx = n
        while i < n:
            ch = cleaned[i]
            if in_quote:
                if ch == in_quote:
                    if i + 1 < n and cleaned[i + 1] == in_quote:
                        i += 2
                        continue
                    in_quote = None
                i += 1
                continue
            if ch == "-" and i + 1 < n and cleaned[i + 1] == "-":
                nl = cleaned.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
                continue
            if ch == "/" and i + 1 < n and cleaned[i + 1] == "*":
                close = cleaned.find("*/", i + 2)
                i = n if close == -1 else close + 2
                continue
            if ch in ("'", '"', "`"):
                in_quote = ch
                i += 1
                continue
            if ch == "[":
                close_br = cleaned.find("]", i + 1)
                i = n if close_br == -1 else close_br + 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth > 0:
                    depth -= 1
            elif ch == ";" and depth == 0:
                end_idx = i + 1
                break
            i += 1

        stmt = cleaned[start_idx:end_idx].strip()
        if not stmt.endswith(";"):
            stmt += ";"
        results.append((table_name.lower(), stmt))
        pos = end_idx

    return results


def parse_relevant_tables(raw_relevant: Any) -> List[str]:
    """Parse SQaLe-2 `relevant_tables` (JSON-encoded string list or Python list)."""
    if isinstance(raw_relevant, list):
        return [str(t).strip() for t in raw_relevant if str(t).strip()]
    if isinstance(raw_relevant, str):
        text = raw_relevant.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except json.JSONDecodeError:
            pass
        return [part.strip(" \"'[]") for part in text.split(",") if part.strip(" \"'[]")]
    return []


def prune_ddl_to_tables(
    full_schema: str,
    relevant_tables: Sequence[str],
    sql: str,
    *,
    max_tables: int = 12,
    max_distractors: int = 4,
    rng: Optional[random.Random] = None,
) -> Tuple[str, int]:
    """Prune a large SQaLe-2 DDL down to relevant + SQL-referenced tables plus bounded distractors.

    Returns `(pruned_ddl, kept_table_count)`.
    """
    stmts = split_create_table_statements(full_schema)
    if not stmts:
        cleaned = clean_schema_ddl(full_schema)
        return cleaned, 0

    if len(stmts) <= max_tables:
        return "\n\n".join(stmt for _, stmt in stmts), len(stmts)

    required_names: Set[str] = {t.lower() for t in relevant_tables if t}
    required_names.update(extract_sql_tables(sql))

    required_stmts: List[Tuple[str, str]] = []
    other_stmts: List[Tuple[str, str]] = []
    seen_tables: Set[str] = set()

    for tbl, stmt in stmts:
        if tbl in seen_tables:
            continue
        seen_tables.add(tbl)
        if tbl in required_names:
            required_stmts.append((tbl, stmt))
        else:
            other_stmts.append((tbl, stmt))

    # If parsing missed table names (e.g. schema-qualified), keep the first max_tables.
    if not required_stmts:
        kept = stmts[:max_tables]
        return "\n\n".join(stmt for _, stmt in kept), len(kept)

    distractor_budget = min(max_distractors, max(0, max_tables - len(required_stmts)))
    if distractor_budget > 0 and other_stmts:
        if rng is not None:
            chosen_distractors = rng.sample(other_stmts, k=min(distractor_budget, len(other_stmts)))
        else:
            chosen_distractors = other_stmts[:distractor_budget]
    else:
        chosen_distractors = []

    kept_all = required_stmts + chosen_distractors
    if rng is not None:
        rng.shuffle(kept_all)

    return "\n\n".join(stmt for _, stmt in kept_all), len(kept_all)


def select_phrasing(
    questions_field: Any,
    cycle_index: int,
    styles: Sequence[str] = PHRASING_STYLES,
) -> Tuple[str, str]:
    """Pick a phrasing style deterministically by cycling through `styles`.

    Returns `(style_name, question_text)`.
    """
    if isinstance(questions_field, str):
        text = questions_field.strip()
        return ("raw", text)

    if not isinstance(questions_field, dict):
        return ("", "")

    if styles:
        preferred = styles[cycle_index % len(styles)]
        val = questions_field.get(preferred)
        if isinstance(val, str) and val.strip():
            return (preferred, val.strip())

    for fallback in list(styles) + list(FALLBACK_PHRASING_STYLES):
        cand = questions_field.get(fallback)
        if isinstance(cand, str) and cand.strip():
            return (fallback, cand.strip())

    for key, cand in questions_field.items():
        if isinstance(cand, str) and cand.strip():
            return (str(key), cand.strip())

    return ("", "")


def check_sqlite_compiles(ddl: str, sql: str) -> Tuple[bool, Optional[str]]:
    """Verify DDL builds in-memory SQLite tables and `EXPLAIN QUERY PLAN <sql>` parses cleanly."""
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(":memory:")
        conn.executescript(ddl)
        cleaned_sql = sql.strip().rstrip(";").strip()
        if not cleaned_sql:
            return False, "empty SQL"
        conn.execute(f"EXPLAIN QUERY PLAN {cleaned_sql}")
        return True, None
    except sqlite3.Error as exc:
        return False, str(exc)
    finally:
        if conn is not None:
            conn.close()


def format_sqale2_record(
    query_row: Dict[str, Any],
    full_schema: str,
    cycle_index: int,
    *,
    max_ddl_tables: int = 12,
    max_distractors: int = 4,
    max_ddl_chars: int = 14000,
    verify_sqlite: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Format a joined SQaLe-2 query + schema into our unified training record.

    Returns `(record, skip_reason)`.
    """
    sql = str(query_row.get("sql") or "").strip()
    ro_ok, ro_reason = is_single_readonly_statement(sql)
    if not ro_ok:
        return None, f"non_readonly:{ro_reason}"

    style, question = select_phrasing(query_row.get("questions"), cycle_index)
    if not question:
        return None, "empty_question"

    relevant_tables = parse_relevant_tables(query_row.get("relevant_tables"))
    pruned_ddl, kept_tables = prune_ddl_to_tables(
        full_schema,
        relevant_tables,
        sql,
        max_tables=max_ddl_tables,
        max_distractors=max_distractors,
        rng=rng,
    )
    if not pruned_ddl:
        return None, "empty_ddl"
    if max_ddl_chars > 0 and len(pruned_ddl) > max_ddl_chars:
        return None, "ddl_too_long"

    if verify_sqlite:
        compiles, err = check_sqlite_compiles(pruned_ddl, sql)
        if not compiles:
            return None, f"sqlite_compile_error:{err}"

    qid = str(query_row.get("question_id") or f"row_{cycle_index:06d}").strip()
    schema_id = str(query_row.get("schema_id") or "").strip()
    difficulty = str(query_row.get("difficulty") or "hard").strip().lower()
    num_rel = query_row.get("number_of_relevant_tables")
    if num_rel is None:
        num_rel = max(len(relevant_tables), len(extract_sql_tables(sql)))

    user_content = f"Schema:\n```sql\n{pruned_ddl}\n```\n\nTask:\n{question}"
    assistant_content = f"<final_sql>\n{sql}\n</final_sql>"

    record: Dict[str, Any] = {
        "id": f"sqale2_{qid}",
        "question_id": qid,
        "schema_id": schema_id,
        "source": SOURCE_TAG,
        "difficulty": difficulty,
        "phrasing_style": style,
        "num_relevant_tables": int(num_rel),
        "ddl_table_count": int(kept_tables),
        "ddl": pruned_ddl,
        "question": question,
        "gold_sql": sql,
        "answer": sql,
        "system_prompt": SYSTEM_PROMPT_SINGLE,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
            {"role": "user", "content": user_content},
        ],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
    }
    return record, None


def _load_local_jsonl_or_json(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
        if isinstance(obj, dict):
            for k in ("rows", "data", "items"):
                if isinstance(obj.get(k), list):
                    return [r for r in obj[k] if isinstance(r, dict)]
            return [obj]
        return []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _has_parquet_stack() -> bool:
    try:
        import huggingface_hub  # noqa: F401
        import pyarrow.parquet  # noqa: F401

        return True
    except ImportError:
        return False


def _load_via_parquet(
    split: str,
    target_difficulties: Set[str],
    min_tables: int,
    max_examples: int,
    seed: int,
    cache_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Fast column-projected parquet loader (skips multi-GB `schema_content` column)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    q_files = [
        f
        for f in api.list_repo_files(QUERIES_DATASET, repo_type="dataset")
        if f.startswith(f"data/{split}-") and f.endswith(".parquet")
    ]
    if not q_files:
        raise RuntimeError(f"No parquet files found for {QUERIES_DATASET} split={split}")

    candidates: List[Dict[str, Any]] = []
    needed_schema_ids: Set[str] = set()
    dl_kwargs: Dict[str, Any] = {"repo_type": "dataset"}
    if cache_dir is not None:
        dl_kwargs["cache_dir"] = str(cache_dir)

    for rel_path in sorted(q_files):
        local_pq = hf_hub_download(repo_id=QUERIES_DATASET, filename=rel_path, **dl_kwargs)
        table = pq.read_table(
            local_pq,
            columns=[
                "question_id",
                "schema_id",
                "sql",
                "difficulty",
                "questions",
                "relevant_tables",
                "number_of_relevant_tables",
            ],
        )
        for row in table.to_pylist():
            diff = str(row.get("difficulty") or "").strip().lower()
            n_tbl = int(row.get("number_of_relevant_tables") or 0)
            if diff in target_difficulties and n_tbl >= min_tables:
                candidates.append(row)

    rng = random.Random(seed)
    rng.shuffle(candidates)
    shortlist = candidates[: max(max_examples * 3, max_examples + 500)]
    needed_schema_ids = {str(r["schema_id"]) for r in shortlist if r.get("schema_id")}

    s_files = [
        f
        for f in api.list_repo_files(SCHEMAS_DATASET, repo_type="dataset")
        if f.startswith(f"data/{split}-") and f.endswith(".parquet")
    ]
    schema_map: Dict[str, str] = {}
    for rel_path in sorted(s_files):
        if len(schema_map) >= len(needed_schema_ids):
            break
        local_pq = hf_hub_download(repo_id=SCHEMAS_DATASET, filename=rel_path, **dl_kwargs)
        table = pq.read_table(local_pq, columns=["schema_id", "full_schema"])
        for row in table.to_pylist():
            sid = str(row.get("schema_id") or "")
            if sid in needed_schema_ids and sid not in schema_map:
                schema_map[sid] = str(row.get("full_schema") or "")

    return shortlist, schema_map


def _get_split_row_count(dataset: str, split: str) -> int:
    url = f"{DATASETS_SERVER_BASE}/size?dataset={urllib.parse.quote(dataset, safe='')}"
    data = _http_get_json(url)
    for sp in data.get("size", {}).get("splits", []):
        if sp.get("split") == split:
            return int(sp["num_rows"])
    raise RuntimeError(f"Split {split!r} not found in {dataset}")


def _fetch_rows_page(dataset: str, split: str, offset: int, length: int) -> List[Dict[str, Any]]:
    url = (
        f"{DATASETS_SERVER_BASE}/rows?"
        f"dataset={urllib.parse.quote(dataset, safe='')}"
        f"&config=default&split={urllib.parse.quote(split, safe='')}"
        f"&offset={offset}&length={length}"
    )
    data = _http_get_json(url)
    out: List[Dict[str, Any]] = []
    for item in data.get("rows", []):
        row = item.get("row")
        truncated = set(item.get("truncated_cells") or [])
        if isinstance(row, dict):
            row["_truncated_cells"] = truncated
            out.append(row)
    return out


def _load_via_datasets_server(
    split: str,
    target_difficulties: Set[str],
    min_tables: int,
    max_examples: int,
    seed: int,
    max_workers: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Pure-stdlib loader via Hugging Face Datasets Server `/rows` API."""
    rng = random.Random(seed)
    num_schemas = _get_split_row_count(SCHEMAS_DATASET, split)
    num_queries = _get_split_row_count(QUERIES_DATASET, split)

    schema_page_size = 20
    target_schemas = min(num_schemas, max(400, int(max_examples * 0.65)))
    schema_offsets = list(range(0, num_schemas, schema_page_size))
    rng.shuffle(schema_offsets)
    chosen_schema_offsets = schema_offsets[: max(1, (target_schemas + schema_page_size - 1) // schema_page_size)]

    schema_map: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_fetch_rows_page, SCHEMAS_DATASET, split, off, schema_page_size)
            for off in chosen_schema_offsets
        ]
        for fut in concurrent.futures.as_completed(futs):
            for row in fut.result():
                truncated = row.get("_truncated_cells") or set()
                if "full_schema" in truncated:
                    continue
                sid = str(row.get("schema_id") or "").strip()
                fs = str(row.get("full_schema") or "").strip()
                if sid and fs:
                    schema_map[sid] = fs

    if not schema_map:
        raise RuntimeError("Failed to fetch any non-truncated schemas from SQaLe-2 via datasets-server.")

    query_page_size = 100
    query_offsets = list(range(0, num_queries, query_page_size))
    rng.shuffle(query_offsets)

    matched_queries: List[Dict[str, Any]] = []
    batch_size = max_workers * 4
    cursor = 0
    target_matched = int(max_examples * 1.35) + 50

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        while cursor < len(query_offsets) and len(matched_queries) < target_matched:
            wave = query_offsets[cursor : cursor + batch_size]
            cursor += batch_size
            futs = [
                pool.submit(_fetch_rows_page, QUERIES_DATASET, split, off, query_page_size)
                for off in wave
            ]
            for fut in concurrent.futures.as_completed(futs):
                for row in fut.result():
                    sid = str(row.get("schema_id") or "").strip()
                    if sid not in schema_map:
                        continue
                    diff = str(row.get("difficulty") or "").strip().lower()
                    n_tbl = int(row.get("number_of_relevant_tables") or 0)
                    if diff in target_difficulties and n_tbl >= min_tables:
                        row.pop("_truncated_cells", None)
                        matched_queries.append(row)

    matched_queries.sort(key=lambda r: str(r.get("question_id") or ""))
    rng.shuffle(matched_queries)
    return matched_queries, schema_map


def _effective_relevant_table_count(row: Dict[str, Any]) -> int:
    raw_n = row.get("number_of_relevant_tables")
    if raw_n is not None:
        return int(raw_n)
    rel = parse_relevant_tables(row.get("relevant_tables"))
    if rel:
        return len(rel)
    return len(extract_sql_tables(str(row.get("sql") or "")))


def curate_sqale2(
    *,
    max_examples: int = 2000,
    seed: int = 42,
    split: str = "train",
    difficulties: Sequence[str] = DEFAULT_DIFFICULTIES,
    min_tables: int = 2,
    max_ddl_tables: int = 12,
    max_distractors: int = 4,
    max_ddl_chars: int = 14000,
    verify_sqlite: bool = False,
    local_queries: Optional[Path] = None,
    local_schemas: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    max_workers: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch, join, filter, and format SQaLe-2 examples."""
    if (local_queries is None) != (local_schemas is None):
        raise ValueError("Both --local-queries and --local-schemas must be provided together.")

    target_diffs = {d.strip().lower() for d in difficulties if d.strip()}
    rng = random.Random(seed)

    if local_queries is not None and local_schemas is not None:
        backend = "local"
        raw_queries = _load_local_jsonl_or_json(local_queries)
        raw_schemas = _load_local_jsonl_or_json(local_schemas)
        schema_map = {
            str(r["schema_id"]).strip(): str(r.get("full_schema") or r.get("ddl") or "")
            for r in raw_schemas
            if r.get("schema_id")
        }
        candidates = [
            r
            for r in raw_queries
            if str(r.get("difficulty") or "").strip().lower() in target_diffs
            and _effective_relevant_table_count(r) >= min_tables
            and str(r.get("schema_id") or "").strip() in schema_map
        ]
        candidates.sort(key=lambda r: str(r.get("question_id") or ""))
        rng.shuffle(candidates)
    elif _has_parquet_stack():
        backend = "pyarrow_parquet"
        candidates, schema_map = _load_via_parquet(
            split=split,
            target_difficulties=target_diffs,
            min_tables=min_tables,
            max_examples=max_examples,
            seed=seed,
            cache_dir=cache_dir,
        )
    else:
        backend = "hf_datasets_server"
        candidates, schema_map = _load_via_datasets_server(
            split=split,
            target_difficulties=target_diffs,
            min_tables=min_tables,
            max_examples=max_examples,
            seed=seed,
            max_workers=max_workers,
        )

    curated: List[Dict[str, Any]] = []
    seen_qids: Set[str] = set()
    skip_reasons: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    unique_schemas: Set[str] = set()

    for row in candidates:
        if len(curated) >= max_examples:
            break
        qid = str(row.get("question_id") or "").strip()
        if qid and qid in seen_qids:
            skip_reasons["duplicate_qid"] += 1
            continue
        sid = str(row.get("schema_id") or "").strip()
        full_schema = schema_map.get(sid)
        if not full_schema:
            skip_reasons["missing_schema"] += 1
            continue

        record, skip = format_sqale2_record(
            row,
            full_schema,
            cycle_index=len(curated),
            max_ddl_tables=max_ddl_tables,
            max_distractors=max_distractors,
            max_ddl_chars=max_ddl_chars,
            verify_sqlite=verify_sqlite,
            rng=rng,
        )
        if record is None:
            skip_reasons[skip or "unknown"] += 1
            continue

        if qid:
            seen_qids.add(qid)
        curated.append(record)
        style_counts[record["phrasing_style"]] += 1
        difficulty_counts[record["difficulty"]] += 1
        unique_schemas.add(sid)

    summary = {
        "source": SOURCE_TAG,
        "backend": backend,
        "split": split,
        "seed": seed,
        "requested_max_examples": max_examples,
        "curated_count": len(curated),
        "unique_schemas": len(unique_schemas),
        "candidates_scanned": len(candidates),
        "phrasing_style_counts": dict(sorted(style_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "skip_reasons": dict(sorted(skip_reasons.items())),
    }
    return curated, summary


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Curate hard/extra_hard multi-table SQLite examples from trl-lab/SQaLe-2."
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=2000,
        help="Maximum curated examples to write (default: 2000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Volumes/Dev/post-training-mistral/data_v1/sqale2_train.jsonl"),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional summary JSON output path (default: <out>.summary.json).",
    )
    parser.add_argument("--split", type=str, default="train", help="SQaLe-2 split (default: train).")
    parser.add_argument(
        "--difficulties",
        type=str,
        default="hard,extra_hard",
        help="Comma-separated allowed difficulty values (default: hard,extra_hard).",
    )
    parser.add_argument(
        "--min-tables",
        type=int,
        default=2,
        help="Minimum number_of_relevant_tables required (default: 2).",
    )
    parser.add_argument(
        "--max-ddl-tables",
        type=int,
        default=12,
        help="Maximum CREATE TABLE statements kept per prompt DDL (default: 12).",
    )
    parser.add_argument(
        "--max-distractors",
        type=int,
        default=4,
        help="Maximum distractor tables added alongside relevant tables (default: 4).",
    )
    parser.add_argument(
        "--max-ddl-chars",
        type=int,
        default=14000,
        help="Skip examples whose pruned DDL exceeds this character budget (default: 14000).",
    )
    parser.add_argument(
        "--verify-sqlite",
        action="store_true",
        help="Also verify DDL + EXPLAIN QUERY PLAN compiles cleanly in local SQLite.",
    )
    parser.add_argument(
        "--local-queries",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file of SQaLe-2 queries (offline mode).",
    )
    parser.add_argument(
        "--local-schemas",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file of SQaLe-2 schemas (offline mode).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional Hugging Face cache directory for parquet mode.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Concurrent worker threads for HF datasets-server mode (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    diffs = [d.strip() for d in args.difficulties.split(",") if d.strip()]
    records, summary = curate_sqale2(
        max_examples=args.max_examples,
        seed=args.seed,
        split=args.split,
        difficulties=diffs,
        min_tables=args.min_tables,
        max_ddl_tables=args.max_ddl_tables,
        max_distractors=args.max_distractors,
        max_ddl_chars=args.max_ddl_chars,
        verify_sqlite=args.verify_sqlite,
        local_queries=args.local_queries,
        local_schemas=args.local_schemas,
        cache_dir=args.cache_dir,
        max_workers=args.max_workers,
    )
    write_jsonl(args.out, records)
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Curated {summary['curated_count']} SQaLe-2 examples "
        f"(backend={summary['backend']}, schemas={summary['unique_schemas']}, "
        f"styles={summary['phrasing_style_counts']}) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
