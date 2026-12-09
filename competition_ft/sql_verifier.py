"""Deterministic, read-only SQLite Dual-DB verification engine.

Uses only the Python standard library so it runs unmodified inside Halo's Docker image.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re
import sqlite3
import time
from typing import Any


@dataclass
class ExecResult:
    ok: bool
    columns: list[str]
    rows: list[tuple]
    error_type: str | None  # None | "syntax_error" | "schema_error" | "timeout" | "non_readonly" | "runtime_error"
    error_message: str | None
    elapsed_ms: float


@dataclass
class DualDBGrade:
    dual_exact: bool
    primary_exact: bool
    shadow_exact: bool
    primary_exec_ok: bool
    shadow_exec_ok: bool
    format_valid: bool
    column_count_match: bool
    error_category: str  # "exact_match" | "format_missing" | "non_readonly" | "syntax_error" | "schema_error" | "timeout" | "runtime_error" | "wrong_columns" | "primary_only_overfit" | "empty_result" | "value_mismatch"
    reward: float        # 1.0 if dual_exact, 0.15 if primary_exec_ok and shadow_exec_ok and column_count_match, 0.0 otherwise
    details: str


_FINAL_SQL_RE = re.compile(r"<final_sql>(.*?)</final_sql>", re.IGNORECASE | re.DOTALL)
_PROBE_SQL_RE = re.compile(r"<probe_sql>(.*?)</probe_sql>", re.IGNORECASE | re.DOTALL)
_ANY_SQL_TAG_RE = re.compile(r"</?(?:final_sql|probe_sql)\b", re.IGNORECASE)
_FENCED_SQL_RE = re.compile(
    r"```(?:sql|sqlite3?)(?:[ \t]*\r?\n|[ \t]+)(.*?)```",
    re.IGNORECASE | re.DOTALL,
)
_INNER_FENCE_RE = re.compile(
    r"^```(?:(?:sql|sqlite3?)\b[ \t]*)?\r?\n?(.*?)\r?\n?```$",
    re.IGNORECASE | re.DOTALL,
)

_ALLOWED_START_KEYWORDS = frozenset({"SELECT", "WITH"})
_FORBIDDEN_WITH_TARGETS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "REPLACE",
        "DROP",
        "ALTER",
        "CREATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "EXPLAIN",
        "ANALYZE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "VALUES",
    }
)

_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    action
    for name in ("SQLITE_SELECT", "SQLITE_READ", "SQLITE_FUNCTION", "SQLITE_RECURSIVE")
    if (action := getattr(sqlite3, name, None)) is not None
)

_SCHEMA_ERROR_MARKERS = (
    "no such table",
    "no such column",
    "ambiguous column",
    "no such view",
    "no such index",
    "no tables specified",
    "has no column named",
)

_SYNTAX_ERROR_MARKERS = (
    "syntax error",
    "incomplete input",
    "unrecognized token",
    "unterminated",
)

_PROGRESS_CHECK_INTERVAL = 5000


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _INNER_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def extract_final_sql(text: str) -> str | None:
    """Extract the final SQL query from model output.

    Prefers the last `<final_sql>...</final_sql>` block. Falls back to the last
    fenced ```sql ... ``` block only when neither `<final_sql>` nor `<probe_sql>`
    tags are present.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    final_matches = _FINAL_SQL_RE.findall(text)
    if final_matches:
        sql = _strip_code_fence(final_matches[-1])
        return sql if sql else None

    if _ANY_SQL_TAG_RE.search(text):
        return None

    fenced_matches = _FENCED_SQL_RE.findall(text)
    if fenced_matches:
        sql = fenced_matches[-1].strip()
        return sql if sql else None

    return None


def extract_probe_sql(text: str) -> str | None:
    """Extract the last `<probe_sql>...</probe_sql>` query if `<final_sql>` is absent."""
    if not isinstance(text, str) or not text.strip():
        return None

    if _FINAL_SQL_RE.search(text):
        return None

    probe_matches = _PROBE_SQL_RE.findall(text)
    if not probe_matches:
        return None

    sql = _strip_code_fence(probe_matches[-1])
    return sql if sql else None


def _scan_sql_tokens(sql: str) -> list[tuple[str, str]]:
    """Lex SQL into coarse tokens while skipping whitespace and SQL comments."""
    tokens: list[tuple[str, str]] = []
    n = len(sql)
    i = 0

    while i < n:
        ch = sql[i]

        if ch.isspace():
            i += 1
            continue

        # Single-line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline = sql.find("\n", i + 2)
            i = n if newline == -1 else newline + 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        # Quoted string literal or identifier: '...', "...", `...`
        if ch in ("'", '"', "`"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            kind = "STRING" if quote == "'" else "IDENT"
            tokens.append((kind, sql[start:i]))
            continue

        # Bracket-quoted identifier: [...]
        if ch == "[":
            end = sql.find("]", i + 1)
            if end == -1:
                tokens.append(("IDENT", sql[i:]))
                i = n
            else:
                tokens.append(("IDENT", sql[i : end + 1]))
                i = end + 1
            continue

        if ch == ";":
            tokens.append(("SEMI", ";"))
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == ",":
            tokens.append(("COMMA", ","))
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (sql[i].isalnum() or sql[i] in ("_", "$")):
                i += 1
            tokens.append(("WORD", sql[start:i]))
            continue

        tokens.append(("OTHER", ch))
        i += 1

    return tokens


def is_single_readonly_statement(sql: str) -> tuple[bool, str | None]:
    """Validate that `sql` is a single read-only SELECT or WITH ... SELECT statement."""
    if not isinstance(sql, str) or not sql.strip():
        return False, "empty SQL statement"

    tokens = _scan_sql_tokens(sql)
    if not tokens:
        return False, "empty SQL statement"

    # Allow at most one trailing semicolon.
    if tokens[-1][0] == "SEMI":
        tokens.pop()

    if not tokens:
        return False, "empty SQL statement"

    if any(kind == "SEMI" for kind, _ in tokens):
        return False, "multiple SQL statements are not allowed"

    first_kind, first_val = tokens[0]
    first_kw = first_val.upper()
    if first_kind != "WORD" or first_kw not in _ALLOWED_START_KEYWORDS:
        return False, f"statement must start with SELECT or WITH, got {first_val!r}"

    # For CTEs (WITH ...), ensure the main statement after the CTE list is not DML/DDL.
    if first_kw == "WITH":
        depth = 0
        for idx in range(1, len(tokens)):
            kind, _ = tokens[idx]
            if kind == "LPAREN":
                depth += 1
            elif kind == "RPAREN":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and idx + 1 < len(tokens):
                        next_kind, next_val = tokens[idx + 1]
                        next_kw = next_val.upper()
                        if next_kind == "COMMA" or (next_kind == "WORD" and next_kw == "AS"):
                            continue
                        if next_kind == "WORD" and next_kw in _FORBIDDEN_WITH_TARGETS:
                            return False, f"WITH statement cannot execute {next_kw}"
                        break

    return True, None


def _classify_sqlite_error(exc: Exception, timed_out: bool, auth_denied: bool) -> str:
    if timed_out:
        return "timeout"
    if auth_denied:
        return "non_readonly"

    msg = str(exc).lower()
    if "not authorized" in msg or "attempt to write a readonly database" in msg:
        return "non_readonly"
    if "interrupted" in msg:
        return "timeout"
    if any(marker in msg for marker in _SCHEMA_ERROR_MARKERS):
        return "schema_error"
    if any(marker in msg for marker in _SYNTAX_ERROR_MARKERS):
        return "syntax_error"
    return "runtime_error"


def execute_readonly_sql(
    ddl: str,
    inserts_sql: str,
    query: str,
    timeout_ms: int = 1000,
    max_rows: int = 500,
) -> ExecResult:
    """Execute a single read-only SQL query against an in-memory SQLite DB."""
    t_start = time.monotonic()

    ro_ok, ro_reason = is_single_readonly_statement(query)
    if not ro_ok:
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        return ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type="non_readonly",
            error_message=ro_reason,
            elapsed_ms=elapsed_ms,
        )

    conn: sqlite3.Connection | None = None
    timed_out = False
    auth_denied = False
    denied_action: int | None = None

    try:
        conn = sqlite3.connect(":memory:")
        if ddl and ddl.strip():
            conn.executescript(ddl)
        if inserts_sql and inserts_sql.strip():
            conn.executescript(inserts_sql)

        conn.execute("PRAGMA query_only = ON")

        def _authorizer(
            action: int,
            arg1: str | None,
            arg2: str | None,
            dbname: str | None,
            source: str | None,
        ) -> int:
            nonlocal auth_denied, denied_action
            if action not in _ALLOWED_AUTHORIZER_ACTIONS:
                auth_denied = True
                denied_action = action
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() == "load_extension":
                auth_denied = True
                denied_action = action
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(_authorizer)

        query_start = time.monotonic()
        deadline = query_start + max(timeout_ms, 0) / 1000.0

        def _progress_handler() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        conn.set_progress_handler(_progress_handler, _PROGRESS_CHECK_INTERVAL)

        cursor = conn.execute(query)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(max_rows) if max_rows > 0 else []
        elapsed_ms = (time.monotonic() - query_start) * 1000.0
        return ExecResult(
            ok=True,
            columns=columns,
            rows=rows,
            error_type=None,
            error_message=None,
            elapsed_ms=elapsed_ms,
        )
    except sqlite3.Error as exc:
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        error_type = _classify_sqlite_error(exc, timed_out=timed_out, auth_denied=auth_denied)
        error_msg = str(exc)
        if error_type == "timeout":
            error_msg = f"query exceeded timeout ({timeout_ms} ms)"
        elif error_type == "non_readonly" and denied_action is not None:
            error_msg = f"not authorized (sqlite action {denied_action}): {exc}"
        return ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type=error_type,
            error_message=error_msg,
            elapsed_ms=elapsed_ms,
        )
    finally:
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
                conn.set_authorizer(None)
            finally:
                conn.close()


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _cells_equal(pred_val: Any, gold_val: Any, float_tol: float) -> bool:
    if pred_val is None or gold_val is None:
        return pred_val is None and gold_val is None

    if _is_number(pred_val) and _is_number(gold_val):
        fa = float(pred_val)
        fb = float(gold_val)
        if math.isnan(fa) or math.isnan(fb):
            return math.isnan(fa) and math.isnan(fb)
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= float_tol * max(1.0, abs(fb))

    if isinstance(pred_val, str) and isinstance(gold_val, str):
        return pred_val.rstrip("\r\n") == gold_val.rstrip("\r\n")

    if isinstance(pred_val, (bytes, bytearray)) and isinstance(gold_val, (bytes, bytearray)):
        return bytes(pred_val) == bytes(gold_val)

    if isinstance(pred_val, bool) and isinstance(gold_val, bool):
        return pred_val is gold_val

    return type(pred_val) is type(gold_val) and pred_val == gold_val


def _rows_equal(pred_row: tuple, gold_row: tuple, float_tol: float) -> bool:
    if len(pred_row) != len(gold_row):
        return False
    return all(_cells_equal(a, b, float_tol) for a, b in zip(pred_row, gold_row))


def _exact_cell_key(val: Any) -> tuple:
    if val is None:
        return ("N",)
    if isinstance(val, bool):
        return ("B", val)
    if _is_number(val):
        fv = float(val)
        if math.isnan(fv):
            return ("F", "nan")
        if fv == 0.0:
            fv = 0.0
        return ("F", fv)
    if isinstance(val, str):
        return ("S", val.rstrip("\r\n"))
    if isinstance(val, (bytes, bytearray)):
        return ("Y", bytes(val))
    return ("O", type(val).__name__, repr(val))


def _bucket_cell_key(val: Any, decimals: int) -> tuple:
    if _is_number(val):
        fv = float(val)
        if math.isnan(fv):
            return ("F", "nan")
        if math.isinf(fv):
            return ("F", "inf" if fv > 0 else "-inf")
        rv = round(fv, decimals)
        if rv == 0.0:
            rv = 0.0
        return ("F", rv)
    return _exact_cell_key(val)


def _non_numeric_signature(row: tuple) -> tuple:
    return tuple(("NUM",) if _is_number(v) else _exact_cell_key(v) for v in row)


def _bipartite_perfect_match(pred_rows: list[tuple], gold_rows: list[tuple], float_tol: float) -> bool:
    """Exact bipartite matching (greedy seed + Kuhn's augmenting paths)."""
    n = len(pred_rows)
    if n != len(gold_rows):
        return False

    adj: list[list[int]] = []
    for p_row in pred_rows:
        neighbors = [j for j, g_row in enumerate(gold_rows) if _rows_equal(p_row, g_row, float_tol)]
        if not neighbors:
            return False
        adj.append(neighbors)

    match_g = [-1] * n
    unmatched_p: list[int] = []

    # Fast greedy pass before augmenting paths.
    for i in range(n):
        matched = False
        for j in adj[i]:
            if match_g[j] == -1:
                match_g[j] = i
                matched = True
                break
        if not matched:
            unmatched_p.append(i)

    def _augment(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_g[v] == -1 or _augment(match_g[v], visited):
                match_g[v] = u
                return True
        return False

    for u in unmatched_p:
        visited = [False] * n
        if not _augment(u, visited):
            return False

    return True


def _compare_unordered_partition(pred_rows: list[tuple], gold_rows: list[tuple], float_tol: float) -> bool:
    """Compare two equal-size row lists that share identical non-numeric columns."""
    if not pred_rows:
        return True

    num_cols = [idx for idx, val in enumerate(pred_rows[0]) if _is_number(val)]
    if not num_cols:
        # All non-numeric columns are identical by partition construction.
        return True

    # Single numeric column: monotonic tolerance intervals guarantee sorted pairing is exact.
    if len(num_cols) == 1 and 0.0 <= float_tol < 1.0:
        col = num_cols[0]
        pred_nans = sum(1 for r in pred_rows if math.isnan(float(r[col])))
        gold_nans = sum(1 for r in gold_rows if math.isnan(float(r[col])))
        if pred_nans != gold_nans:
            return False
        p_vals = sorted(float(r[col]) for r in pred_rows if not math.isnan(float(r[col])))
        g_vals = sorted(float(r[col]) for r in gold_rows if not math.isnan(float(r[col])))
        return all(_cells_equal(a, b, float_tol) for a, b in zip(p_vals, g_vals))

    # Multiple numeric columns: fast rounded-bucket check, then exact bipartite fallback.
    if float_tol > 0:
        decimals = max(0, int(math.floor(-math.log10(float_tol))))
        p_buckets: dict[tuple, list[tuple]] = defaultdict(list)
        g_buckets: dict[tuple, list[tuple]] = defaultdict(list)
        for r in pred_rows:
            p_buckets[tuple(_bucket_cell_key(v, decimals) for v in r)].append(r)
        for r in gold_rows:
            g_buckets[tuple(_bucket_cell_key(v, decimals) for v in r)].append(r)
        if p_buckets.keys() == g_buckets.keys() and all(
            len(p_buckets[k]) == len(g_buckets[k]) for k in p_buckets
        ):
            if all(
                _bipartite_perfect_match(p_buckets[k], g_buckets[k], float_tol)
                for k in p_buckets
            ):
                return True

    return _bipartite_perfect_match(pred_rows, gold_rows, float_tol)


def compare_results(
    pred: ExecResult,
    gold: ExecResult,
    order_sensitive: bool = False,
    float_tol: float = 1e-4,
) -> bool:
    """Compare predicted and gold query results canonically."""
    if not pred.ok or not gold.ok:
        return False
    if len(pred.columns) != len(gold.columns):
        return False
    if len(pred.rows) != len(gold.rows):
        return False
    if not pred.rows:
        return True

    if order_sensitive:
        return all(_rows_equal(pr, gr, float_tol) for pr, gr in zip(pred.rows, gold.rows))

    # Fast exact multiset check (handles 5 vs 5.0 and non-float tables in O(N)).
    pred_exact_counts = Counter(tuple(_exact_cell_key(v) for v in r) for r in pred.rows)
    gold_exact_counts = Counter(tuple(_exact_cell_key(v) for v in r) for r in gold.rows)
    if pred_exact_counts == gold_exact_counts:
        return True

    # Partition by exact non-numeric cell values + numeric column mask.
    pred_parts: dict[tuple, list[tuple]] = defaultdict(list)
    gold_parts: dict[tuple, list[tuple]] = defaultdict(list)
    for r in pred.rows:
        pred_parts[_non_numeric_signature(r)].append(r)
    for r in gold.rows:
        gold_parts[_non_numeric_signature(r)].append(r)

    if pred_parts.keys() != gold_parts.keys():
        return False

    for sig, p_rows in pred_parts.items():
        g_rows = gold_parts[sig]
        if len(p_rows) != len(g_rows):
            return False
        if not _compare_unordered_partition(p_rows, g_rows, float_tol):
            return False

    return True


def verify_dual_db(
    pred_text_or_sql: str,
    ddl: str,
    primary_sql: str,
    shadow_sql: str,
    gold_sql: str,
    order_sensitive: bool = False,
    raw_sql: bool = False,
) -> DualDBGrade:
    """Verify predicted SQL against primary and shadow SQLite databases."""
    if raw_sql:
        sql = pred_text_or_sql.strip() if isinstance(pred_text_or_sql, str) else ""
        sql = sql if sql else None
    else:
        sql = extract_final_sql(pred_text_or_sql)

    if sql is None:
        return DualDBGrade(
            dual_exact=False,
            primary_exact=False,
            shadow_exact=False,
            primary_exec_ok=False,
            shadow_exec_ok=False,
            format_valid=False,
            column_count_match=False,
            error_category="format_missing",
            reward=0.0,
            details="no final SQL extracted from output",
        )

    ro_ok, ro_reason = is_single_readonly_statement(sql)
    if not ro_ok:
        return DualDBGrade(
            dual_exact=False,
            primary_exact=False,
            shadow_exact=False,
            primary_exec_ok=False,
            shadow_exec_ok=False,
            format_valid=True,
            column_count_match=False,
            error_category="non_readonly",
            reward=0.0,
            details=ro_reason or "non-readonly SQL rejected",
        )

    pred_primary = execute_readonly_sql(ddl, primary_sql, sql)
    if pred_primary.ok or pred_primary.error_type == "runtime_error":
        pred_shadow = execute_readonly_sql(ddl, shadow_sql, sql)
    else:
        # Avoid re-running timeout / syntax / schema / authorizer failures on shadow DB.
        pred_shadow = ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type=pred_primary.error_type,
            error_message=pred_primary.error_message,
            elapsed_ms=0.0,
        )

    if not pred_primary.ok or not pred_shadow.ok:
        if pred_primary.error_type == "non_readonly" or pred_shadow.error_type == "non_readonly":
            cat = "non_readonly"
            msg = (
                pred_primary.error_message
                if pred_primary.error_type == "non_readonly"
                else pred_shadow.error_message
            )
        elif not pred_primary.ok:
            cat = pred_primary.error_type or "runtime_error"
            msg = f"primary DB {cat}: {pred_primary.error_message}"
        else:
            cat = pred_shadow.error_type or "runtime_error"
            msg = f"shadow DB {cat}: {pred_shadow.error_message}"
        return DualDBGrade(
            dual_exact=False,
            primary_exact=False,
            shadow_exact=False,
            primary_exec_ok=pred_primary.ok,
            shadow_exec_ok=pred_shadow.ok,
            format_valid=True,
            column_count_match=False,
            error_category=cat,
            reward=0.0,
            details=msg or cat,
        )

    gold_primary = execute_readonly_sql(ddl, primary_sql, gold_sql)
    gold_shadow = execute_readonly_sql(ddl, shadow_sql, gold_sql)
    if not gold_primary.ok or not gold_shadow.ok:
        err = gold_primary.error_message if not gold_primary.ok else gold_shadow.error_message
        return DualDBGrade(
            dual_exact=False,
            primary_exact=False,
            shadow_exact=False,
            primary_exec_ok=True,
            shadow_exec_ok=True,
            format_valid=True,
            column_count_match=False,
            error_category="runtime_error",
            reward=0.0,
            details=f"gold SQL failed: {err}",
        )

    column_count_match = (
        len(pred_primary.columns) == len(gold_primary.columns)
        and len(pred_shadow.columns) == len(gold_shadow.columns)
    )
    if not column_count_match:
        return DualDBGrade(
            dual_exact=False,
            primary_exact=False,
            shadow_exact=False,
            primary_exec_ok=True,
            shadow_exec_ok=True,
            format_valid=True,
            column_count_match=False,
            error_category="wrong_columns",
            reward=0.0,
            details=(
                f"column count mismatch: predicted {len(pred_primary.columns)}, "
                f"expected {len(gold_primary.columns)}"
            ),
        )

    primary_exact = compare_results(pred_primary, gold_primary, order_sensitive=order_sensitive)
    shadow_exact = compare_results(pred_shadow, gold_shadow, order_sensitive=order_sensitive)
    dual_exact = primary_exact and shadow_exact

    if dual_exact:
        return DualDBGrade(
            dual_exact=True,
            primary_exact=True,
            shadow_exact=True,
            primary_exec_ok=True,
            shadow_exec_ok=True,
            format_valid=True,
            column_count_match=True,
            error_category="exact_match",
            reward=1.0,
            details=f"dual exact match ({len(pred_primary.rows)} primary rows, {len(pred_shadow.rows)} shadow rows)",
        )

    if primary_exact and not shadow_exact:
        category = "primary_only_overfit"
        details = (
            f"matched primary ({len(pred_primary.rows)} rows) but failed shadow "
            f"(pred {len(pred_shadow.rows)} vs gold {len(gold_shadow.rows)} rows)"
        )
    elif len(pred_primary.rows) == 0 and len(gold_primary.rows) > 0:
        category = "empty_result"
        details = f"primary returned 0 rows (expected {len(gold_primary.rows)})"
    else:
        category = "value_mismatch"
        details = (
            f"result mismatch (primary {len(pred_primary.rows)}/{len(gold_primary.rows)} rows, "
            f"shadow {len(pred_shadow.rows)}/{len(gold_shadow.rows)} rows)"
        )

    return DualDBGrade(
        dual_exact=False,
        primary_exact=primary_exact,
        shadow_exact=shadow_exact,
        primary_exec_ok=True,
        shadow_exec_ok=True,
        format_valid=True,
        column_count_match=True,
        error_category=category,
        reward=0.15,
        details=details,
    )
