"""Extract a Python answer and grade it against an item's hidden tests in a fresh, resource-limited subprocess.

`run_tests` runs model code only inside the network-blocked, secret-free Modal container of `modal_python.py`;
on a workstation it runs only gold code. Stdlib only, so the container needs this one file.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from typing import Any

FAILURE_CATEGORIES = ("no_code", "syntax_error", "exception", "wrong_output", "timeout")
DEFAULT_TIMEOUT_S = 6.0
MEMORY_LIMIT_BYTES = 512 * 1024 * 1024
MAX_DETAIL_CHARS = 160
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_PYTHON_TAGS = ("", "python", "py", "python3")

# Runs in the child: sets limits, defines the code, runs every test, prints one tagged JSON line per event.
_RUNNER = r"""
import copy, io, json, resource, sys
p = json.loads(sys.stdin.read())
out = sys.stdout
sys.stdin = io.StringIO("")


class _Sink(io.TextIOBase):
    def write(self, s):
        return len(s)


sys.stdout = sys.stderr = _Sink()
cpu = int(p["cpu_s"])
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
if sys.platform.startswith("linux"):
    resource.setrlimit(resource.RLIMIT_AS, (p["memory_bytes"], p["memory_bytes"]))


def emit(rec):
    out.write(p["nonce"] + json.dumps(rec) + "\n")
    out.flush()


def plain(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, dict) and all(isinstance(k, str) for k in v):
        return {k: plain(x) for k, x in v.items()}
    raise TypeError("not JSON data")


def error(e):
    return {"type": type(e).__name__, "mro": [c.__name__ for c in type(e).__mro__], "msg": str(e)[:300]}


ns = {"__name__": "__solution__"}
try:
    exec(compile(p["code"], "<solution>", "exec"), ns)
except SyntaxError as e:
    emit({"stage": "compile", **error(e), "line": e.lineno})
    raise SystemExit(0)
except BaseException as e:
    emit({"stage": "load", **error(e)})
    raise SystemExit(0)
fn = ns.get(p["entry"])
if not callable(fn):
    emit({"stage": "load", "type": "NameError", "mro": [], "msg": "no function named " + p["entry"]})
    raise SystemExit(0)
for i, test in enumerate(p["tests"]):
    try:
        got = fn(*copy.deepcopy(test["args"]))
    except BaseException as e:
        emit({"stage": "test", "i": i, "ok": False, **error(e)})
        continue
    try:
        emit({"stage": "test", "i": i, "ok": True, "got": plain(got)})
    except (TypeError, ValueError):
        emit({"stage": "test", "i": i, "ok": True, "repr": repr(got)[:300]})
emit({"stage": "done"})
"""


def extract_code(completion: str, entry: str | None = None) -> str | None:
    """The last ```python (or untagged) block, preferring the last one that defines `entry`; None if none."""
    blocks = [body for tag, body in _FENCE_RE.findall(completion or "") if tag.lower() in _PYTHON_TAGS]
    blocks = [b for b in blocks if b.strip()]
    if not blocks:
        return None
    if entry:
        defining = [b for b in blocks if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", b, re.MULTILINE)]
        if defining:
            return defining[-1]
    return blocks[-1]


def _clip(text: str, limit: int = MAX_DETAIL_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _same(got: Any, expected: Any) -> bool:
    if isinstance(got, bool) or isinstance(expected, bool):
        return type(got) is type(expected) and got == expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-6)
    if isinstance(expected, list):
        return isinstance(got, list) and len(got) == len(expected) and all(map(_same, got, expected))
    if isinstance(expected, dict):
        return isinstance(got, dict) and got.keys() == expected.keys() and all(_same(got[k], v) for k, v in expected.items())
    return type(got) is type(expected) and got == expected


def _call(item: dict[str, Any], test: dict[str, Any]) -> str:
    return _clip(f"{item['entry_point']}({', '.join(repr(a) for a in test['args'])})")


def _want(test: dict[str, Any]) -> str:
    return f"raises {test['raises']}" if "raises" in test else _clip(repr(test["expected"]))


def _grade(test: dict[str, Any], rec: dict[str, Any]) -> tuple[bool, str | None, str | None]:
    """(passed, got, error) for one test record from the child."""
    if not rec["ok"]:
        err = _clip(f"{rec['type']}: {rec['msg']}")
        return "raises" in test and test["raises"] in rec["mro"], None, err
    got = _clip(repr(rec["got"])) if "got" in rec else _clip(rec["repr"])
    if "raises" in test:
        return False, got, None
    return "got" in rec and _same(rec["got"], test["expected"]), got, None


def _result(n_tests: int, n_passed: int, category: str | None, failure: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "passed_all": category is None,
        "n_passed": n_passed,
        "n_tests": n_tests,
        "category": category,
        "first_failure": failure,
    }


def _run_child(payload: str, timeout_s: float) -> tuple[str, bool, int | None]:
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _RUNNER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=cwd,
            env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(payload.encode(), timeout=timeout_s)
            return out.decode("utf-8", "replace"), False, proc.returncode
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
            return out.decode("utf-8", "replace"), True, None


def run_tests(item: dict[str, Any], code: str | None, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """Grade `code` on `item["tests"]`: pass flag, counts, the first failing test and a failure category."""
    tests = item["tests"]
    n = len(tests)
    if code is None or not code.strip():
        return _result(n, 0, "no_code", None)
    nonce = secrets.token_hex(8)
    payload = json.dumps(
        {
            "code": code,
            "entry": item["entry_point"],
            "tests": tests,
            "nonce": nonce,
            "cpu_s": math.ceil(timeout_s) + 1,
            "memory_bytes": MEMORY_LIMIT_BYTES,
        }
    )
    stdout, timed_out, returncode = _run_child(payload, timeout_s)
    records = []
    for line in stdout.splitlines():
        if line.startswith(nonce):
            try:
                records.append(json.loads(line[len(nonce) :]))
            except json.JSONDecodeError:
                continue
    if records and records[0]["stage"] in ("compile", "load"):
        rec = records[0]
        detail = f"{rec['type']}: {rec['msg']}" + (f" (line {rec['line']})" if rec.get("line") else "")
        category = "syntax_error" if rec["stage"] == "compile" else "exception"
        return _result(n, 0, category, {"stage": rec["stage"], "error": _clip(detail)})
    by_index = {rec["i"]: rec for rec in records if rec["stage"] == "test"}
    n_passed, category, failure = 0, None, None
    for i, test in enumerate(tests):
        rec = by_index.get(i)
        if rec is None:
            ok, got = False, None
            if timed_out:
                error, kind = f"timed out after {timeout_s:g} s", "timeout"
            else:
                error, kind = f"process ended with code {returncode} before finishing this test", "exception"
        else:
            ok, got, error = _grade(test, rec)
            kind = "exception" if error else "wrong_output"
        if ok:
            n_passed += 1
        elif category is None:
            category = kind
            failure = {
                "stage": "test",
                "index": i,
                "call": _call(item, test),
                "expected": _want(test),
                "got": got,
                "error": error,
            }
    return _result(n, n_passed, category, failure)
