"""Out-of-distribution gate: score a vLLM-served model on mmlu_pro, ifbench, gpqa_diamond, aime25, livecodebench
(2025+ problems) and optional bfcl_v3. Writes `items_<task>.jsonl` (one line per item and seed, for paired tests) and
`ood_gate_summary.json` into --out_dir; prompts and request seeds match eval_recognized_benchmarks.py.
    python competition_ft/eval_ood_gate.py --base_url http://127.0.0.1:8000/v1 --out_dir out \
        --tasks gpqa_diamond,aime25 --sizes mmlu_pro=1000 --seeds 42 --temperature 0.2
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition_ft import eval_recognized_benchmarks as _rb  # noqa: E402
from competition_ft import eval_vllm as _vl  # noqa: E402

DEFAULT_TASKS = ("mmlu_pro", "ifbench", "gpqa_diamond", "aime25", "livecodebench")
ALL_TASKS = (*DEFAULT_TASKS, "bfcl_v3")
DEFAULT_SIZES = {"mmlu_pro": 1000, "ifbench": 300, "gpqa_diamond": 198, "aime25": 30, "livecodebench": 10**6, "bfcl_v3": 250}
DEFAULT_MAX_TOKENS = {"mmlu_pro": 2048, "ifbench": 2048, "gpqa_diamond": 4096, "aime25": 8192, "livecodebench": 6144, "bfcl_v3": 512}
GPQA_DATASET, AIME_DATASET, LCB_DATASET = "Idavidrein/gpqa", "yentinglin/aime_2025", "livecodebench/code_generation_lite"
BFCL_DATASET = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_SPLITS = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
AIME_FILE = "data/train-00000-of-00001-243207c6c994e1bd.parquet"  # config "default", 30 rows
LCB_FILE = "test6.jsonl"  # Jan-Apr 2025 problems; the date filter below enforces the window

AIME_SYSTEM_PROMPT = (
    "You are a careful mathematician. Reason step by step, then give the final answer, "
    "an integer from 0 to 999, as \\boxed{N} on the last line."
)
LCB_SYSTEM_PROMPT = (
    "You are an expert competitive programmer. Reason briefly, then give one complete "
    "Python 3 solution in a single ```python code block."
)

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def _subset(rows: List[Dict[str, Any]], n: int, seed: int = 0) -> List[Dict[str, Any]]:
    rows = sorted(rows, key=lambda r: r["id"])
    return rows if n >= len(rows) else sorted(random.Random(seed).sample(rows, n), key=lambda r: r["id"])


def _hf_parquet_rows(repo: str, filename: str) -> List[Dict[str, Any]]:
    """Read one parquet file of an HF dataset repo; hf_hub_download caches it under HF_HOME.

    The datasets-server rows API returns HTTP 429 after a few hundred page requests.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo, filename, repo_type="dataset")).to_pylist()


def load_mmlu_pro(n: int, subset_seed: int, **_: Any) -> List[Dict[str, Any]]:
    raw = _hf_parquet_rows(_rb.MMLU_PRO_DATASET, "data/test-00000-of-00001.parquet")
    return _rb.stratified_sample_mmlu_pro(raw, sample_size=n, seed=subset_seed)


def load_ifbench(n: int, eval_cache_dir: Path, **_: Any) -> List[Dict[str, Any]]:
    return _subset(_rb.load_benchmark_rows("ifbench", cache_dir=eval_cache_dir), n)


def build_gpqa_rows(csv_rows: Sequence[Dict[str, str]], shuffle_seed: int) -> List[Dict[str, Any]]:
    """Shuffle the 4 options per item with a seed derived from (shuffle_seed, Record ID)."""
    out = []
    for r in csv_rows:
        opts = [r["Correct Answer"]] + [r[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
        order = [0, 1, 2, 3]
        random.Random(f"gpqa:{shuffle_seed}:{r['Record ID']}").shuffle(order)
        out.append(
            {
                "id": f"gpqa_{r['Record ID']}",
                "category": str(r.get("High-level domain") or "science").lower(),
                "question": r["Question"].strip(),
                "options": [opts[i].strip() for i in order],
                "answer": chr(ord("A") + order.index(0)),
            }
        )
    return out


def load_gpqa(n: int, shuffle_seed: int, **_: Any) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(GPQA_DATASET, "gpqa_diamond.csv", repo_type="dataset")
    except Exception as exc:  # gated dataset: the HF token must have accepted the terms
        raise RuntimeError(f"cannot download {GPQA_DATASET} (gated; token needs access): {type(exc).__name__}")
    with open(path, encoding="utf-8", newline="") as fh:
        return _subset(build_gpqa_rows(list(csv.DictReader(fh)), shuffle_seed), n)


def load_aime25(n: int, **_: Any) -> List[Dict[str, Any]]:
    raw = _hf_parquet_rows(AIME_DATASET, AIME_FILE)
    rows = [{"id": f"aime25_{int(r['id']):02d}", "question": r["problem"], "answer": int(str(r["answer"]).strip())} for r in raw]
    return _subset(rows, n)


class _StrOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError("only plain strings are allowed in LiveCodeBench test blobs")


def decode_lcb_tests(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """Public tests are JSON; private tests are base64(zlib(pickle(JSON string)))."""
    import io

    tests = list(json.loads(row["public_test_cases"]))
    blob = row.get("private_test_cases") or ""
    if blob:
        try:
            tests += json.loads(blob)
        except ValueError:
            raw = zlib.decompress(base64.b64decode(blob))
            tests += json.loads(_StrOnlyUnpickler(io.BytesIO(raw)).load())
    return tests


def load_livecodebench(n: int, lcb_since: str, **_: Any) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(LCB_DATASET, LCB_FILE, repo_type="dataset")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["contest_date"][:10] < lcb_since:
                continue
            rows.append(
                {
                    "id": f"lcb_{r['question_id']}",
                    "question": r["question_content"],
                    "starter_code": r.get("starter_code") or "",
                    "func_name": (json.loads(r.get("metadata") or "{}") or {}).get("func_name"),
                    "contest_date": r["contest_date"][:10],
                    "difficulty": r.get("difficulty"),
                    "tests": decode_lcb_tests(r),
                }
            )
    return _subset(rows, n)


_BFCL_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array"}


def normalize_bfcl_schema(schema: Any) -> Any:
    """Convert BFCL Python-like parameter schema types to OpenAI JSON Schema."""
    if not isinstance(schema, dict):
        return schema
    out: Dict[str, Any] = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            if v == "any":
                continue
            out[k] = _BFCL_TYPE_MAP.get(v, v)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: normalize_bfcl_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            if isinstance(v, list):
                out[k] = [normalize_bfcl_schema(item) for item in v]
            else:
                out[k] = normalize_bfcl_schema(v)
        elif k == "additionalProperties" and isinstance(v, dict):
            out[k] = normalize_bfcl_schema(v)
        else:
            out[k] = v
    return out


_VALID_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_BAD_TOOL_NAME_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]")


def bfcl_tools_to_openai(functions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tools = []
    for fn in functions:
        params = normalize_bfcl_schema(fn.get("parameters") or {"type": "object", "properties": {}})
        tools.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": params,
            },
        })
    return tools


def sanitize_bfcl_tools(tools: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Sanitize OpenAI tool names to vLLM/Mistral's `^[a-zA-Z0-9_-]{1,64}$` constraint.

    Returns `(sanitized_tools, alias_to_orig)` without mutating `tools`.
    """
    used: Dict[str, str] = {}
    for t in tools:
        orig = (t.get("function") or {}).get("name", "")
        if orig and _VALID_TOOL_NAME_RE.fullmatch(orig) and orig not in used:
            used[orig] = orig

    sanitized: List[Dict[str, Any]] = []
    alias_to_orig: Dict[str, str] = {}
    orig_to_san: Dict[str, str] = {}
    for t in tools:
        fn = t.get("function") or {}
        orig = fn.get("name", "")
        if orig in orig_to_san:
            san = orig_to_san[orig]
        elif orig and _VALID_TOOL_NAME_RE.fullmatch(orig) and used.get(orig) == orig:
            san = orig
        else:
            base = _BAD_TOOL_NAME_CHARS_RE.sub("__", orig) or "tool"
            san = base[:64]
            idx = 1
            while san in used and used[san] != orig:
                suffix = f"_{idx}"
                san = f"{base[:64 - len(suffix)]}{suffix}"
                idx += 1
            used[san] = orig
        orig_to_san[orig] = san
        if san != orig:
            alias_to_orig[san] = orig
        sanitized.append({**t, "function": {**fn, "name": san}})
    return sanitized, alias_to_orig


def stratify_bfcl_rows(by_split: Dict[str, List[Dict[str, Any]]], n: int, seed: int = 0) -> List[Dict[str, Any]]:
    """Deterministically sample `n` rows evenly across BFCL splits (default 50/split for n=250)."""
    if n <= 0:
        return []
    ordered_splits = [s for s in BFCL_SPLITS if by_split.get(s)]
    sorted_by_split = {s: sorted(by_split[s], key=lambda r: r["id"]) for s in ordered_splits}
    total = sum(len(v) for v in sorted_by_split.values())
    if n >= total:
        return [r for s in ordered_splits for r in sorted_by_split[s]]

    alloc = {s: 0 for s in ordered_splits}
    remaining = n
    while remaining > 0:
        avail = [s for s in ordered_splits if alloc[s] < len(sorted_by_split[s])]
        if not avail:
            break
        step, rem = divmod(remaining, len(avail))
        progressed = 0
        for idx, s in enumerate(avail):
            want = step + (1 if idx < rem else 0)
            take = min(want, len(sorted_by_split[s]) - alloc[s])
            alloc[s] += take
            progressed += take
        remaining -= progressed

    out: List[Dict[str, Any]] = []
    for s in ordered_splits:
        pool = sorted_by_split[s]
        k = alloc[s]
        if k >= len(pool):
            out.extend(pool)
        elif k > 0:
            picked = random.Random(f"bfcl:{seed}:{s}").sample(pool, k)
            out.extend(sorted(picked, key=lambda r: r["id"]))
    return out


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_bfcl_v3(n: int, **_: Any) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    by_split: Dict[str, List[Dict[str, Any]]] = {}
    for split in BFCL_SPLITS:
        q_path = hf_hub_download(BFCL_DATASET, f"BFCL_v3_{split}.json", repo_type="dataset")
        q_rows = _read_jsonl(q_path)
        ans_by_id: Dict[str, List[Dict[str, Any]]] = {}
        if split != "irrelevance":
            a_path = hf_hub_download(BFCL_DATASET, f"possible_answer/BFCL_v3_{split}.json", repo_type="dataset")
            ans_by_id = {r["id"]: r["ground_truth"] for r in _read_jsonl(a_path)}
        by_split[split] = [
            {
                "id": r["id"],
                "split": split,
                "question": r["question"],
                "function": r["function"],
                "tools": bfcl_tools_to_openai(r["function"]),
                "ground_truth": ans_by_id.get(r["id"], []),
            }
            for r in q_rows
        ]
    return stratify_bfcl_rows(by_split, n=n, seed=0)


LOADERS = {
    "mmlu_pro": load_mmlu_pro,
    "ifbench": load_ifbench,
    "gpqa_diamond": load_gpqa,
    "aime25": load_aime25,
    "livecodebench": load_livecodebench,
    "bfcl_v3": load_bfcl_v3,
}

# ---------------------------------------------------------------------------
# Prompts, answer extraction, scoring
# ---------------------------------------------------------------------------


def build_messages(task: str, row: Dict[str, Any]) -> List[Dict[str, str]]:
    if task in ("mmlu_pro", "gpqa_diamond"):
        return _rb.build_mmlu_pro_messages(row)
    if task == "ifbench":
        return _rb.build_ifbench_messages(row)
    if task == "aime25":
        return [{"role": "system", "content": AIME_SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}]
    if task == "bfcl_v3":
        q = row["question"]
        msgs = q[0] if q and isinstance(q[0], list) else q
        return [{"role": m["role"], "content": m["content"]} for m in msgs]
    user = row["question"]
    if row["starter_code"]:
        user += f"\n\nUse this starter code:\n```python\n{row['starter_code']}\n```"
    else:
        user += "\n\nRead the input from stdin and write the answer to stdout."
    return [{"role": "system", "content": LCB_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_aime_answer(text: str) -> Optional[int]:
    """Last \\boxed{...} (brace-matched), else the last 'answer is N'; integer 0-999 or None."""
    cand = None
    idx = text.rfind("\\boxed{")
    if idx >= 0:
        depth, start = 1, idx + len("\\boxed{")
        for j in range(start, len(text)):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                cand = text[start:j]
                break
    if cand is None:
        m = re.findall(r"answer\s*(?:is|:)\s*\$?\s*(-?[\d,]+)", text, flags=re.IGNORECASE)
        cand = m[-1] if m else None
    if cand is None:
        return None
    cand = re.sub(r"\\text\{([^}]*)\}", r"\1", cand).replace("\\!", "").replace(",", "").replace("$", "").strip()
    return int(cand) if re.fullmatch(r"-?\d+", cand) else None


def extract_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", text, flags=re.DOTALL)
    return blocks[-1] if blocks else None


_SANDBOX_WRAPPER = (
    "import os,sys,resource\n"
    "t=int(sys.argv[1])\n"
    "resource.setrlimit(resource.RLIMIT_CPU,(t+1,t+1))\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE,(1<<20,1<<20))\n"
    "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
    "try: resource.setrlimit(resource.RLIMIT_AS,(2<<30,2<<30))\n"
    "except (ValueError,OSError): pass\n"
    "if os.geteuid()==0: os.setgid(65534); os.setuid(65534)\n"
    "os.execv(sys.executable,[sys.executable,'-I']+sys.argv[2:])\n"
)
_FUNC_HARNESS = (
    "import sys, json\n"
    "ns = {}\n"
    "exec(compile(open('sol.py').read(), 'sol.py', 'exec'), ns)\n"
    "args = [json.loads(l) for l in sys.stdin.read().splitlines() if l.strip()]\n"
    "print(json.dumps(getattr(ns['Solution'](), FUNC)(*args)))\n"
)
_FUNC_PREAMBLE = "from typing import *\nfrom collections import *\nimport math, heapq, bisect, itertools, functools, re, string\n"


def _tokens_equal(a: str, b: str) -> bool:
    ta, tb = a.split(), b.split()
    if ta == tb:
        return True
    if len(ta) != len(tb):
        return False
    try:
        return all(x == y or math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-6) for x, y in zip(ta, tb))
    except ValueError:
        return False


def run_lcb_tests(code: str, tests: Sequence[Dict[str, str]], func_name: Optional[str], timeout: int = 6) -> Tuple[bool, str]:
    """Run candidate code on every test in a throwaway dir with rlimits, empty env, and uid nobody (when root).

    Isolation is process-level only: the Modal container itself is the sandbox boundary.
    """
    with tempfile.TemporaryDirectory() as tmp:
        os.chmod(tmp, 0o755)
        target = "sol.py"
        Path(tmp, "sol.py").write_text((_FUNC_PREAMBLE if func_name else "") + code, encoding="utf-8")
        if func_name:
            Path(tmp, "run.py").write_text(_FUNC_HARNESS.replace("FUNC", repr(func_name)), encoding="utf-8")
            target = "run.py"
        for f in Path(tmp).iterdir():
            f.chmod(0o644)
        for i, t in enumerate(tests):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _SANDBOX_WRAPPER, str(timeout), target],
                    input=t["input"], capture_output=True, text=True, timeout=timeout + 2,
                    cwd=tmp, env={"PATH": "/usr/bin:/bin", "HOME": tmp},
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout@{i}"
            if proc.returncode == -24:  # SIGXCPU: CPU limit hit
                return False, f"timeout@{i}"
            if proc.returncode != 0:
                return False, f"runtime_error@{i}"
            out = proc.stdout[: 1 << 20]
            if func_name:
                try:
                    ok = json.loads(out) == json.loads(t["output"])
                except ValueError:
                    ok = False
            else:
                ok = _tokens_equal(out, t["output"])
            if not ok:
                return False, f"wrong_answer@{i}"
    return True, "pass"


def _coerce_tool_args(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _extract_json_tool_calls(obj: Any) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    items = obj if isinstance(obj, list) else [obj]
    if not items:
        return [] if isinstance(obj, list) else None
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            return None
        if "arguments" not in item and "parameters" not in item:
            return None
        raw_args = item["arguments"] if "arguments" in item else item["parameters"]
        args = _coerce_tool_args(raw_args)
        if args is None:
            return None
        calls.append((item["name"], args))
    return calls


def parse_bfcl_tool_calls(
    text: str, tool_calls: Optional[Sequence[Dict[str, Any]]] = None
) -> Tuple[Optional[List[Tuple[str, Dict[str, Any]]]], str]:
    """Parse OpenAI `tool_calls`, else Ministral `[TOOL_CALLS]` / JSON fallback on `content`."""
    if tool_calls:
        calls: List[Tuple[str, Dict[str, Any]]] = []
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                return None, "invalid_tool_call"
            args = _coerce_tool_args(fn.get("arguments"))
            if args is None:
                return None, "invalid_tool_args"
            calls.append((fn["name"], args))
        return calls, "tool_calls"

    s = (text or "").strip()
    if not s:
        return [], "no_calls"

    if "[TOOL_CALLS]" in s:
        rest = s[s.find("[TOOL_CALLS]"):]
        if "[ARGS]" in rest:
            decoder = json.JSONDecoder()
            parsed: List[Tuple[str, Dict[str, Any]]] = []
            pos = 0
            while pos < len(rest):
                while pos < len(rest) and rest[pos].isspace():
                    pos += 1
                if pos >= len(rest):
                    break
                if rest.startswith("[TOOL_CALLS]", pos):
                    pos += len("[TOOL_CALLS]")
                    while pos < len(rest) and rest[pos].isspace():
                        pos += 1
                m = re.match(r"([^\[\]\s]+)\s*\[ARGS\]\s*", rest[pos:])
                if not m:
                    if not parsed or "[ARGS]" in rest[pos:] or "[TOOL_CALLS]" in rest[pos:]:
                        return None, "parse_error"
                    break
                pos += m.end()
                try:
                    args, end_idx = decoder.raw_decode(rest, pos)
                except json.JSONDecodeError:
                    return None, "parse_error"
                if not isinstance(args, dict):
                    return None, "parse_error"
                parsed.append((m.group(1), args))
                pos = end_idx
            return (parsed, "tool_calls_tag") if parsed else (None, "parse_error")

        after = rest[len("[TOOL_CALLS]"):].strip()
        try:
            obj, _ = json.JSONDecoder().raw_decode(after)
        except json.JSONDecodeError:
            return None, "parse_error"
        calls = _extract_json_tool_calls(obj)
        return (calls, "tool_calls_tag_json") if calls is not None else (None, "parse_error")

    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", s, flags=re.DOTALL)
    cand = fence.group(1).strip() if fence else s
    if cand.startswith("{") or cand.startswith("["):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            return [], "no_calls"
        calls = _extract_json_tool_calls(obj)
        if calls is not None:
            return calls, "content_json"
    return [], "no_calls"


def _bfcl_value_matches(pred: Any, gold: Any) -> bool:
    if isinstance(gold, bool) or isinstance(pred, bool):
        return isinstance(gold, bool) and isinstance(pred, bool) and pred is gold
    if gold is None or pred is None:
        return pred is None and gold is None
    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        return float(pred) == float(gold) or math.isclose(float(pred), float(gold), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    if isinstance(gold, list) and isinstance(pred, (list, tuple)):
        return len(pred) == len(gold) and all(_bfcl_value_matches(p, g) for p, g in zip(pred, gold))
    if isinstance(gold, dict) and isinstance(pred, dict):
        return set(pred.keys()) == set(gold.keys()) and all(_bfcl_value_matches(pred[k], gold[k]) for k in gold)
    return False


def _bfcl_call_matches(pred_call: Tuple[str, Dict[str, Any]], gold_call: Dict[str, Dict[str, List[Any]]]) -> bool:
    pred_name, pred_args = pred_call
    gold_name, gold_params = next(iter(gold_call.items()))
    if pred_name != gold_name or not isinstance(pred_args, dict):
        return False
    for k, v in pred_args.items():
        if k not in gold_params:
            return False
        if not any(_bfcl_value_matches(v, a) for a in gold_params[k]):
            return False
    for k, allowed in gold_params.items():
        if k not in pred_args and not any(isinstance(a, str) and a == "" for a in allowed):
            return False
    return True


def _bfcl_calls_match(calls: Sequence[Tuple[str, Dict[str, Any]]], ground_truth: Sequence[Dict[str, Any]]) -> bool:
    if len(calls) != len(ground_truth):
        return False
    adj = [[j for j, gcall in enumerate(ground_truth) if _bfcl_call_matches(pcall, gcall)] for pcall in calls]
    match_g = [-1] * len(ground_truth)

    def _dfs(i: int, seen: set[int]) -> bool:
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if match_g[j] == -1 or _dfs(match_g[j], seen):
                match_g[j] = i
                return True
        return False

    return all(_dfs(i, set()) for i in range(len(calls)))


def grade_bfcl_v3(row: Dict[str, Any], text: str, tool_calls: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    calls, source = parse_bfcl_tool_calls(text, tool_calls=tool_calls)
    gold = row.get("ground_truth") or []
    split = row.get("split")
    if calls is None:
        return {"split": split, "pred": None, "gold": gold, "correct": False, "verdict": source}
    _, alias_to_orig = sanitize_bfcl_tools(row.get("tools") or [])
    if alias_to_orig:
        calls = [(alias_to_orig.get(name, name), args) for name, args in calls]
    pred = [{"name": name, "arguments": args} for name, args in calls]
    if split == "irrelevance" or not gold:
        ok = len(calls) == 0
        return {"split": split, "pred": pred, "gold": gold, "correct": ok, "verdict": "pass" if ok else "false_positive_call"}
    ok = _bfcl_calls_match(calls, gold)
    return {"split": split, "pred": pred, "gold": gold, "correct": ok, "verdict": "pass" if ok else "mismatch"}


def grade(task: str, row: Dict[str, Any], text: str, tool_calls: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if task in ("mmlu_pro", "gpqa_diamond"):
        pred = _rb.extract_mmlu_pro_answer(text, num_options=len(row["options"]))
        return {"pred": pred, "gold": row["answer"], "correct": pred is not None and pred == row["answer"]}
    if task == "ifbench":
        g = _rb.grade_ifbench_item(row, text)
        return {"correct": g["prompt_strict_pass"], "instruction_results": g["instruction_results"]}
    if task == "aime25":
        pred = extract_aime_answer(text)
        return {"pred": pred, "gold": row["answer"], "correct": pred == row["answer"]}
    if task == "bfcl_v3":
        return grade_bfcl_v3(row, text, tool_calls=tool_calls)
    code = extract_code(text)
    if code is None:
        return {"pred": None, "correct": False, "verdict": "no_code"}
    ok, verdict = run_lcb_tests(code, row["tests"], row["func_name"])
    return {"pred": "code", "correct": ok, "verdict": verdict}


# ---------------------------------------------------------------------------
# Generation and aggregation
# ---------------------------------------------------------------------------


def _chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if tools is not None:
        payload["tools"] = tools
    resp = _vl._http_json(f"{base_url}/chat/completions", payload=payload, timeout=1200.0, retries=2)
    msg = resp["choices"][0].get("message") or {}
    return {
        "text": _vl._extract_completion_text(resp),
        "tool_calls": msg.get("tool_calls"),
        "finish_reason": resp["choices"][0].get("finish_reason"),
        "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
    }


def run_task_seed(task: str, rows: List[Dict[str, Any]], *, base_url: str, model: str, seed: int, temperature: float,
                  max_tokens: int, max_workers: int) -> List[Dict[str, Any]]:
    def gen(row: Dict[str, Any]) -> Dict[str, Any]:
        try:
            tools = row.get("tools") if task == "bfcl_v3" else None
            if tools is not None:
                tools, _ = sanitize_bfcl_tools(tools)
            return _chat(base_url, model, build_messages(task, row), temperature, max_tokens,
                         _vl.derive_request_seed(seed, row["id"], 0), tools=tools)
        except Exception as exc:
            return {"text": "", "tool_calls": None, "finish_reason": "error", "completion_tokens": 0, "error": str(exc)[:300]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        gens = list(pool.map(gen, rows))
    # LiveCodeBench tests run in subprocesses: grade with few workers so the 6 s limit is not CPU-starved.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4 if task == "livecodebench" else 1) as pool:
        graded = list(pool.map(lambda rg: grade(task, rg[0], rg[1]["text"], tool_calls=rg[1].get("tool_calls")), zip(rows, gens)))
    out = []
    for r, g, gr in zip(rows, gens, graded):
        if g.get("error") and task == "bfcl_v3":
            gr = {**gr, "pred": None, "correct": False, "verdict": "generation_error"}
        out.append({
            "task": task, "seed": seed, "id": r["id"], **gr, "finish_reason": g["finish_reason"],
            "completion_tokens": g["completion_tokens"], "error": g.get("error"), "response": g["text"],
        })
    return out


def summarize(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    toks = [i["completion_tokens"] for i in items if i["completion_tokens"]]
    return {
        "n": n,
        "accuracy": round(sum(bool(i["correct"]) for i in items) / n, 6) if n else 0.0,
        "answered_rate": round(sum(i.get("pred") is not None or "instruction_results" in i for i in items) / n, 6) if n else 0.0,
        "truncated_rate": round(sum(i["finish_reason"] == "length" for i in items) / n, 6) if n else 0.0,
        "generation_errors": sum(bool(i.get("error")) for i in items),
        "mean_completion_tokens": round(sum(toks) / len(toks), 1) if toks else 0.0,
    }


def parse_kv(spec: str, cast=int) -> Dict[str, Any]:
    return {k.strip(): cast(v) for k, v in (p.split("=", 1) for p in spec.split(",") if p.strip())}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--sizes", default="", help="task=n,... ; defaults: mmlu_pro=1000, others full")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--greedy", action="store_true", help="temperature 0")
    ap.add_argument("--max_tokens", type=int, default=None, help="override the per-task completion cap")
    ap.add_argument("--task_max_tokens", default="", help="task=cap,... ; defaults: " + json.dumps(DEFAULT_MAX_TOKENS))
    ap.add_argument("--max_workers", type=int, default=64)
    ap.add_argument("--mmlu_subset_seed", type=int, default=0)
    ap.add_argument("--gpqa_shuffle_seed", type=int, default=0)
    ap.add_argument("--lcb_since", default="2025-01-01")
    ap.add_argument("--eval_cache_dir", type=Path, default=Path("competition_ft/data/external_evals"),
                    help="IFBench cache of eval_recognized_benchmarks.py; the default assumes the repo root as cwd")
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL", ""))
    ap.add_argument("--model", default="")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args(argv)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in ALL_TASKS]
    if unknown:
        raise ValueError(f"Unknown tasks {unknown}. Valid: {list(ALL_TASKS)}")
    sizes = {**DEFAULT_SIZES, **parse_kv(args.sizes)}
    caps = {**DEFAULT_MAX_TOKENS, **({t: args.max_tokens for t in ALL_TASKS} if args.max_tokens else {}), **parse_kv(args.task_max_tokens)}
    temperature = 0.0 if args.greedy else args.temperature
    base_url = _vl.normalize_base_url(args.base_url)
    model = args.model.strip() or _vl.discover_model(base_url)
    seeds = _vl.parse_seeds(args.seeds)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "model": model, "seeds": seeds, "temperature": temperature, "sizes": {t: sizes[t] for t in tasks},
        "max_tokens": {t: caps[t] for t in tasks}, "mmlu_subset_seed": args.mmlu_subset_seed,
        "gpqa_shuffle_seed": args.gpqa_shuffle_seed, "lcb_since": args.lcb_since, "tasks": {}, "errors": {},
    }
    for task in tasks:
        t0 = time.monotonic()
        try:
            rows = LOADERS[task](n=sizes[task], subset_seed=args.mmlu_subset_seed, shuffle_seed=args.gpqa_shuffle_seed,
                                 lcb_since=args.lcb_since, eval_cache_dir=args.eval_cache_dir)
            items: List[Dict[str, Any]] = []
            per_seed = {}
            for s in seeds:
                got = run_task_seed(task, rows, base_url=base_url, model=model, seed=s, temperature=temperature,
                                    max_tokens=caps[task], max_workers=args.max_workers)
                items += got
                per_seed[str(s)] = summarize(got)
                print(f"[{task}] seed={s} {per_seed[str(s)]}", flush=True)
            with (args.out_dir / f"items_{task}.jsonl").open("w", encoding="utf-8") as fh:
                for it in items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            accs = [v["accuracy"] for v in per_seed.values()]
            summary["tasks"][task] = {"n": len(rows), "mean_accuracy": round(sum(accs) / len(accs), 6),
                                      "per_seed": per_seed, "wall_s": round(time.monotonic() - t0, 1)}
        except Exception as exc:
            summary["errors"][task] = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"[{task}] FAILED: {summary['errors'][task]}", flush=True)
    (args.out_dir / "ood_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
