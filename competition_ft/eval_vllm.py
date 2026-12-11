"""Stdlib-only vLLM / OpenAI-compatible evaluator for Dual-DB SQLite benchmarks.

Runs single-turn (`max_turns=1`) or interactive execute-and-repair (`max_turns=4`)
evaluation across one or more seeds against any OpenAI-compatible `/v1/chat/completions`
endpoint (such as vLLM on Modal or HF Jobs).

Usage:
    VLLM_SERVER_URL=https://.../v1 python3 competition_ft/eval_vllm.py \
        --dataset data/val.jsonl \
        --mode single \
        --seeds 42,123,456 \
        --output experiments/001-baseline/eval_single.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from competition_ft.sql_env import (
        SYSTEM_PROMPT_INTERACTIVE,
        SYSTEM_PROMPT_SINGLE,
        SQLiteDualDBCore,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sql_env import (  # type: ignore
        SYSTEM_PROMPT_INTERACTIVE,
        SYSTEM_PROMPT_SINGLE,
        SQLiteDualDBCore,
    )

CANONICAL_DIFFICULTY_ORDER = ("moderate", "hard", "extra_hard", "bug_repair")

SUMMARY_METRIC_KEYS = (
    "dual_db_exact",
    "primary_exact",
    "primary_only_overfit",
    "syntax_valid",
    "format_valid",
    "avg_probes",
    "generation_errors",
)


def normalize_base_url(url: str) -> str:
    """Normalize a server base URL so it cleanly ends with `/v1`."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError(
            "Server URL is required. Pass --base_url or set VLLM_SERVER_URL."
        )
    if cleaned.endswith("/v1/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
    elif cleaned.endswith("/chat/completions"):
        cleaned = cleaned[: -len("/chat/completions")]
        if not cleaned.endswith("/v1"):
            cleaned = f"{cleaned}/v1"
    elif not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def sanitize_url_for_display(url: str) -> str:
    """Strip any embedded credentials from a URL before printing or saving."""
    parsed = urllib.parse.urlsplit(url)
    if "@" not in parsed.netloc:
        return url
    host_part = parsed.netloc.split("@", 1)[1]
    return urllib.parse.urlunsplit(
        (parsed.scheme, host_part, parsed.path, parsed.query, parsed.fragment)
    )


def derive_request_seed(base_seed: int, row_id: str, turn: int) -> int:
    """Deterministic 31-bit per-request seed from SHA-256 of `{seed}:{row_id}:{turn}`."""
    payload = f"{base_seed}:{row_id}:{turn}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def parse_seeds(seeds_str: str) -> List[int]:
    parts = [p.strip() for p in seeds_str.split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one integer seed must be provided via --seeds.")
    return [int(p) for p in parts]


def _get_api_key() -> Optional[str]:
    for env_name in ("VLLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    return None


def _urlopen(req: urllib.request.Request, timeout: float) -> Any:
    parsed = urllib.parse.urlsplit(req.full_url)
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
    retries: int = 2,
) -> Dict[str, Any]:
    headers = {"Accept": "application/json"}
    api_key = _get_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes: Optional[bytes] = None
    method = "GET"
    if payload is not None:
        method = "POST"
        headers["Content-Type"] = "application/json"
        body_bytes = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url, data=body_bytes, headers=headers, method=method
        )
        try:
            with _urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                err_body = ""
            # Never include request headers/tokens in raised error text.
            last_err = RuntimeError(f"HTTP {status} from endpoint: {err_body}")
            if status in (408, 429) or status >= 500:
                if attempt < retries:
                    time.sleep(min(4.0, 0.5 * (2**attempt)))
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = RuntimeError(f"Request error ({type(exc).__name__}): {exc}")
            if attempt < retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            raise last_err from None

    assert last_err is not None
    raise last_err


def discover_model(base_url: str, timeout: float = 30.0) -> str:
    """Auto-discover the first served model ID from `GET {base_url}/models`."""
    models_url = f"{normalize_base_url(base_url)}/models"
    data = _http_json(models_url, payload=None, timeout=timeout, retries=1)
    models = data.get("data") or []
    if not models or not isinstance(models, list):
        raise RuntimeError(
            f"No served models returned by {sanitize_url_for_display(models_url)}"
        )
    model_id = models[0].get("id")
    if not model_id:
        raise RuntimeError(
            f"Missing model `id` in response from {sanitize_url_for_display(models_url)}"
        )
    return str(model_id)


def load_dataset_rows(
    dataset_path: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load evaluation rows from a JSONL file or a directory of JSONL files."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".jsonl")
        if not files:
            raise ValueError(f"No .jsonl files found in directory: {dataset_path}")
    else:
        files = [path]

    rows: List[Dict[str, Any]] = []
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {file_path}:{line_no}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"Expected JSON object in {file_path}:{line_no}, got {type(row).__name__}"
                    )
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows


def _extract_row_id(row: Dict[str, Any], index: int) -> str:
    for key in ("id", "row_id", "task_id", "example_id"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"row_{index:05d}"


def _build_initial_messages(
    row: Dict[str, Any],
    default_system_prompt: str,
) -> List[Dict[str, str]]:
    raw_messages = row.get("messages")
    if not raw_messages and isinstance(row.get("prompt"), list):
        raw_messages = row["prompt"]  # a DualDB item holds its two chat messages (system, user) under `prompt`
    if isinstance(raw_messages, list) and raw_messages:
        messages = [
            {"role": str(m["role"]), "content": str(m.get("content", ""))}
            for m in raw_messages
            if isinstance(m, dict) and "role" in m
        ]
        # Exclude trailing gold assistant turn if an SFT-formatted row is evaluated.
        while messages and messages[-1]["role"] == "assistant":
            messages.pop()
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": default_system_prompt})
        return messages

    system_prompt = str(row.get("system_prompt") or row.get("system") or default_system_prompt)
    user_prompt = row.get("prompt")
    if not user_prompt:
        question = str(row.get("question") or row.get("task") or "").strip()
        ddl = str(row.get("ddl") or "").strip()
        if ddl and ddl not in question:
            user_prompt = f"Schema:\n```sql\n{ddl}\n```\n\nTask:\n{question}"
        else:
            user_prompt = question
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": str(user_prompt)},
    ]


def _extract_row_context(row: Dict[str, Any]) -> Dict[str, Any]:
    ctx = dict(row.get("context")) if isinstance(row.get("context"), dict) else {}
    for key in (
        "ddl",
        "primary_inserts",
        "primary_sql",
        "shadow_inserts",
        "shadow_sql",
        "gold_sql",
        "answer",
        "order_sensitive",
        "domain",
        "difficulty",
        "category",
    ):
        if key in row and row[key] is not None and key not in ctx:
            ctx[key] = row[key]
    return ctx


def _extract_completion_text(response: Dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError("Empty `choices` list in chat completion response.")
    choice0 = choices[0]
    message = choice0.get("message") or {}
    content = message.get("content")
    if content is not None:
        return str(content)
    reasoning = message.get("reasoning_content")
    if reasoning is not None:
        return str(reasoning)
    return ""


def _evaluate_single_episode(
    row: Dict[str, Any],
    row_index: int,
    seed: int,
    base_url: str,
    model: str,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout: float,
    retries: int,
    default_system_prompt: str,
    verifier: Any = None,
) -> Dict[str, Any]:
    row_id = _extract_row_id(row, row_index)
    ctx = _extract_row_context(row)
    core = SQLiteDualDBCore(max_turns=max_turns, verifier=verifier)
    state = core.init_state(ctx)
    messages = _build_initial_messages(row, default_system_prompt)
    completions_url = f"{base_url}/chat/completions"

    request_seeds: List[int] = []
    generation_error: Optional[str] = None
    t0 = time.monotonic()

    for turn in range(1, max_turns + 1):
        req_seed = derive_request_seed(seed, row_id, turn)
        request_seeds.append(req_seed)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": req_seed,
        }
        if top_p < 1.0:
            payload["top_p"] = top_p

        try:
            response = _http_json(
                completions_url,
                payload=payload,
                timeout=timeout,
                retries=retries,
            )
            assistant_text = _extract_completion_text(response)
        except Exception as exc:
            generation_error = str(exc)
            break

        messages.append({"role": "assistant", "content": assistant_text})
        outcome = core.step(state, assistant_text)
        if outcome.done:
            break
        if outcome.observation:
            messages.append({"role": "user", "content": outcome.observation})

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    if generation_error is not None:
        grade_dict = {
            "dual_exact": False,
            "primary_exact": False,
            "shadow_exact": False,
            "primary_exec_ok": False,
            "shadow_exec_ok": False,
            "format_valid": False,
            "column_count_match": False,
            "error_category": "generation_error",
            "reward": 0.0,
            "details": generation_error,
        }
        metrics = core.compute_metrics(state, grade_dict)
        objective = 0.0
        anti_stall = float(state.anti_stall_penalty)
    else:
        graded = core.grade(state)
        grade_dict = graded.grade_dict
        metrics = graded.metrics
        objective = graded.objective
        anti_stall = graded.anti_stall

    return {
        "seed": seed,
        "row_id": row_id,
        "difficulty": state.context["difficulty"],
        "domain": state.context["domain"],
        "category": state.context["category"],
        "dual_db_exact": bool(grade_dict["dual_exact"]),
        "primary_exact": bool(grade_dict["primary_exact"]),
        "shadow_exact": bool(grade_dict["shadow_exact"]),
        "primary_only_overfit": bool(
            grade_dict["primary_exact"] and not grade_dict["shadow_exact"]
        ),
        "syntax_valid": bool(
            grade_dict["primary_exec_ok"] and grade_dict["shadow_exec_ok"]
        ),
        "format_valid": bool(grade_dict["format_valid"]),
        "reward": float(objective),
        "anti_stall": float(anti_stall),
        "probe_count": int(state.probe_count),
        "probe_errors": int(state.probe_errors),
        "duplicate_probes": int(state.duplicate_probes),
        "unproductive_turns": int(state.unproductive_turns),
        "turns_used": int(state.turn),
        "termination_reason": state.termination_reason or ("generation_error" if generation_error else ""),
        "error_category": str(grade_dict["error_category"]),
        "generation_error": generation_error,
        "request_seeds": request_seeds,
        "elapsed_ms": elapsed_ms,
        "metrics": metrics,
        "grade": grade_dict,
        "messages": messages,
    }


def _summarize_group(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {
            "n": 0,
            "dual_db_exact": 0.0,
            "primary_exact": 0.0,
            "shadow_exact": 0.0,
            "primary_only_overfit": 0.0,
            "syntax_valid": 0.0,
            "format_valid": 0.0,
            "avg_reward": 0.0,
            "avg_anti_stall": 0.0,
            "avg_probes": 0.0,
            "avg_probe_errors": 0.0,
            "avg_duplicate_probes": 0.0,
            "generation_errors": 0,
            "generation_error_rate": 0.0,
        }

    gen_errs = sum(1 for e in episodes if e["generation_error"] is not None)
    return {
        "n": n,
        "dual_db_exact": sum(1 for e in episodes if e["dual_db_exact"]) / n,
        "primary_exact": sum(1 for e in episodes if e["primary_exact"]) / n,
        "shadow_exact": sum(1 for e in episodes if e["shadow_exact"]) / n,
        "primary_only_overfit": sum(1 for e in episodes if e["primary_only_overfit"]) / n,
        "syntax_valid": sum(1 for e in episodes if e["syntax_valid"]) / n,
        "format_valid": sum(1 for e in episodes if e["format_valid"]) / n,
        "avg_reward": sum(e["reward"] for e in episodes) / n,
        "avg_anti_stall": sum(e["anti_stall"] for e in episodes) / n,
        "avg_probes": sum(e["probe_count"] for e in episodes) / n,
        "avg_probe_errors": sum(e["probe_errors"] for e in episodes) / n,
        "avg_duplicate_probes": sum(e["duplicate_probes"] for e in episodes) / n,
        "generation_errors": gen_errs,
        "generation_error_rate": gen_errs / n,
    }


def _group_breakdown(
    episodes: Sequence[Dict[str, Any]],
    key: str,
) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        buckets[str(ep.get(key) or "unknown")].append(ep)
    return {k: _summarize_group(v) for k, v in sorted(buckets.items())}


def _error_category_breakdown(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    n = len(episodes)
    counts: Dict[str, int] = defaultdict(int)
    for ep in episodes:
        counts[str(ep.get("error_category") or "unknown")] += 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        cat: {"count": cnt, "rate": (cnt / n) if n else 0.0}
        for cat, cnt in ordered
    }


def aggregate_seed_results(
    seed: int,
    episodes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    summary = _summarize_group(episodes)
    summary["seed"] = seed
    summary["by_difficulty"] = _group_breakdown(episodes, "difficulty")
    summary["by_domain"] = _group_breakdown(episodes, "domain")
    summary["by_category"] = _group_breakdown(episodes, "category")
    summary["by_error_category"] = _error_category_breakdown(episodes)
    return summary


def _metric_stats(values: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in values]
    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    min_v = min(vals)
    max_v = max(vals)
    return {
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "spread": max_v - min_v,
    }


def aggregate_multiseed(
    per_seed_summaries: Sequence[Dict[str, Any]],
    all_episodes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    headline = {
        key: _metric_stats([s[key] for s in per_seed_summaries])
        for key in SUMMARY_METRIC_KEYS
    }

    def _slice_multiseed(slice_field: str) -> Dict[str, Dict[str, Any]]:
        all_keys = sorted(
            {
                k
                for s in per_seed_summaries
                for k in s.get(slice_field, {}).keys()
            }
        )
        pooled = _group_breakdown(
            all_episodes,
            slice_field.replace("by_", ""),
        )
        out: Dict[str, Dict[str, Any]] = {}
        for k in all_keys:
            seed_vals = [
                s[slice_field][k]["dual_db_exact"]
                for s in per_seed_summaries
                if k in s.get(slice_field, {})
            ]
            entry = dict(pooled.get(k, {}))
            entry["dual_db_exact_stats"] = _metric_stats(seed_vals)
            out[k] = entry
        return out

    return {
        "num_seeds": len(per_seed_summaries),
        "metrics": headline,
        "by_difficulty": _slice_multiseed("by_difficulty"),
        "by_domain": _slice_multiseed("by_domain"),
        "by_error_category": _error_category_breakdown(all_episodes),
    }


def _pct(val: float) -> str:
    return f"{val * 100.0:6.2f}%"


def _pct_pm(stats: Dict[str, float]) -> str:
    return (
        f"{stats['mean'] * 100.0:6.2f}% ± {stats['std'] * 100.0:5.2f}% "
        f"[{stats['min'] * 100.0:5.2f}%–{stats['max'] * 100.0:5.2f}%]"
    )


def format_summary_report(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    per_seed = report["per_seed"]
    agg = report["multiseed"]
    metrics = agg["metrics"]

    lines: List[str] = []
    lines.append("=" * 94)
    lines.append("Dual-DB SQLite vLLM Evaluation Summary")
    lines.append("=" * 94)
    lines.append(
        f"Model: {cfg['model']} | Mode: {cfg['mode']} (max_turns={cfg['max_turns']}) | "
        f"Temp: {cfg['temperature']} | Rows: {cfg['num_rows']} | Seeds: {cfg['seeds']}"
    )
    lines.append(f"Endpoint: {cfg['base_url']}")
    lines.append("-" * 94)
    lines.append(
        f"{'Seed':>8} | {'DualExact':>9} | {'PrimExact':>9} | {'Overfit':>8} | "
        f"{'SyntaxOK':>8} | {'FormatOK':>8} | {'AvgProbe':>8} | {'GenErr':>6}"
    )
    lines.append("-" * 94)
    for s in per_seed:
        lines.append(
            f"{s['seed']:>8} | {_pct(s['dual_db_exact']):>9} | "
            f"{_pct(s['primary_exact']):>9} | {_pct(s['primary_only_overfit']):>8} | "
            f"{_pct(s['syntax_valid']):>8} | {_pct(s['format_valid']):>8} | "
            f"{s['avg_probes']:>8.2f} | {s['generation_errors']:>6d}"
        )
    lines.append("-" * 94)
    lines.append("Multi-seed Mean ± Std [Min–Max]:")
    lines.append(f"  dual_db_exact       : {_pct_pm(metrics['dual_db_exact'])}")
    lines.append(f"  primary_exact       : {_pct_pm(metrics['primary_exact'])}")
    lines.append(f"  primary_only_overfit: {_pct_pm(metrics['primary_only_overfit'])}")
    lines.append(f"  syntax_valid        : {_pct_pm(metrics['syntax_valid'])}")
    lines.append(f"  format_valid        : {_pct_pm(metrics['format_valid'])}")
    ap = metrics["avg_probes"]
    lines.append(
        f"  avg_probes          : {ap['mean']:6.2f} ± {ap['std']:5.2f} "
        f"[{ap['min']:5.2f}–{ap['max']:5.2f}]"
    )
    ge = metrics["generation_errors"]
    lines.append(
        f"  generation_errors   : {ge['mean']:6.2f} ± {ge['std']:5.2f} "
        f"[{ge['min']:5.0f}–{ge['max']:5.0f}]"
    )

    # Difficulty breakdown
    by_diff = agg.get("by_difficulty") or {}
    if by_diff:
        lines.append("-" * 94)
        lines.append("Breakdown by Difficulty (pooled across seeds + per-seed DualExact):")
        ordered_diffs = [d for d in CANONICAL_DIFFICULTY_ORDER if d in by_diff]
        ordered_diffs.extend(sorted(d for d in by_diff if d not in ordered_diffs))
        for diff in ordered_diffs:
            info = by_diff[diff]
            lines.append(
                f"  {diff:<14} (n={info['n']:>4d}) | DualExact: "
                f"{_pct_pm(info['dual_db_exact_stats'])} | "
                f"Overfit: {_pct(info['primary_only_overfit'])} | "
                f"AvgProbe: {info['avg_probes']:.2f}"
            )

    # Domain breakdown
    by_dom = agg.get("by_domain") or {}
    if by_dom:
        lines.append("-" * 94)
        lines.append("Breakdown by Domain:")
        for dom, info in by_dom.items():
            lines.append(
                f"  {dom:<20} (n={info['n']:>4d}) | DualExact: "
                f"{_pct_pm(info['dual_db_exact_stats'])} | "
                f"Overfit: {_pct(info['primary_only_overfit'])}"
            )

    # Error categories
    by_err = agg.get("by_error_category") or {}
    if by_err:
        lines.append("-" * 94)
        lines.append("Breakdown by Error Category (pooled across seeds):")
        for cat, info in by_err.items():
            lines.append(
                f"  {cat:<24} : {info['count']:>5d} ({_pct(info['rate'])})"
            )

    lines.append("=" * 94)
    return "\n".join(lines)


def run_evaluation(
    dataset: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    mode: str = "single",
    max_turns: Optional[int] = None,
    seeds: Sequence[int] = (42, 123, 456),
    temperature: Optional[float] = None,
    top_p: float = 1.0,
    max_tokens: int = 1024,
    max_workers: int = 16,
    timeout: float = 120.0,
    retries: int = 2,
    limit: Optional[int] = None,
    system_prompt: Optional[str] = None,
    output: Optional[str] = None,
    save_trajectories: Optional[str] = None,
    verifier: Any = None,
) -> Dict[str, Any]:
    if mode not in ("single", "interactive"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'single' or 'interactive')")

    resolved_base_url = normalize_base_url(
        base_url if base_url is not None and base_url.strip() else os.environ.get("VLLM_SERVER_URL", "")
    )
    resolved_model = (model or "").strip() or discover_model(
        resolved_base_url, timeout=min(timeout, 30.0)
    )
    resolved_max_turns = (
        int(max_turns)
        if max_turns is not None
        else (1 if mode == "single" else 4)
    )
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must not be empty")

    resolved_temperature = (
        float(temperature)
        if temperature is not None
        else (0.0 if len(seed_list) == 1 else 0.2)
    )
    default_sys = (
        system_prompt
        if system_prompt is not None
        else (SYSTEM_PROMPT_SINGLE if resolved_max_turns == 1 else SYSTEM_PROMPT_INTERACTIVE)
    )

    rows = load_dataset_rows(dataset, limit=limit)
    if not rows:
        raise ValueError(f"Dataset is empty: {dataset}")

    per_seed_summaries: List[Dict[str, Any]] = []
    all_episodes: List[Dict[str, Any]] = []
    workers = max(1, min(int(max_workers), len(rows)))

    for seed in seed_list:
        seed_episodes: List[Optional[Dict[str, Any]]] = [None] * len(rows)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(
                    _evaluate_single_episode,
                    row,
                    idx,
                    seed,
                    resolved_base_url,
                    resolved_model,
                    resolved_max_turns,
                    resolved_temperature,
                    top_p,
                    max_tokens,
                    timeout,
                    retries,
                    default_sys,
                    verifier,
                ): idx
                for idx, row in enumerate(rows)
            }
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                seed_episodes[idx] = fut.result()

        ordered_episodes = [ep for ep in seed_episodes if ep is not None]
        per_seed_summaries.append(aggregate_seed_results(seed, ordered_episodes))
        all_episodes.extend(ordered_episodes)

    multiseed = aggregate_multiseed(per_seed_summaries, all_episodes)
    report: Dict[str, Any] = {
        "config": {
            "dataset": str(dataset),
            "base_url": sanitize_url_for_display(resolved_base_url),
            "model": resolved_model,
            "mode": mode,
            "max_turns": resolved_max_turns,
            "seeds": seed_list,
            "temperature": resolved_temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "max_workers": workers,
            "timeout": timeout,
            "limit": limit,
            "num_rows": len(rows),
        },
        "per_seed": per_seed_summaries,
        "multiseed": multiseed,
    }

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    if save_trajectories:
        traj_path = Path(save_trajectories)
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        with traj_path.open("w", encoding="utf-8") as fh:
            for ep in all_episodes:
                fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a model on Dual-DB SQLite tasks via a vLLM/OpenAI server."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to evaluation JSONL file or directory of JSONL files.",
    )
    parser.add_argument(
        "--base_url",
        default=None,
        help="vLLM/OpenAI server URL (defaults to VLLM_SERVER_URL env var; /v1 normalized).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Served model name (auto-discovered via GET /v1/models if omitted).",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "interactive"),
        default="single",
        help="Evaluation mode: single (max_turns=1) or interactive (max_turns=4).",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=None,
        help="Override max turns (default: 1 for single, 4 for interactive).",
    )
    parser.add_argument(
        "--seeds",
        default="42,123,456",
        help="Comma-separated evaluation seeds (default: 42,123,456).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.0 for 1 seed, 0.2 for multiple seeds).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Nucleus sampling top_p (default: 1.0).",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="Max completion tokens per turn (default: 1024).",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=16,
        help="Max concurrent evaluation workers (default: 16).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Retries for transient HTTP/network errors (default: 2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N rows from the dataset.",
    )
    parser.add_argument(
        "--system_prompt",
        default=None,
        help="Override default system prompt.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write JSON summary results.",
    )
    parser.add_argument(
        "--save_trajectories",
        default=None,
        help="Path to write per-episode trajectories JSONL.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)

    report = run_evaluation(
        dataset=args.dataset,
        base_url=args.base_url,
        model=args.model,
        mode=args.mode,
        max_turns=args.max_turns,
        seeds=seeds,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
        timeout=args.timeout,
        retries=args.retries,
        limit=args.limit,
        system_prompt=args.system_prompt,
        output=args.output,
        save_trajectories=args.save_trajectories,
    )
    print(format_summary_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
