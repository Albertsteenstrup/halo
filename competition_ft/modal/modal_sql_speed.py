"""Measure the optional EAGLE-3 draft head of competition/SUBMISSION.md on one Modal H100: the published adapter served
with the `vllm serve` line, then with its `--speculative-config` (k=3). Per arm: decode tok/s one request at a time on
50 held-out first-turn prompts, tok/s at 32 concurrent on all 312, draft acceptance and the eval_dualdb.py score.
Measured: plain 121.3 tok/s, with the head 221.1 tok/s; score 68.48 vs 67.95. Report: /tmp/sql-speed/bench.json.
    modal run competition_ft/modal/modal_sql_speed.py
"""

import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal
from modal_eval_suite import DEFAULT_MODEL, _poll_vllm_health, artifacts_volume, eval_image, hf_cache_volume

ADAPTER = "AlbertSteenstrup/Ministral-3-8B-DualDB-SQL-LoRA"
HEAD = "AlbertSteenstrup/Ministral-3-8B-Instruct-2512-EAGLE3-vLLM"
SERVED = "dualdb"
BASE = "http://127.0.0.1:8000"
MAX_TOKENS = 1024
ARMS = {"plain": None, "eagle3-k3": 3}

app = modal.App("halo-ft-mistral-sql-speed")
image = eval_image.add_local_python_source("modal_eval_suite")


def build_serve_cmd(k: int | None, head: str = HEAD) -> list[str]:
    """The `vllm serve` line of competition/SUBMISSION.md, plus its `--speculative-config` when k is set."""
    cmd = [
        "vllm",
        "serve",
        DEFAULT_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        "16384",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"{SERVED}={ADAPTER}",
    ]
    if k is not None:
        cmd += ["--speculative-config", json.dumps({"method": "eagle3", "model": head, "num_speculative_tokens": k})]
    return cmd


def build_held_out_prompts(out_dir: Path) -> list[dict[str, Any]]:
    """First-turn messages of the 312 held-out items, as the interactive eval sends them.

    Writes the items, checked against their sha256 as eval_dualdb.py checks them, to `out_dir/eval.jsonl`.
    """
    from competition_ft import eval_vllm  # noqa: PLC0415  # mounted in the container only
    from competition_ft.data_gen.build_sql_data import build_items, check_digest, jsonl_bytes  # noqa: PLC0415
    from competition_ft.sql_env import SYSTEM_PROMPT_INTERACTIVE  # noqa: PLC0415

    path = out_dir / "eval.jsonl"
    data = jsonl_bytes(build_items()["eval.jsonl"])
    check_digest("eval.jsonl", data, path, check=True)
    path.write_bytes(data)
    return [
        {"id": row["id"], "messages": eval_vllm._build_initial_messages(row, SYSTEM_PROMPT_INTERACTIVE)}
        for row in eval_vllm.load_dataset_rows(str(path))
    ]


def stream_one(messages: list[dict[str, str]]) -> dict[str, Any]:
    """One greedy streamed request to the adapter: time to first token, decode time, tokens and text."""
    body = {
        "model": SERVED,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    t_first = t_last = tokens = finish = None
    text = []
    with urllib.request.urlopen(request, timeout=1200) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            for choice in chunk.get("choices") or []:
                if (choice.get("delta") or {}).get("content"):
                    text.append(choice["delta"]["content"])
                    t_last = time.perf_counter()
                    t_first = t_first or t_last
                finish = choice.get("finish_reason") or finish
    t_end = time.perf_counter()
    t_first, t_last = t_first or t_end, t_last or t_end
    return {
        "ttft_s": t_first - t0,
        "decode_s": t_last - t_first,
        "completion_tokens": tokens,
        "finish_reason": finish,
        "text": "".join(text),
    }


def decode_tok_s(items: list[dict[str, Any]]) -> float | None:
    """Tokens after the first, per second between the first and the last streamed token, summed over `items`."""
    seconds = sum(r["decode_s"] for r in items)
    return sum(max((r["completion_tokens"] or 1) - 1, 0) for r in items) / seconds if seconds > 0 else None


def read_metrics() -> dict[str, Any]:
    """The spec-decode counters on vLLM's /metrics, with the per-position counts under `per_pos`."""
    text = urllib.request.urlopen(f"{BASE}/metrics", timeout=30).read().decode()
    out: dict[str, Any] = {"per_pos": {}}
    for line in text.splitlines():
        m = re.match(r"^(vllm:spec_decode_[a-z_]+?)(?:_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m or m.group(1).endswith("_created"):
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        pos = re.search(r'position="(\d+)"', labels)
        if pos:
            out["per_pos"][pos.group(1)] = out["per_pos"].get(pos.group(1), 0.0) + val
        else:
            out[name] = out.get(name, 0.0) + val
    return out


def acceptance(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any] | None:
    """Draft acceptance between two `read_metrics` reads; None when nothing was drafted (the plain arm)."""
    drafts, drafted, accepted = (
        after.get(k, 0.0) - before.get(k, 0.0)
        for k in (
            "vllm:spec_decode_num_drafts",
            "vllm:spec_decode_num_draft_tokens",
            "vllm:spec_decode_num_accepted_tokens",
        )
    )
    if not drafts:
        return None
    per_pos = {p: (n - before["per_pos"].get(p, 0.0)) / drafts for p, n in after["per_pos"].items()}
    return {
        "drafts": drafts,
        "draft_tokens": drafted,
        "accepted_tokens": accepted,
        "acceptance_rate": accepted / drafted if drafted else None,
        "mean_acceptance_length": 1 + accepted / drafts,
        "per_position_rate": per_pos,
    }


def single_stream(prompts: list[dict[str, Any]]) -> dict[str, Any]:
    items = [{"id": p["id"], **stream_one(p["messages"])} for p in prompts]
    return {
        "decode_tok_s": decode_tok_s(items),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in items),
        "items": items,
    }


def concurrent_32(prompts: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=32) as pool:
        items = list(pool.map(lambda p: stream_one(p["messages"]), prompts))
    wall_s = time.perf_counter() - t0
    tokens = sum(r["completion_tokens"] or 0 for r in items)
    return {"throughput_tok_s": tokens / wall_s, "wall_s": wall_s, "completion_tokens": tokens, "n": len(items)}


def interactive_eval(out_dir: Path, name: str) -> dict[str, Any]:
    """The judges' eval command on the adapter, on the held-out file `build_held_out_prompts` wrote."""
    out_json = out_dir / f"dualdb_interactive_{name}.json"
    cmd = [
        sys.executable,
        "/workspace/competition_ft/eval_dualdb.py",
        "--model",
        SERVED,
        "--dataset",
        str(out_dir / "eval.jsonl"),
        "--output",
        str(out_json),
    ]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True, cwd="/workspace", env={**os.environ, "VLLM_SERVER_URL": f"{BASE}/v1"})
    wall_s = round(time.monotonic() - t0, 1)
    report = json.loads(out_json.read_text())
    exact = report["multiseed"]["metrics"]["dual_db_exact"]
    return {
        "wall_s": wall_s,
        "per_seed": {s["seed"]: s["dual_db_exact"] for s in report["per_seed"]},
        "generation_errors": sum(s["generation_errors"] for s in report["per_seed"]),
        "mean": exact["mean"],
        "std": exact["std"],
    }


def run_arm(
    name: str, cmd: list[str], single: list[dict[str, Any]], every: list[dict[str, Any]], out_dir: Path
) -> dict[str, Any]:
    """Boot a fresh `vllm serve`, then measure one request at a time, 32 at a time and the 4-turn score."""
    log_path = out_dir / f"vllm_{name}.log"
    res: dict[str, Any] = {"cmd": cmd}
    print(f"[sql-speed] {name}: {shlex.join(cmd)}", flush=True)  # noqa: T201
    t0 = time.monotonic()
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/workspace")
        try:
            _poll_vllm_health(proc, vllm_log_path=log_path, timeout_s=900)
            res["boot_s"] = round(time.monotonic() - t0, 1)
            for p in single[:3]:
                stream_one(p["messages"])  # warm-up, not counted
            m0 = read_metrics()
            res["single"] = single_stream(single)
            m1 = read_metrics()
            res["single"]["acceptance"] = acceptance(m0, m1)
            res["c32"] = concurrent_32(every)
            m2 = read_metrics()
            res["c32"]["acceptance"] = acceptance(m1, m2)
            res["eval"] = interactive_eval(out_dir, name)
            res["eval"]["acceptance"] = acceptance(m2, read_metrics())
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    return res


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume})
def bench(run_name: str = "sql-speed", head: str = HEAD) -> dict[str, Any]:
    import vllm  # noqa: PLC0415  # installed in the vLLM image only

    out_dir = Path("/vol/evals") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    every = build_held_out_prompts(out_dir)
    single = random.Random(48).sample(every, 50)
    report: dict[str, Any] = {
        "vllm_version": vllm.__version__,
        "model": DEFAULT_MODEL,
        "adapter": ADAPTER,
        "head": head,
        "prompt_ids": [p["id"] for p in single],
        "arms": {},
    }
    for name, k in ARMS.items():
        report["arms"][name] = run_arm(name, build_serve_cmd(k, head), single, every, out_dir)
        (out_dir / "bench.json").write_text(json.dumps(report, indent=2) + "\n")
        artifacts_volume.commit()
    return report


@app.local_entrypoint()
def main(run_name: str = "sql-speed", head: str = HEAD, local_output: str = "/tmp/sql-speed/bench.json") -> None:
    """--head takes another EAGLE-3 head in vLLM's layout: a HuggingFace repo id or a folder on the volumes."""
    report = bench.remote(run_name=run_name, head=head)
    Path(local_output).parent.mkdir(parents=True, exist_ok=True)
    Path(local_output).write_text(json.dumps(report, indent=2) + "\n")
    for name, arm in report["arms"].items():
        print(  # noqa: T201
            f"{name}: {arm['single']['decode_tok_s']:.1f} tok/s one request at a time, "
            f"{arm['c32']['throughput_tok_s']:.0f} tok/s at 32, score {100 * arm['eval']['mean']:.2f}"
        )
