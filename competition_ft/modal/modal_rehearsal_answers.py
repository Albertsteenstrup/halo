"""Generate the frozen base model's greedy answers to the rehearsal prompts on a Modal H100 (vLLM, no training).

The launching machine picks the prompts with `competition_ft/data_gen/build_rehearsal_mix.py` (mode `sql`: 240 SQaLe-2
prompts; mode `v2`: 120 tool and 120 general ones); each comes back once at temperature 0 as a JSONL row.
    modal run competition_ft/modal/modal_rehearsal_answers.py --mode sql
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import modal

APP_NAME = "halo-ft-mistral-rehearsal-answers"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE_VOLUME_NAME = "halo-hf-cache"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
CHAT_COMPLETIONS_URL = "http://127.0.0.1:8000/v1/chat/completions"
MAX_TOKENS = 1024
SEED = 42

# The prompt picker runs where `modal run` starts; the container holds only this file, at /root/.
if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from competition_ft.data_gen.build_rehearsal_mix import (  # noqa: E402
        select_rehearsal_prompts,
        select_rehearsal_prompts_b2,
        select_v2_prompts,
    )

app = modal.App(APP_NAME)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, version=2)

image = (
    modal.Image.from_registry(VLLM_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/cache/huggingface",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _wait_healthy(proc: subprocess.Popen, timeout_s: int = 900) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited with code {proc.returncode}")
        try:
            if opener.open("http://127.0.0.1:8000/health", timeout=5).status == 200:
                return
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError("vLLM did not become healthy")


def _answer(row: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "model": BASE_MODEL,
        "messages": row["messages"],
        "n": 1,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
    }
    if row.get("tools"):
        payload["tools"] = row["tools"]
        payload["tool_choice"] = "auto"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                CHAT_COMPLETIONS_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
            )
            choice = json.loads(opener.open(req, timeout=600).read())["choices"][0]
            return {
                **row,
                "answer_text": choice["message"]["content"] or "",
                "tool_calls": choice["message"].get("tool_calls") or [],
                "finish_reason": choice["finish_reason"],
            }
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


@app.function(image=image, gpu="H100", timeout=1500, volumes={"/cache": hf_cache_volume})
def base_answers(prompts_jsonl: str, concurrency: int = 64, enable_tool_calling: bool = False) -> str:
    rows = [json.loads(line) for line in prompts_jsonl.splitlines() if line.strip()]
    cmd = ["vllm", "serve", BASE_MODEL, "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "8192",
           "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.90", "--seed", str(SEED)]
    if enable_tool_calling:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", "mistral"])
    proc = subprocess.Popen(cmd)
    try:
        _wait_healthy(proc)
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            results: List[Dict[str, Any]] = list(pool.map(_answer, rows))
    finally:
        proc.terminate()
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)


@app.local_entrypoint()
def main(
    mode: str = "sql",
    sqale: str = "competition_ft/data/sqale2_train_clean_dense_clean.jsonl",
    ref_prompts: str = "competition_ft/data/ref_prompts.jsonl",
    local_output: str = "",
) -> None:
    selectors = {"sql": select_rehearsal_prompts, "sql2": select_rehearsal_prompts_b2, "v2": select_v2_prompts}
    if mode not in selectors:
        raise SystemExit(f"--mode must be one of {sorted(selectors)}, got {mode!r}")
    source = Path(ref_prompts if mode == "v2" else sqale)
    source_rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = selectors[mode](source_rows)
    text = base_answers.remote(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts), enable_tool_calling=mode == "v2"
    )
    suffix = {"sql": "", "sql2": "_b2", "v2": "_v2"}[mode]
    out = Path(local_output or f"competition_ft/data/rehearsal/base_answers{suffix}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    reasons: Dict[str, int] = {}
    for line in text.splitlines():
        rec = json.loads(line)
        key = f"{rec.get('kind', 'sql')}/{rec['finish_reason']}"
        reasons[key] = reasons.get(key, 0) + 1
    print(f"wrote {out} ({len(prompts)} rows, kind/finish_reason {reasons})")
