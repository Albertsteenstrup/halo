"""Score the base model or a LoRA adapter on Modal: one `vllm serve` boot on an H100, then each requested eval task.

Tasks: DualDB-SQL held-out (single-turn, 4-turn), MMLU-Pro, IFBench, BIRD Mini-Dev, Spider 2.0-Lite, K=8 train pass
rates and the OOD gate (`competition_ft/eval_ood_gate.py`, BFCL included); results go to `/vol/evals/<run_name>/`.
    modal run competition_ft/modal/modal_eval_suite.py --run-name base-suite --lora-path <adapter dir or HF repo>
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "halo-ft-mistral-eval-suite"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_GPU = os.environ.get("HALO_EVAL_GPU", "H100")
ARTIFACTS_VOLUME_NAME = os.environ.get("HALO_ARTIFACTS_VOLUME", "halo-dualdb-artifacts")
HF_CACHE_VOLUME_NAME = os.environ.get("HALO_HF_CACHE_VOLUME", "halo-hf-cache")
HF_SECRET_NAME = os.environ.get("HALO_HF_SECRET", "huggingface-secret")
# Relative to the repo root: the eval commands run in /workspace, where this checkout's `competition_ft/` is mounted.
# `competition_ft/data_gen/build_sql_data.py items` writes the two DualDB files; eval_recognized_benchmarks.py fills
# the benchmark cache on a miss.
DEFAULT_TRAIN_DATASET = "competition_ft/data/train.jsonl"
DEFAULT_EVAL_DATASET = "competition_ft/data/eval.jsonl"
DEFAULT_EVAL_CACHE_DIR = "competition_ft/data/external_evals"

BIRD_DB_IDS = [
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
]
BIRD_CRITIC_REPO = "birdsql/bird-critic-1.0-sqlite"
SPIDER2_LOCALDB_REPO = "xlangai/spider2-localdb"
EXTERNAL_BENCHMARKS = ("mmlu_pro", "ifbench", "bird_mini_dev", "spider2_lite")

# In the container Modal imports this file from /root/, and the local mount below is not read there.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")

app = modal.App(APP_NAME)

artifacts_volume = modal.Volume.from_name(
    ARTIFACTS_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)
hf_cache_volume = modal.Volume.from_name(
    HF_CACHE_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

eval_image = (
    modal.Image.from_registry(VLLM_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyarrow",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": "/workspace",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "competition_ft"),
        remote_path="/workspace/competition_ft",
        ignore=["__pycache__", "*.pyc", ".pytest_cache"],
    )
)


def _ensure_bird_dbs(target_dir: Path) -> bool:
    """Download and cache all 11 BIRD Mini-Dev SQLite DBs on the HF cache volume."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  # installed in the vLLM image only

    target_dir.mkdir(parents=True, exist_ok=True)
    changed = False
    for db_id in BIRD_DB_IDS:
        dest = target_dir / f"{db_id}.sqlite"
        if dest.exists() and dest.stat().st_size > 0:
            continue
        remote_path = f"database/{db_id}/{db_id}_template.sqlite"
        print(f"[db-cache] Downloading BIRD SQLite DB: {db_id} ...", flush=True)
        local_cached = hf_hub_download(
            repo_id=BIRD_CRITIC_REPO,
            repo_type="dataset",
            filename=remote_path,
        )
        shutil.copy2(local_cached, dest)
        changed = True
    print(f"[db-cache] BIRD Mini-Dev DBs ready ({len(BIRD_DB_IDS)} files in {target_dir})", flush=True)
    return changed


def _ensure_spider2_dbs(target_dir: Path) -> bool:
    """Download and extract Spider 2.0-Lite local SQLite DBs on the HF cache volume."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  # installed in the vLLM image only

    marker = target_dir / ".ready"
    if marker.exists():
        sqlite_count = len(list(target_dir.rglob("*.sqlite")))
        if sqlite_count >= 10:
            print(f"[db-cache] Spider 2.0-Lite DBs already cached ({sqlite_count} files)", flush=True)
            return False

    target_dir.mkdir(parents=True, exist_ok=True)
    print("[db-cache] Downloading Spider 2.0-Lite sqlite.zip ...", flush=True)
    zip_path = hf_hub_download(
        repo_id=SPIDER2_LOCALDB_REPO,
        repo_type="dataset",
        filename="sqlite.zip",
    )
    print(f"[db-cache] Extracting {zip_path} -> {target_dir} ...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    sqlite_count = len(list(target_dir.rglob("*.sqlite")))
    marker.write_text(f"sqlite_files={sqlite_count}\n", encoding="utf-8")
    print(f"[db-cache] Spider 2.0-Lite DBs ready ({sqlite_count} .sqlite files)", flush=True)
    return True


def _resolve_lora_path(lora_path: Optional[str]) -> Optional[str]:
    """Allow either a container/volume filesystem path or an HF Hub adapter repo ID."""
    if not lora_path:
        return None
    p = Path(lora_path)
    if p.exists():
        return str(p)
    # Treat as HF repo ID (optionally repo_id@revision)
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # installed in the vLLM image only

    repo_id = lora_path
    revision = None
    if "@" in lora_path:
        repo_id, revision = lora_path.split("@", 1)
    print(f"[lora] Downloading adapter from HF Hub: {repo_id} (rev={revision}) ...", flush=True)
    local_dir = snapshot_download(repo_id=repo_id, revision=revision)
    print(f"[lora] Adapter ready at {local_dir}", flush=True)
    return local_dir


def _poll_vllm_health(
    proc: subprocess.Popen[Any],
    vllm_log_path: Path,
    health_url: str = "http://127.0.0.1:8000/health",
    timeout_s: int = 900,
    interval_s: float = 3.0,
) -> None:
    """Wait until local `vllm serve` responds HTTP 200 on `/health`."""
    start = time.monotonic()
    deadline = start + timeout_s
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_log_tick = start
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = ""
            if vllm_log_path.exists():
                tail = vllm_log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"vLLM exited prematurely (code {rc}). Log tail:\n{tail}")
        try:
            with opener.open(health_url, timeout=5.0) as resp:
                if resp.status == 200:
                    elapsed = time.monotonic() - start
                    print(f"[vllm] Server healthy in {elapsed:.1f}s", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        now = time.monotonic()
        if now - last_log_tick >= 20.0:
            print(f"[vllm] Waiting for server startup ({now - start:.0f}s)...", flush=True)
            last_log_tick = now
        time.sleep(interval_s)
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s.")


def _build_vllm_cmd(
    model: str,
    max_model_len: int,
    lora_local_path: Optional[str],
    lora_name: str,
    max_lora_rank: int,
    gpu_memory_utilization: float,
    enable_tool_calling: bool = False,
) -> List[str]:
    cmd = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        str(max_model_len),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if enable_tool_calling:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", "mistral"])
    if lora_local_path:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_lora_rank),
                "--lora-modules",
                f"{lora_name}={lora_local_path}",
            ]
        )
    return cmd


@app.function(
    image=eval_image,
    gpu=DEFAULT_GPU,
    timeout=7200,
    volumes={
        "/vol": artifacts_volume,
        "/cache": hf_cache_volume,
    },
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_eval_suite(
    run_name: str,
    tasks: str = "dualdb_single,dualdb_interactive,mmlu_pro,ifbench,bird_mini_dev,spider2_lite",
    model: str = DEFAULT_MODEL,
    lora_path: Optional[str] = None,
    seeds: str = "42,123,456",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_workers: int = 32,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    max_lora_rank: int = 64,
    gpu_memory_utilization: float = 0.90,
    train_k8_seeds: str = "101,102,103,104,105,106,107,108",
    train_k8_temperature: float = 0.8,
    train_dataset: str = DEFAULT_TRAIN_DATASET,
    eval_dataset: str = DEFAULT_EVAL_DATASET,
    eval_cache_dir: str = DEFAULT_EVAL_CACHE_DIR,
    limit: Optional[int] = None,
    ood_tasks: str = "mmlu_pro,ifbench,gpqa_diamond,aime25,livecodebench",
    ood_sizes: str = "",
    ood_max_tokens: Optional[int] = None,
    ood_task_max_tokens: str = "",
    greedy: bool = False,
) -> Dict[str, Any]:
    """Boot vLLM once and run every requested evaluation/profiling task."""
    t0 = time.monotonic()
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    valid_tasks = {"dualdb_single", "dualdb_interactive", "train_k8", "ood_gate", *EXTERNAL_BENCHMARKS}
    unknown = [t for t in task_list if t not in valid_tasks]
    if unknown:
        raise ValueError(f"Unknown tasks: {unknown}. Valid: {sorted(valid_tasks)}")

    out_dir = Path("/vol/evals") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_log_path = out_dir / "vllm_suite.log"

    # 1) Ensure external SQLite benchmark databases are cached on /cache volume.
    cache_dirty = False
    bird_db_dir = Path("/cache/eval_dbs/bird_mini_dev")
    spider2_db_dir = Path("/cache/eval_dbs/spider2_lite")
    if "bird_mini_dev" in task_list:
        cache_dirty |= _ensure_bird_dbs(bird_db_dir)
    if "spider2_lite" in task_list:
        cache_dirty |= _ensure_spider2_dbs(spider2_db_dir)
    if cache_dirty:
        hf_cache_volume.commit()

    # 2) Resolve optional LoRA adapter path.
    lora_local_path = _resolve_lora_path(lora_path)
    lora_name = "adapter"
    served_model = lora_name if lora_local_path else model

    # 3) Start local vLLM server once for the entire suite.
    ood_task_list = [t.strip() for t in ood_tasks.split(",") if t.strip()]
    enable_tool_calling = "ood_gate" in task_list and "bfcl_v3" in ood_task_list
    vllm_cmd = _build_vllm_cmd(
        model=model,
        max_model_len=max_model_len,
        lora_local_path=lora_local_path,
        lora_name=lora_name,
        max_lora_rank=max_lora_rank,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_tool_calling=enable_tool_calling,
    )
    print(f"[suite] Starting vLLM: {' '.join(vllm_cmd)}", flush=True)

    results: Dict[str, Any] = {
        "run_name": run_name,
        "model": model,
        "lora_path": lora_path,
        "served_model": served_model,
        "tasks": task_list,
        "seeds": seeds,
        "temperature": temperature,
        "volume_dir": str(out_dir),
        "outputs": {},
        "timings_s": {},
    }

    with vllm_log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            vllm_cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd="/workspace",
        )
        try:
            _poll_vllm_health(proc, vllm_log_path=vllm_log_path, timeout_s=900)
            hf_cache_volume.commit()

            # A) DualDB-SQL Held-Out (single-turn)
            if "dualdb_single" in task_list:
                ts = time.monotonic()
                out_json = out_dir / "dualdb_single.json"
                traj_path = out_dir / "dualdb_single_trajectories.jsonl"
                cmd = [
                    sys.executable,
                    "/workspace/competition_ft/eval_vllm.py",
                    "--dataset",
                    eval_dataset,
                    "--base_url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--mode",
                    "single",
                    "--seeds",
                    seeds,
                    "--temperature",
                    str(temperature),
                    "--max_tokens",
                    str(max_tokens),
                    "--max_workers",
                    str(max_workers),
                    "--output",
                    str(out_json),
                    "--save_trajectories",
                    str(traj_path),
                ]
                if limit is not None:
                    cmd.extend(["--limit", str(limit)])
                print("[suite] Running dualdb_single ...", flush=True)
                subprocess.run(cmd, check=True, cwd="/workspace")
                results["outputs"]["dualdb_single"] = json.loads(out_json.read_text(encoding="utf-8"))
                results["timings_s"]["dualdb_single"] = round(time.monotonic() - ts, 1)
                artifacts_volume.commit()

            # B) DualDB-SQL Held-Out (interactive 4-turn)
            if "dualdb_interactive" in task_list:
                ts = time.monotonic()
                out_json = out_dir / "dualdb_interactive.json"
                traj_path = out_dir / "dualdb_interactive_trajectories.jsonl"
                cmd = [
                    sys.executable,
                    "/workspace/competition_ft/eval_vllm.py",
                    "--dataset",
                    eval_dataset,
                    "--base_url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--mode",
                    "interactive",
                    "--max_turns",
                    "4",
                    "--seeds",
                    seeds,
                    "--temperature",
                    str(temperature),
                    "--max_tokens",
                    str(max_tokens),
                    "--max_workers",
                    str(max_workers),
                    "--output",
                    str(out_json),
                    "--save_trajectories",
                    str(traj_path),
                ]
                if limit is not None:
                    cmd.extend(["--limit", str(limit)])
                print("[suite] Running dualdb_interactive (max_turns=4) ...", flush=True)
                subprocess.run(cmd, check=True, cwd="/workspace")
                results["outputs"]["dualdb_interactive"] = json.loads(out_json.read_text(encoding="utf-8"))
                results["timings_s"]["dualdb_interactive"] = round(time.monotonic() - ts, 1)
                artifacts_volume.commit()

            # C) Recognized External Benchmarks (MMLU-Pro, IFBench, BIRD Mini-Dev, Spider 2.0-Lite)
            ext_requested = [t for t in task_list if t in EXTERNAL_BENCHMARKS]
            if ext_requested:
                ts = time.monotonic()
                out_json = out_dir / "external_benchmarks.json"
                cmd = [
                    sys.executable,
                    "/workspace/competition_ft/eval_recognized_benchmarks.py",
                    "--benchmarks",
                    ",".join(ext_requested),
                    "--eval-cache-dir",
                    eval_cache_dir,
                    "--bird-db-dir",
                    str(bird_db_dir),
                    "--spider2-db-dir",
                    str(spider2_db_dir),
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--seeds",
                    seeds,
                    "--temperature",
                    str(temperature),
                    "--max-tokens",
                    str(max_tokens),
                    "--max-workers",
                    str(max_workers),
                    "--save-items",
                    "--output",
                    str(out_json),
                ]
                if limit is not None:
                    cmd.extend(["--limit", str(limit)])
                print(f"[suite] Running recognized benchmarks: {ext_requested} ...", flush=True)
                subprocess.run(cmd, check=True, cwd="/workspace")
                results["outputs"]["external_benchmarks"] = json.loads(out_json.read_text(encoding="utf-8"))
                results["timings_s"]["external_benchmarks"] = round(time.monotonic() - ts, 1)
                artifacts_volume.commit()

            # D) K=8 Train Pass-Rate Profiling (for pass-rate filtering + Diag-OPSD counterfactuals)
            if "train_k8" in task_list:
                ts = time.monotonic()
                out_json = out_dir / "train_k8_summary.json"
                traj_path = out_dir / "train_k8_trajectories.jsonl"
                cmd = [
                    sys.executable,
                    "/workspace/competition_ft/eval_vllm.py",
                    "--dataset",
                    train_dataset,
                    "--base_url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--mode",
                    "single",
                    "--seeds",
                    train_k8_seeds,
                    "--temperature",
                    str(train_k8_temperature),
                    "--max_tokens",
                    str(max_tokens),
                    "--max_workers",
                    str(max(max_workers, 48)),
                    "--output",
                    str(out_json),
                    "--save_trajectories",
                    str(traj_path),
                ]
                if limit is not None:
                    cmd.extend(["--limit", str(limit)])
                print(
                    f"[suite] Running train_k8 profiling (seeds={train_k8_seeds}, T={train_k8_temperature}) ...",
                    flush=True,
                )
                subprocess.run(cmd, check=True, cwd="/workspace")
                results["outputs"]["train_k8"] = json.loads(out_json.read_text(encoding="utf-8"))
                results["outputs"]["train_k8_trajectories_volume_path"] = (
                    f"evals/{run_name}/train_k8_trajectories.jsonl"
                )
                results["timings_s"]["train_k8"] = round(time.monotonic() - ts, 1)
                artifacts_volume.commit()

            # E) Out-of-distribution gate (per-item JSONL + summary in /vol/evals/<run_name>/ood_gate/)
            if "ood_gate" in task_list:
                ts = time.monotonic()
                ood_dir = out_dir / "ood_gate"
                cmd = [
                    sys.executable,
                    "/workspace/competition_ft/eval_ood_gate.py",
                    "--base_url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--tasks",
                    ood_tasks,
                    "--sizes",
                    ood_sizes,
                    "--seeds",
                    seeds,
                    "--temperature",
                    str(temperature),
                    "--task_max_tokens",
                    ood_task_max_tokens,
                    "--max_workers",
                    str(max(max_workers, 64)),
                    "--eval_cache_dir",
                    eval_cache_dir,
                    "--out_dir",
                    str(ood_dir),
                ]
                if greedy:
                    cmd.append("--greedy")
                if ood_max_tokens is not None:
                    cmd.extend(["--max_tokens", str(ood_max_tokens)])
                print(f"[suite] Running ood_gate: {ood_tasks} ...", flush=True)
                subprocess.run(cmd, check=True, cwd="/workspace")
                results["outputs"]["ood_gate"] = json.loads(
                    (ood_dir / "ood_gate_summary.json").read_text(encoding="utf-8")
                )
                results["timings_s"]["ood_gate"] = round(time.monotonic() - ts, 1)
                artifacts_volume.commit()

        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            results["total_wall_s"] = round(time.monotonic() - t0, 1)
            suite_path = out_dir / "suite_summary.json"
            suite_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            artifacts_volume.commit()
            hf_cache_volume.commit()

    return results


@app.local_entrypoint()
def main(
    run_name: str = "000-base-suite",
    tasks: str = "dualdb_single,dualdb_interactive,mmlu_pro,ifbench,bird_mini_dev,spider2_lite",
    model: str = DEFAULT_MODEL,
    lora_path: Optional[str] = None,
    seeds: str = "42,123,456",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_workers: int = 32,
    train_k8_seeds: str = "101,102,103,104,105,106,107,108",
    train_k8_temperature: float = 0.8,
    limit: Optional[int] = None,
    ood_tasks: str = "mmlu_pro,ifbench,gpqa_diamond,aime25,livecodebench",
    ood_sizes: str = "",
    ood_max_tokens: Optional[int] = None,
    ood_task_max_tokens: str = "",
    greedy: bool = False,
    local_output: Optional[str] = None,
    train_dataset: str = DEFAULT_TRAIN_DATASET,
    eval_dataset: str = DEFAULT_EVAL_DATASET,
    eval_cache_dir: str = DEFAULT_EVAL_CACHE_DIR,
) -> None:
    report = run_eval_suite.remote(
        run_name=run_name,
        tasks=tasks,
        model=model,
        lora_path=lora_path,
        seeds=seeds,
        temperature=temperature,
        max_tokens=max_tokens,
        max_workers=max_workers,
        train_k8_seeds=train_k8_seeds,
        train_k8_temperature=train_k8_temperature,
        limit=limit,
        ood_tasks=ood_tasks,
        ood_sizes=ood_sizes,
        ood_max_tokens=ood_max_tokens,
        ood_task_max_tokens=ood_task_max_tokens,
        greedy=greedy,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        eval_cache_dir=eval_cache_dir,
    )
    if local_output:
        out_path = Path(local_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved local suite report -> {out_path}")

    print("\n=== SUITE TIMINGS (s) ===")
    print(json.dumps(report.get("timings_s", {}), indent=2))
    print(f"Total wall time: {report.get('total_wall_s')}s")
