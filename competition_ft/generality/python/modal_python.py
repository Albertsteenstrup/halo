"""Generate and grade the 044 Python rollouts, MBPP rehearsal answers and held-out evals on Modal.

vLLM generates on an H100 with no secret mounted. Every model completion is graded in a separate CPU container with
`block_network=True` and no secret or volume, each answer in a fresh subprocess with CPU, memory and file-size
limits (`check.py`). Modes can be joined with commas (`--mode rollouts,rehearsal`) to share one vLLM start.
From halo-private:
    uv run --no-project --python 3.12 --with modal==1.7.0 python -m modal run \
        competition_ft/generality/python/modal_python.py --mode eval [--lora-path /vol/checkpoints/<run>/checkpoint-<n>]
"""

from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import json
import random
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-ft-mistral-044-python"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE_VOLUME_NAME = "halo-hf-cache"
ARTIFACTS_VOLUME_NAME = "halo-dualdb-artifacts"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
CHAT_COMPLETIONS_URL = "http://127.0.0.1:8000/v1/chat/completions"
MAX_TOKENS = 1024
MAX_MODEL_LEN = 16384
MAX_LORA_RANK = 32
ROLLOUTS_PER_ITEM = 8
ROLLOUT_TEMPERATURE = 0.8
EVAL_TEMPERATURE = 0.2
EVAL_SEEDS = "42,123,456"
SERVER_SEED = 42
REHEARSAL_PROMPTS = 240
REHEARSAL_SEED = 42
MBPP = {"repo": "google-research-datasets/mbpp", "config": "full", "split": "train", "license": "CC-BY-4.0"}
GRADE_BATCH = 300

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from competition_ft.generality.python import check
    from competition_ft.generality.python.items import SYSTEM_PROMPT, write_jsonl

    DATA_DIR = Path(__file__).resolve().parents[4] / "data_v1" / "generality" / "python"
else:
    import check  # the container holds this file and check.py at /root/

app = modal.App(APP_NAME)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, version=2)
artifacts_volume = modal.Volume.from_name(ARTIFACTS_VOLUME_NAME, version=2)
CHECK_FILE = Path(__file__).with_name("check.py")

vllm_image = (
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
    .add_local_file(CHECK_FILE, "/root/check.py")
)
cpu_image = modal.Image.debian_slim(python_version="3.12").add_local_file(CHECK_FILE, "/root/check.py")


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


def _complete(req: dict[str, Any], model: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": req["messages"],
        "n": 1,
        "temperature": req["temperature"],
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "seed": req["seed"],
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(3):
        try:
            http = urllib.request.Request(
                CHAT_COMPLETIONS_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
            )
            body = json.loads(opener.open(http, timeout=900).read())
            choice = body["choices"][0]
            return {
                "key": req["key"],
                "text": choice["message"]["content"] or "",
                "finish_reason": choice["finish_reason"],
                "completion_tokens": body["usage"]["completion_tokens"],
            }
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


@app.function(
    image=vllm_image,
    gpu="H100",
    cpu=8,
    timeout=3600,
    volumes={"/cache": hf_cache_volume, "/vol": artifacts_volume},
)
def generate(requests_jsonl: str, lora_path: str = "", concurrency: int = 128) -> str:
    """Serve the base model (plus the LoRA at `lora_path`, if given) and answer every request once."""
    requests = [json.loads(line) for line in requests_jsonl.splitlines() if line.strip()]
    cmd = ["vllm", "serve", BASE_MODEL, "--host", "127.0.0.1", "--port", "8000", "--max-model-len",
           str(MAX_MODEL_LEN), "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.90",
           "--seed", str(SERVER_SEED)]
    model = BASE_MODEL
    if lora_path:
        if not (Path(lora_path) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"No adapter_config.json under {lora_path} on volume {ARTIFACTS_VOLUME_NAME}")
        cmd += ["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--lora-modules", f"adapter={lora_path}"]
        model = "adapter"
    proc = subprocess.Popen(cmd)
    try:
        _wait_healthy(proc)
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(functools.partial(_complete, model=model), requests))
    finally:
        proc.terminate()
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)


@app.function(image=cpu_image, cpu=8, memory=8192, timeout=1800, block_network=True)
def grade(jobs_jsonl: str) -> str:
    """Grade model completions; no network, no secret, no volume. Each answer runs in its own limited subprocess."""
    jobs = [json.loads(line) for line in jobs_jsonl.splitlines() if line.strip()]

    def one(job: dict[str, Any]) -> dict[str, Any]:
        code = check.extract_code(job["text"], job["entry_point"])
        return {"key": job["key"], "result": check.run_tests(job, code)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        return "".join(json.dumps(r) + "\n" for r in pool.map(one, jobs))


@app.function(image=cpu_image, timeout=600)
def fetch_mbpp() -> str:
    """The MBPP split as JSON rows plus the Hub revision it came from (public data, no token)."""
    def get(url: str) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"})
        return json.loads(urllib.request.urlopen(req, timeout=60).read())

    revision = get(f"https://huggingface.co/api/datasets/{MBPP['repo']}")["sha"]
    rows: list[dict[str, Any]] = []
    total = None
    while total is None or len(rows) < total:
        page = get(
            f"https://datasets-server.huggingface.co/rows?dataset={MBPP['repo'].replace('/', '%2F')}"
            f"&config={MBPP['config']}&split={MBPP['split']}&offset={len(rows)}&length=100"
        )
        total = page["num_rows_total"]
        rows += [r["row"] for r in page["rows"]]
    return json.dumps({"revision": revision, "rows": rows})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _messages(user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _grade_all(jobs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    batches = ["".join(json.dumps(j) + "\n" for j in jobs[i : i + GRADE_BATCH]) for i in range(0, len(jobs), GRADE_BATCH)]
    graded: dict[str, dict[str, Any]] = {}
    for text in grade.map(batches):
        for line in text.splitlines():
            rec = json.loads(line)
            graded[rec["key"]] = rec["result"]
    return graded


def _job(key: str, item: dict[str, Any], text: str) -> dict[str, Any]:
    return {"key": key, "id": item["id"], "entry_point": item["entry_point"], "tests": item["tests"], "text": text}


def _breakdown(records: list[dict[str, Any]]) -> dict[str, Any]:
    def rates(rs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rs),
            "pass_rate": round(sum(r["result"]["passed_all"] for r in rs) / len(rs), 4),
            "mean_test_fraction": round(sum(r["result"]["n_passed"] / r["result"]["n_tests"] for r in rs) / len(rs), 4),
        }

    groups: dict[str, dict[str, list[dict[str, Any]]]] = {"family": defaultdict(list), "difficulty": defaultdict(list)}
    for r in records:
        groups["family"][r["family"]].append(r)
        groups["difficulty"][r["difficulty"]].append(r)
    return {
        **rates(records),
        "by_family": {k: rates(v) for k, v in sorted(groups["family"].items())},
        "by_difficulty": {k: rates(v) for k, v in sorted(groups["difficulty"].items())},
        "failure_categories": dict(Counter(r["result"]["category"] or "pass" for r in records).most_common()),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in records).most_common()),
    }


def _eval_requests(items: list[dict[str, Any]], seeds: list[int], tag: str) -> list[dict[str, Any]]:
    return [
        {"key": f"{tag}|{seed}|{item['id']}", "messages": _messages(item["prompt"]), "temperature": EVAL_TEMPERATURE,
         "seed": seed}
        for seed in seeds
        for item in items
    ]


def _eval_report(items: list[dict[str, Any]], seeds: list[int], tag: str, gen: dict, graded: dict) -> tuple[dict, list]:
    records = []
    for seed in seeds:
        for item in items:
            key = f"{tag}|{seed}|{item['id']}"
            records.append(
                {"seed": seed, "id": item["id"], "family": item["family"], "difficulty": item["difficulty"],
                 "text": gen[key]["text"], "finish_reason": gen[key]["finish_reason"], "result": graded[key]}
            )
    per_seed = {str(s): _breakdown([r for r in records if r["seed"] == s]) for s in seeds}
    report = {
        "n_items": len(items),
        "per_seed": per_seed,
        "mean_over_seeds": {
            k: round(sum(v[k] for v in per_seed.values()) / len(seeds), 4) for k in ("pass_rate", "mean_test_fraction")
        },
    }
    return report, records


@app.local_entrypoint()
def main(
    mode: str = "eval",
    lora_path: str = "",
    seeds: str = EVAL_SEEDS,
    train_sample: int = 0,
    items: str = "",
    local_output: str = "",
    label: str = "",
    generations: str = "",
) -> None:
    """`--generations` reloads the raw completions a previous run saved instead of generating again."""
    modes = set(mode.split(","))
    if not modes <= {"rollouts", "rehearsal", "eval"}:
        raise SystemExit(f"--mode takes rollouts, rehearsal and eval joined by commas, got {mode!r}")
    run = label or ("-".join(Path(lora_path).parts[-2:]) if lora_path else "base")
    requests: list[dict[str, Any]] = []
    train = _read_jsonl(DATA_DIR / "train_items.jsonl")
    if "rollouts" in modes:
        requests += [
            {"key": f"roll|{j}|{item['id']}", "messages": _messages(item["prompt"]),
             "temperature": ROLLOUT_TEMPERATURE, "seed": SERVER_SEED + j}
            for item in train
            for j in range(ROLLOUTS_PER_ITEM)
        ]
    if "rehearsal" in modes:
        mbpp = json.loads(fetch_mbpp.remote())
        rows = sorted(mbpp["rows"], key=lambda r: r["task_id"])
        picked = random.Random(REHEARSAL_SEED).sample(rows, REHEARSAL_PROMPTS)
        prompts = {
            f"mbpp_{r['task_id']}": r["text"] + "\nYour code should pass these tests:\n\n" + "\n".join(r["test_list"])
            for r in picked
        }
        requests += [
            {"key": f"reh|0|{pid}", "messages": _messages(text), "temperature": 0.0, "seed": SERVER_SEED}
            for pid, text in prompts.items()
        ]
    eval_seeds = [int(s) for s in seeds.split(",")]
    if "eval" in modes:
        items_path = Path(items) if items else DATA_DIR / "heldout.jsonl"
        heldout = _read_jsonl(items_path)
        requests += _eval_requests(heldout, eval_seeds, "eval")
        per_family = train_sample // len({i["family"] for i in train}) if train_sample else 0
        sample = [i for i in train if int(i["id"].rsplit("_", 1)[1]) < per_family]
        requests += _eval_requests(sample, eval_seeds, "train")

    if generations:
        text = Path(generations).read_text(encoding="utf-8")
    else:
        print(f"generating {len(requests)} completions (lora={lora_path or 'none'})", flush=True)
        text = generate.remote("".join(json.dumps(r) + "\n" for r in requests), lora_path=lora_path)
        raw = DATA_DIR / "generations" / f"{'+'.join(sorted(modes))}_{run}.jsonl"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(text, encoding="utf-8")
        print(f"saved raw completions to {raw}", flush=True)
    gen = {rec["key"]: rec for rec in map(json.loads, text.splitlines())}
    if set(gen) != {r["key"] for r in requests}:
        raise ValueError("the completions do not match the requests of this mode")
    print(f"generated {len(gen)}; completion tokens {sum(r['completion_tokens'] for r in gen.values())}", flush=True)

    by_id = {"roll": {i["id"]: i for i in train}}
    by_id["train"] = by_id["roll"]
    by_id["eval"] = {i["id"]: i for i in heldout} if "eval" in modes else {}
    jobs = []
    for key, rec in gen.items():
        tag, _, item_id = key.split("|", 2)
        if tag in by_id:
            jobs.append(_job(key, by_id[tag][item_id], rec["text"]))
    graded = _grade_all(jobs)

    if "rollouts" in modes:
        out = []
        for item in train:
            keys = [f"roll|{j}|{item['id']}" for j in range(ROLLOUTS_PER_ITEM)]
            out.append(
                {"id": item["id"], "family": item["family"],
                 "completions": [{k: gen[key][k] for k in ("text", "finish_reason", "completion_tokens")} for key in keys],
                 "results": [graded[key] for key in keys]}
            )
        sha = write_jsonl(DATA_DIR / "rollouts.jsonl", out)
        hist = Counter(sum(r["passed_all"] for r in rec["results"]) for rec in out)
        print(f"rollouts.jsonl sha256 {sha}; items by pass count {dict(sorted(hist.items()))}")
    if "rehearsal" in modes:
        answers = [
            {"id": pid, "messages": _messages(text), "answer_text": gen[f"reh|0|{pid}"]["text"],
             "finish_reason": gen[f"reh|0|{pid}"]["finish_reason"]}
            for pid, text in prompts.items()
        ]
        sha = write_jsonl(DATA_DIR / "rehearsal_answers.jsonl", answers)
        meta = {**MBPP, "revision": mbpp["revision"], "rows_in_split": len(rows), "prompts_sampled": len(picked),
                "sample_seed": REHEARSAL_SEED, "model": BASE_MODEL, "temperature": 0.0, "max_tokens": MAX_TOKENS,
                "answers_sha256": sha}
        (DATA_DIR / "rehearsal_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"rehearsal_answers.jsonl sha256 {sha}; finish {dict(Counter(a['finish_reason'] for a in answers))}")
    if "eval" in modes:
        report, records = _eval_report(heldout, eval_seeds, "eval", gen, graded)
        result = {
            "label": run,
            "lora_path": lora_path or None,
            "model": BASE_MODEL,
            "items_file": str(items_path),
            "items_sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
            "seeds": eval_seeds,
            "temperature": EVAL_TEMPERATURE,
            "max_tokens": MAX_TOKENS,
            "heldout": report,
        }
        if sample:
            result["train_sample"], train_records = _eval_report(sample, eval_seeds, "train", gen, graded)
            records += [{**r, "split": "train"} for r in train_records]
        out_path = Path(local_output) if local_output else DATA_DIR / "evals" / f"{run}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        write_jsonl(out_path.with_suffix(".records.jsonl"), records)
        summary = {k: result[k]["mean_over_seeds"] for k in ("heldout", "train_sample") if k in result}
        print(f"wrote {out_path}: {json.dumps(summary)}")
