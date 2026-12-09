"""Serve the base model or a LoRA adapter with vLLM on a Modal H100 for the 044 math domain (no training).

`--mode rollouts`: 8 samples per training item (T 0.8, seeds 101-108). `--mode rehearsal`: greedy answers to a seeded
sample of GSM8K train questions, downloaded in the container. `--mode hinted` (046): 4 samples (T 0.8, seeds 101-104)
per hint row of the strategy file, prompted as the training teacher sees it. `--mode eval`: the held-out items at eval
seeds 42, 123, 456 (T 0.2), scored in the container with check.py; `--train-sample N` adds N training items;
`--items-file` scores the rows of a JSONL file instead (e.g. MATH-500); `--max-tokens` sets the answer limit
(default 1,024). From the repo root:
    uv run --no-project --python 3.12 --with modal==1.7.0 python -m modal run competition_ft/generality/math/modal_math.py \
        --mode eval --lora-path /vol/checkpoints/<run>/checkpoint-<n> --local-output <file>.json
"""

from __future__ import annotations

import concurrent.futures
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

APP_NAME = "halo-ft-mistral-generality-math"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE_VOLUME_NAME = "halo-hf-cache"
ARTIFACTS_VOLUME_NAME = "halo-dualdb-artifacts"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER_NAME = "adapter"
CHAT_COMPLETIONS_URL = "http://127.0.0.1:8000/v1/chat/completions"
MAX_TOKENS = 1024
MAX_MODEL_LEN = 16384
SERVER_SEED = 42
ROLLOUT_SEEDS = tuple(range(101, 109))
ROLLOUT_TEMPERATURE = 0.8
EVAL_TEMPERATURE = 0.2
CONCURRENCY = 128

# The item code runs where `modal run` starts; the container holds this file and check.py, at /root/.
if modal.is_local():
    _HALO_PRIVATE = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_HALO_PRIVATE))
    from competition_ft.generality.math import check  # noqa: E402
    from competition_ft.generality.math.build_rows import (  # noqa: E402
        GSM8K,
        GSM8K_SAMPLE_SEED,
        GSM8K_SAMPLE_SIZE,
        HINTED_SEEDS,
        teacher_messages,
    )
    from competition_ft.generality.math.items import (  # noqa: E402
        FAMILIES,
        SYSTEM_PROMPT,
        build_items,
        prompt_messages,
    )

    DATA_DIR = _HALO_PRIVATE / "competition_ft" / "data" / "generality" / "math"
else:
    sys.path.insert(0, "/root")
    import math_check as check  # noqa: E402

app = modal.App(APP_NAME)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, version=2)
artifacts_volume = modal.Volume.from_name(ARTIFACTS_VOLUME_NAME, version=2)

image = (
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
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(str(Path(__file__).with_name("check.py")), "/root/math_check.py")
)
gpu_function = app.function(
    image=image, gpu="H100", timeout=3600, volumes={"/cache": hf_cache_volume, "/vol": artifacts_volume}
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


def _complete(job: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model": job["model"],
        "messages": job["messages"],
        "n": 1,
        "temperature": job["temperature"],
        "top_p": 1.0,
        "max_tokens": job.get("max_tokens", MAX_TOKENS),
        "seed": job["seed"],
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                CHAT_COMPLETIONS_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
            )
            choice = json.loads(opener.open(req, timeout=900).read())["choices"][0]
            return {"text": choice["message"]["content"] or "", "finish_reason": choice["finish_reason"]}
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


def _generate(jobs: list[dict[str, Any]], lora_path: str = "") -> list[dict[str, Any]]:
    """Boot `vllm serve` (with the adapter when `lora_path` is set), answer every job, stop the server."""
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        str(SERVER_SEED),
    ]
    model = BASE_MODEL
    if lora_path:
        if not Path(lora_path).is_dir():
            raise FileNotFoundError(f"No adapter directory at {lora_path} on the artifacts volume")
        cmd += ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"{ADAPTER_NAME}={lora_path}"]
        model = ADAPTER_NAME
    proc = subprocess.Popen(cmd)
    try:
        _wait_healthy(proc)
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            return list(pool.map(_complete, [{**job, "model": model} for job in jobs]))
    finally:
        proc.terminate()


@gpu_function
def rollouts(items_json: str, seeds: list[int] = list(ROLLOUT_SEEDS)) -> str:  # noqa: B006
    items = json.loads(items_json)
    jobs = [
        {"id": it["id"], "seed": s, "temperature": ROLLOUT_TEMPERATURE, "messages": it["messages"]}
        for it in items
        for s in seeds
    ]
    out = _generate(jobs)
    return "".join(
        json.dumps({"id": j["id"], "seed": j["seed"], **o}, ensure_ascii=False) + "\n"
        for j, o in zip(jobs, out, strict=False)
    )


@gpu_function
def rehearsal(source_json: str, system_prompt: str, n: int, seed: int) -> str:
    import pyarrow.parquet as pq  # noqa: PLC0415  # installed in the image only

    src = json.loads(source_json)
    path = Path("/tmp/gsm8k_train.parquet")
    urllib.request.urlretrieve(
        f"https://huggingface.co/datasets/{src['repo_id']}/resolve/{src['revision']}/{src['file']}", path
    )
    table = pq.read_table(path).to_pylist()
    picked = random.Random(seed).sample(range(len(table)), n)
    jobs = [
        {
            "id": f"gsm8k_train_{idx:05d}",
            "question": table[idx]["question"],
            "gold": table[idx]["answer"].split("####")[-1].strip(),
            "seed": SERVER_SEED,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": table[idx]["question"]},
            ],
        }
        for idx in picked
    ]
    out = _generate(jobs)
    keys = ("id", "question", "gold")
    return "".join(
        json.dumps(
            {**{k: j[k] for k in keys}, "answer_text": o["text"], "finish_reason": o["finish_reason"]},
            ensure_ascii=False,
        )
        + "\n"
        for j, o in zip(jobs, out, strict=False)
    )


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-seed exact and graded means, then by family and difficulty (pooled over seeds), parse failures."""
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {"family": defaultdict(list), "difficulty": defaultdict(list)}
    for rec in records:
        by_seed[rec["seed"]].append(rec)
        for key, group in groups.items():
            group[rec[key]].append(rec)
    per_seed = {
        str(seed): {
            "n": len(recs),
            "exact": _mean([r["correct"] for r in recs]),
            "graded": _mean([r["graded"] for r in recs]),
            "parse_failures": sum(r["category"] in ("no_answer", "unparsable") for r in recs),
            "truncated": sum(r["finish_reason"] == "length" for r in recs),
        }
        for seed, recs in sorted(by_seed.items())
    }
    summary: dict[str, Any] = {
        "items": len(records) // len(by_seed),
        "per_seed": per_seed,
        "exact_mean": _mean([s["exact"] for s in per_seed.values()]),
        "graded_mean": _mean([s["graded"] for s in per_seed.values()]),
        "parse_failures": sum(s["parse_failures"] for s in per_seed.values()),
        "truncated": sum(s["truncated"] for s in per_seed.values()),
        "categories": dict(Counter(r["category"] for r in records).most_common()),
    }
    for key, group in groups.items():
        summary[f"by_{key}"] = {
            name: {"exact": _mean([r["correct"] for r in recs]), "graded": _mean([r["graded"] for r in recs])}
            for name, recs in sorted(group.items())
        }
    return summary


@gpu_function
def evaluate(items_json: str, lora_path: str, seeds: list[int], max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    items = json.loads(items_json)
    jobs = [
        {"seed": s, "temperature": EVAL_TEMPERATURE, "max_tokens": max_tokens, "messages": it["messages"], "item": it}
        for s in seeds
        for it in items
    ]
    out = _generate([{k: v for k, v in j.items() if k != "item"} for j in jobs], lora_path)
    records = []
    for job, o in zip(jobs, out, strict=False):
        item = job["item"]
        records.append(
            {
                "id": item["id"],
                "split": item["split"],
                "family": item["family"],
                "difficulty": item["difficulty"],
                "seed": job["seed"],
                "answer": item["answer"],
                "finish_reason": o["finish_reason"],
                **check.score(item, o["text"]),
                "text": o["text"],
            }
        )
    splits = sorted({r["split"] for r in records})
    return {
        "summary": {split: _summarize([r for r in records if r["split"] == split]) for split in splits},
        "records": records,
    }


@app.local_entrypoint()
def main(
    mode: str = "eval",
    lora_path: str = "",
    seeds: str = "42,123,456",
    train_sample: int = 0,
    items_file: str = "",
    max_tokens: int = MAX_TOKENS,
    local_output: str = "",
) -> None:
    if mode == "rollouts":
        items = build_items("train")
        payload = [{"id": it["id"], "messages": prompt_messages(it["question"])} for it in items]
        text = rollouts.remote(json.dumps(payload))
        out = Path(local_output or DATA_DIR / "rollouts.jsonl")
        by_id = {it["id"]: it for it in items}
        passes: Counter[str] = Counter()
        for line in text.splitlines():
            rec = json.loads(line)
            passes[rec["id"]] += check.score(by_id[rec["id"]], rec["text"])["correct"]
        report = dict(sorted(Counter(passes[i] for i in by_id).items()))
    elif mode == "hinted":
        rows = [json.loads(line) for line in (DATA_DIR / "diag_math_rehearse.jsonl").read_text().splitlines()]
        payload = [{"id": r["id"], "messages": teacher_messages(r)} for r in rows if r["privileged_solution"]]
        text = rollouts.remote(json.dumps(payload, ensure_ascii=False), list(HINTED_SEEDS))
        out = Path(local_output or DATA_DIR / "hinted_answers.jsonl")
        by_id = {it["id"]: it for it in build_items("train")}
        passes: Counter[str] = Counter()
        for line in text.splitlines():
            rec = json.loads(line)
            passes[rec["id"]] += check.score(by_id[rec["id"]], rec["text"])["correct"]
        report = {
            "rows": len(payload),
            "correct_per_row": dict(sorted(Counter(passes[p["id"]] for p in payload).items())),
        }
    elif mode == "rehearsal":
        text = rehearsal.remote(json.dumps(GSM8K), SYSTEM_PROMPT, GSM8K_SAMPLE_SIZE, GSM8K_SAMPLE_SEED)
        out = Path(local_output or DATA_DIR / "rehearsal_answers.jsonl")
        report = dict(Counter(json.loads(line)["finish_reason"] for line in text.splitlines()))
    elif mode == "eval":
        train = build_items("train")
        per_family = -(-train_sample // len([f for f in FAMILIES.values() if f.split == "train"]))
        sample = [it for it in train if int(it["id"].rsplit("_", 1)[1]) < per_family][:train_sample]
        items = [{**it, "messages": prompt_messages(it["question"])} for it in build_items("heldout") + sample]
        if items_file:
            items = [json.loads(line) for line in Path(items_file).read_text(encoding="utf-8").splitlines() if line]
        seed_list = [int(s) for s in seeds.split(",") if s.strip()]
        items_json = json.dumps(items, ensure_ascii=False)
        result = evaluate.remote(items_json, lora_path, seed_list, max_tokens)
        result = {
            "model": BASE_MODEL,
            "lora_path": lora_path or None,
            "items_file": items_file or None,
            "seeds": seed_list,
            "temperature": EVAL_TEMPERATURE,
            "max_tokens": max_tokens,
            "items_sha256": hashlib.sha256(items_json.encode()).hexdigest(),
            **result,
        }
        name = lora_path.strip("/").replace("/vol/checkpoints/", "").replace("/", "_") if lora_path else "base"
        out = Path(local_output or DATA_DIR / "evals" / f"{name}.json")
        text = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
        report = result["summary"]
    else:
        raise SystemExit(f"--mode must be rollouts, rehearsal, hinted or eval, got {mode!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")  # noqa: T201
    print(json.dumps(report, indent=1))  # noqa: T201
