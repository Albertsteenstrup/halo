"""Train, merge or CPU-test the ft-mistral Halo 1.3.0 recipes on Modal (H100, H200 or 4xH100).

Runs Halo's training scripts and the `competition_ft` entry points in the public Halo Hopper image, with this
checkout's `competition_ft/` mounted at `/workspace/competition_ft`; checkpoints go to the artifacts volume.
    modal run competition_ft/modal/modal_train.py --method self_distill --seed 1001 --report-to none
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "halo-ft-mistral-train"
HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ARTIFACTS_VOLUME_NAME = os.environ.get("HALO_ARTIFACTS_VOLUME", "halo-dualdb-artifacts")
HF_CACHE_VOLUME_NAME = os.environ.get("HALO_HF_CACHE_VOLUME", "halo-hf-cache")
HF_SECRET_NAME = os.environ.get("HALO_HF_SECRET", "huggingface-secret")
WANDB_SECRET_NAME = os.environ.get("HALO_WANDB_SECRET", "wandb-secret")
# From the environment of `modal run`, set in the image env; with no entity, W&B uses the API key's default one.
WANDB_PROJECT = os.environ.get("WANDB_PROJECT") or "halo-ft-mistral"
WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "")

METHOD_SCRIPTS: Dict[str, str] = {
    "sft": "scripts/training/sft.py",
    "scoped_sft": "competition_ft/run_scoped_sft.py",
    "scoped_grpo": "competition_ft/run_scoped_grpo.py",
    "self_distill": "scripts/training/distillation/self_distill.py",
    "offline_grpo": "scripts/training/grpo/offline.py",
    "null_lit_grpo": "competition_ft/run_null_lit_offline_grpo.py",
    "smpo": "scripts/training/preference/smpo.py",
}
DEFAULT_CONFIGS: Dict[str, str] = {
    "sft": "competition_ft/configs/sft-ministral3-8b-lora.yaml",
    "scoped_sft": "competition_ft/configs/pilot-c-scoped-sft.yaml",
    "scoped_grpo": "competition_ft/configs/027a-scoped-lit-dapo.yaml",
    "self_distill": "competition_ft/configs/diag-opsd-ministral3-8b-lora.yaml",
    "offline_grpo": "competition_ft/configs/hybspec-offline-grpo-ministral3-8b.yaml",
    "null_lit_grpo": "competition_ft/configs/hybspec-offline-grpo-ministral3-8b.yaml",
    "smpo": "competition_ft/configs/hybspec-smpo-ministral3-8b.yaml",
}
VERBATIM_BASE_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tekken.json",
    "chat_template.jinja",
    "processor_config.json",
    "generation_config.json",
    "SYSTEM_PROMPT.txt",
)

# In the container Modal imports this file from /root/, and the local mounts below are not read there.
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

hopper_image = (
    modal.Image.from_registry(HOPPER_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "WANDB_PROJECT": WANDB_PROJECT,
            **({"WANDB_ENTITY": WANDB_ENTITY} if WANDB_ENTITY else {}),
            "HF_HOME": "/cache/huggingface",
            "HF_DATASETS_CACHE": "/cache/huggingface/datasets",
            "TMPDIR": "/cache/tmp",
            "HALO_DATA_ROOT": "/cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "competition_ft"),
        remote_path="/workspace/competition_ft",
        ignore=["__pycache__", "*.pyc", ".pytest_cache"],
    )
)

# The whole checkout at /code, to run its CPU tests inside the Halo 1.3.0 image.
pytest_image = hopper_image.add_local_dir(
    str(REPO_ROOT),
    remote_path="/code",
    ignore=[".git", ".git/**", "__pycache__", "*.pyc", ".pytest_cache", ".apostil*"],
)


def _resolve_halo_script(method: str) -> tuple[Path, Path]:
    """The Halo checkout in the container and the entry script of `method`; raises when either is missing."""
    if method not in METHOD_SCRIPTS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {sorted(METHOD_SCRIPTS)}")
    rel = METHOD_SCRIPTS[method]
    for root in (Path(os.environ.get("HALO_ROOT", "")), Path("/workspace"), Path("/halo"), Path("/app")):
        if not str(root):
            continue
        cand = root / rel
        if cand.is_file():
            return root, cand
    raise FileNotFoundError(f"Could not locate Halo script `{rel}` in container.")


def _resolve_container_path(path_str: str) -> str:
    """`path_str` under /workspace when it is relative and exists there; anything else (an HF dataset id) unchanged."""
    path = Path(path_str)
    if path.is_absolute():
        return path_str
    in_workspace = Path("/workspace") / path
    return str(in_workspace) if in_workspace.exists() else path_str


def _prepare_runtime_config(
    config_path: str,
    dataset_override: Optional[str],
    run_name: str,
    model_override: Optional[str] = None,
    report_to: str = "wandb",
) -> str:
    """Write a copy of the config with the fields Halo's parser refuses on the CLI (`dataset`) set; return its path."""
    import yaml  # noqa: PLC0415  # only the Halo image is sure to have PyYAML, not the machine that runs `modal run`

    src = Path(config_path)
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {src}")
    dataset = dataset_override or cfg.get("dataset")
    if isinstance(dataset, str):
        cfg["dataset"] = _resolve_container_path(dataset)
    if model_override:
        cfg["model_name_or_path"] = model_override
    cfg["project_name"] = WANDB_PROJECT
    cfg["report_to"] = report_to

    out_cfg = Path(f"/tmp/{run_name}_config.yaml")
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out_cfg)


def _execute_training(
    method: str,
    config: str,
    run_name: str,
    dataset: Optional[str],
    model_override: Optional[str],
    output_dir: Optional[str],
    seed: int,
    report_to: str,
    extra_args: str,
    nproc_per_node: int = 1,
    muon_nokernel: bool = False,
    lit_density: float = 0.0,
    lit_seed: int = 42,
) -> Dict[str, Any]:
    if lit_density > 0.0 and method not in ("scoped_sft", "scoped_grpo"):
        raise ValueError(
            f"--lit-density={lit_density} is only supported with --method scoped_sft or scoped_grpo"
        )
    if report_to.strip().lower() == "wandb" and not os.environ.get("WANDB_API_KEY"):
        print("[train] WANDB_API_KEY is not set in the container: training with report_to=none", flush=True)
        report_to = "none"
    halo_root, script_path = _resolve_halo_script(method)
    resolved_config_src = _resolve_container_path(config)
    runtime_config = _prepare_runtime_config(
        resolved_config_src,
        dataset_override=dataset,
        run_name=run_name,
        model_override=model_override,
        report_to=report_to,
    )
    resolved_out = output_dir or f"/vol/checkpoints/{run_name}"
    Path(resolved_out).mkdir(parents=True, exist_ok=True)
    Path("/cache/tmp").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")
    if report_to.strip().lower() == "none":
        env["WANDB_MODE"] = "disabled"
        env.pop("WANDB_API_KEY", None)
        env.pop("WANDB_ENTITY", None)

    if method in ("scoped_sft", "scoped_grpo"):
        entry_args = [str(script_path)]
        if lit_density > 0.0:
            entry_args.extend([f"--lit-density={lit_density}", f"--lit-seed={lit_seed}"])
        if muon_nokernel:
            entry_args.append("--muon-nokernel")
    elif muon_nokernel:
        wrapper_path = halo_root / "competition_ft" / "run_muon_nokernel.py"
        if not wrapper_path.is_file():
            wrapper_path = Path("/workspace/competition_ft/run_muon_nokernel.py")
        if not wrapper_path.is_file():
            raise FileNotFoundError("Could not locate `competition_ft/run_muon_nokernel.py` in container.")
        entry_args = [str(wrapper_path), "--halo-script", str(script_path)]
    else:
        entry_args = [str(script_path)]

    cmd: List[str] = [
        "torchrun",
        f"--nproc_per_node={nproc_per_node}",
        *entry_args,
        runtime_config,
        f"--output_dir={resolved_out}",
        f"--seed={seed}",
        f"--run_name={run_name}",
    ]
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))

    print(f"[train] Launching Halo {method} ({run_name}): {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True, cwd=str(halo_root), env=env)
    finally:
        artifacts_volume.commit()
        hf_cache_volume.commit()

    saved_files = sorted(p.name for p in Path(resolved_out).iterdir()) if Path(resolved_out).exists() else []
    return {
        "method": method,
        "run_name": run_name,
        "config": resolved_config_src,
        "output_dir": resolved_out,
        "saved_files": saved_files[:30],
        "report_to": report_to,
        "muon_nokernel": muon_nokernel,
        "lit_density": lit_density,
        "volume": ARTIFACTS_VOLUME_NAME,
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    timeout=14400,
    volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME), modal.Secret.from_name(WANDB_SECRET_NAME)],
)
def train_h100(
    method: str,
    config: str,
    run_name: str,
    dataset: Optional[str] = None,
    model_override: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    report_to: str = "wandb",
    extra_args: str = "",
    muon_nokernel: bool = False,
    lit_density: float = 0.0,
    lit_seed: int = 42,
) -> Dict[str, Any]:
    return _execute_training(
        method=method,
        config=config,
        run_name=run_name,
        dataset=dataset,
        model_override=model_override,
        output_dir=output_dir,
        seed=seed,
        report_to=report_to,
        extra_args=extra_args,
        muon_nokernel=muon_nokernel,
        lit_density=lit_density,
        lit_seed=lit_seed,
    )


@app.function(
    image=hopper_image,
    gpu="H200",
    timeout=14400,
    volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME), modal.Secret.from_name(WANDB_SECRET_NAME)],
)
def train_h200(
    method: str,
    config: str,
    run_name: str,
    dataset: Optional[str] = None,
    model_override: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    report_to: str = "wandb",
    extra_args: str = "",
    muon_nokernel: bool = False,
    lit_density: float = 0.0,
    lit_seed: int = 42,
) -> Dict[str, Any]:
    return _execute_training(
        method=method,
        config=config,
        run_name=run_name,
        dataset=dataset,
        model_override=model_override,
        output_dir=output_dir,
        seed=seed,
        report_to=report_to,
        extra_args=extra_args,
        muon_nokernel=muon_nokernel,
        lit_density=lit_density,
        lit_seed=lit_seed,
    )


@app.function(
    image=hopper_image,
    gpu="H100:4",
    timeout=14400,
    volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME), modal.Secret.from_name(WANDB_SECRET_NAME)],
)
def train_4xh100(
    method: str,
    config: str,
    run_name: str,
    dataset: Optional[str] = None,
    model_override: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    report_to: str = "wandb",
    extra_args: str = "",
    muon_nokernel: bool = False,
    lit_density: float = 0.0,
    lit_seed: int = 42,
) -> Dict[str, Any]:
    return _execute_training(
        method=method,
        config=config,
        run_name=run_name,
        dataset=dataset,
        model_override=model_override,
        output_dir=output_dir,
        seed=seed,
        report_to=report_to,
        extra_args=extra_args,
        nproc_per_node=4,
        muon_nokernel=muon_nokernel,
        lit_density=lit_density,
        lit_seed=lit_seed,
    )


def copy_verbatim_base_tokenizer_files(base_dir: Path, out_path: Path) -> List[str]:
    """Copy exact base tokenizer/template/config sidecars byte-for-byte without `save_pretrained()` mutation."""
    out_path.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    for fname in VERBATIM_BASE_TOKENIZER_FILES:
        src = base_dir / fname
        if src.is_file():
            shutil.copyfile(src, out_path / fname)
            copied.append(fname)
    for forbidden_name in ("params.json", *(p.name for p in out_path.glob("consolidated*.safetensors"))):
        forbidden = out_path / forbidden_name
        if forbidden.exists():
            forbidden.unlink()
    return copied


def _resolve_adapter_base_revision(adapter_dir: str, base_model: str) -> Optional[str]:
    """Read pinned `revision` from `adapter_config.json` when it matches `base_model`."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if cfg.get("base_model_name_or_path") == base_model:
        rev = cfg.get("revision")
        return str(rev) if rev else None
    return None


@app.function(
    image=hopper_image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def merge_lora_to_bf16(
    adapter_dir: str,
    output_dir: str,
    base_model: str = DEFAULT_BASE_MODEL,
    push_private_repo: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge an LM-only LoRA adapter into Ministral-3 BF16 weights and optionally upload to a PRIVATE HF repo.

    Runs Halo's own `scripts/after_training/merge_peft_adapters.py --streaming`: it folds the adapter shard by shard
    into the base at the revision `adapter_config.json` records, so the output keeps the hub's key layout, the
    Pixtral vision tower and the projector bit for bit. Afterwards it unconditionally copies the pinned base
    tokenizer/template/config files byte-for-byte (never calling `tokenizer.save_pretrained()`).
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # installed in the Halo image only

    out_path = Path(output_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        "python3",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        adapter_dir,
        "--output_dir",
        str(out_path),
        "--streaming",
    ]
    print(f"[merge] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd="/workspace", env=env)
    # Overwrite any save_pretrained()-mutated tokenizer/template files with verbatim base hub bytes.
    # params.json / consolidated*.safetensors stay out: they would offer vLLM a second (Mistral-format) weight route.
    base_path = Path(base_model)
    if base_path.is_dir():
        base_dir = base_path
    else:
        base_revision = _resolve_adapter_base_revision(adapter_dir, base_model)
        base_dir = Path(
            snapshot_download(
                base_model,
                revision=base_revision,
                allow_patterns=list(VERBATIM_BASE_TOKENIZER_FILES),
            )
        )
    copied_files = copy_verbatim_base_tokenizer_files(base_dir, out_path)
    print(f"[merge] Verbatim copied ({len(copied_files)}): {copied_files}", flush=True)
    print(f"[merge] Files: {sorted(p.name for p in out_path.iterdir())}", flush=True)
    artifacts_volume.commit()

    pushed_url = None
    if push_private_repo:
        from huggingface_hub import HfApi  # noqa: PLC0415  # installed in the Halo image only

        api = HfApi()
        api.create_repo(repo_id=push_private_repo, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(push_private_repo).private:
            raise RuntimeError(f"{push_private_repo} exists and is public; refusing to upload")
        print(f"[merge] Uploading merged BF16 model to PRIVATE HF repo {push_private_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(out_path),
            repo_id=push_private_repo,
            repo_type="model",
            commit_message=f"Upload private merged Stage-1 checkpoint from {adapter_dir}",
        )
        pushed_url = f"https://huggingface.co/{push_private_repo}"

    return {
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "output_dir": str(out_path),
        "verbatim_copied_files": copied_files,
        "pushed_private_repo": pushed_url,
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": artifacts_volume, "/cache": hf_cache_volume},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_skillvec_merge(
    candidates: List[str],
    output_dir: str,
    base_model: str = DEFAULT_BASE_MODEL,
    weights: Optional[List[float]] = None,
    merge_mode: str = "skillvec",
    energy_threshold: float = 0.90,
    remove_base_input_k: int = 0,
    extra_args: str = "",
) -> Dict[str, Any]:
    """Run Stage-3 SkillVec Subspace Consensus Merge directly on `/vol/checkpoints/...` BF16 checkpoints."""
    cand_list = [str(c).strip() for c in candidates if str(c).strip()]
    if not cand_list:
        raise ValueError("run_skillvec_merge requires at least one candidate checkpoint path.")
    if merge_mode not in ("skillvec", "task_arithmetic"):
        raise ValueError(f"Unsupported merge_mode {merge_mode!r}; expected 'skillvec' or 'task_arithmetic'.")
    if weights is not None and len(weights) != len(cand_list):
        raise ValueError(f"weights length ({len(weights)}) must match candidates length ({len(cand_list)}).")

    base_path = Path(base_model)
    if base_path.is_dir():
        resolved_base = str(base_path)
    else:
        from huggingface_hub import snapshot_download  # noqa: PLC0415  # installed in the Halo image only

        print(f"[skillvec_merge] Resolving base model {base_model!r} in /cache/huggingface ...", flush=True)
        resolved_base = snapshot_download(
            base_model,
            ignore_patterns=["consolidated.safetensors", "params.json"],
        )
        hf_cache_volume.commit()

    resolved_base_path = Path(resolved_base)
    index_file = resolved_base_path / "model.safetensors.index.json"
    if index_file.is_file():
        print(f"[skillvec_merge] Base shard index verified: {index_file}", flush=True)
    elif (resolved_base_path / "model.safetensors").is_file() or list(resolved_base_path.glob("*.safetensors")):
        print(f"[skillvec_merge] Base safetensors verified in: {resolved_base_path}", flush=True)
    else:
        raise FileNotFoundError(
            f"Resolved base model directory {resolved_base_path} has no model.safetensors.index.json or "
            ".safetensors files."
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    Path("/cache/tmp").mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"/workspace:{env.get('PYTHONPATH', '')}".rstrip(":")

    cmd: List[str] = [
        "python3",
        "-m",
        "competition_ft.skillvec_merge",
        "--base",
        resolved_base,
        "--candidates",
        *cand_list,
        "--mode",
        merge_mode,
        "--energy-threshold",
        str(energy_threshold),
        "--remove-base-input-k",
        str(remove_base_input_k),
        "--out",
        str(out_path),
        "--device",
        "cuda",
    ]
    if weights is not None:
        cmd.extend(["--weights", *[str(w) for w in weights]])
    if extra_args.strip():
        cmd.extend(shlex.split(extra_args))

    print(f"[skillvec_merge] Launching: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True, cwd="/workspace", env=env)
    finally:
        artifacts_volume.commit()
        hf_cache_volume.commit()

    saved_files = sorted(p.name for p in out_path.iterdir()) if out_path.exists() else []
    manifest_summary = None
    manifest_path = out_path / "skillvec_manifest.json"
    if manifest_path.is_file():
        manifest_summary = json.loads(manifest_path.read_text(encoding="utf-8")).get("summary")

    return {
        "method": "skillvec_merge",
        "base_model": base_model,
        "resolved_base": resolved_base,
        "candidates": cand_list,
        "weights": weights,
        "merge_mode": merge_mode,
        "energy_threshold": energy_threshold,
        "remove_base_input_k": remove_base_input_k,
        "output_dir": str(out_path),
        "saved_files": saved_files[:30],
        "summary": manifest_summary,
        "volume": ARTIFACTS_VOLUME_NAME,
    }


@app.function(
    image=pytest_image,
    cpu=4,
    memory=8192,
    timeout=900,
)
def run_halo_cpu_pytest(
    targets: str = "tests/cpu/grpo/test_gdpo_advantages.py tests/cpu/conventions",
) -> Dict[str, Any]:
    """Run the checkout's CPU tests `targets` inside the Halo 1.3.0 image; raises when pytest fails."""
    env = dict(os.environ)
    env["PYTHONPATH"] = "/code"
    cmd = ["pytest", "-m", "cpu", *shlex.split(targets), "-q", "-rfE"]
    print(f"[pytest] Running in /code: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/code", env=env, capture_output=True, text=True)
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed with exit code {proc.returncode}")
    return {"returncode": proc.returncode, "summary": proc.stdout.splitlines()[-5:]}


@app.local_entrypoint()
def main(
    method: str = "sft",
    config: Optional[str] = None,
    run_name: Optional[str] = None,
    dataset: Optional[str] = None,
    model_override: Optional[str] = None,
    output_dir: Optional[str] = None,
    seed: int = 42,
    report_to: str = "wandb",
    gpu: str = "H100",
    extra_args: str = "",
    adapter_dir: Optional[str] = None,
    push_private_repo: Optional[str] = None,
    base_model: Optional[str] = None,
    candidates: Optional[str] = None,
    weights: Optional[str] = None,
    merge_mode: str = "skillvec",
    remove_base_input_k: int = 0,
    energy_threshold: float = 0.90,
    muon_nokernel: bool = False,
    lit_density: float = 0.0,
    lit_seed: int = 42,
) -> None:
    if method == "cpu_pytest":
        res = run_halo_cpu_pytest.remote(targets=extra_args) if extra_args.strip() else run_halo_cpu_pytest.remote()
        print(f"CPU pytest passed: {res}")
        return

    if method == "merge_lora":
        if not adapter_dir or not output_dir:
            raise SystemExit("merge_lora requires --adapter-dir and --output-dir")
        res = merge_lora_to_bf16.remote(
            adapter_dir=adapter_dir,
            output_dir=output_dir,
            base_model=base_model or model_override or DEFAULT_BASE_MODEL,
            push_private_repo=push_private_repo,
        )
        print(f"Merge completed: {res}")
        return

    if method == "skillvec_merge":
        if not candidates or not output_dir:
            raise SystemExit("skillvec_merge requires --candidates and --output-dir")
        cand_list = [c.strip() for c in candidates.split(",") if c.strip()]
        if not cand_list:
            raise SystemExit("skillvec_merge requires at least one candidate path in --candidates")
        weight_list: Optional[List[float]] = None
        if weights and weights.strip():
            weight_list = [float(w.strip()) for w in weights.split(",") if w.strip()]
            if len(weight_list) != len(cand_list):
                raise SystemExit(
                    f"--weights count ({len(weight_list)}) must match --candidates count ({len(cand_list)})"
                )
        res = run_skillvec_merge.remote(
            candidates=cand_list,
            output_dir=output_dir,
            base_model=base_model or model_override or DEFAULT_BASE_MODEL,
            weights=weight_list,
            merge_mode=merge_mode,
            energy_threshold=energy_threshold,
            remove_base_input_k=remove_base_input_k,
            extra_args=extra_args,
        )
        print(f"SkillVec merge completed: {res}")
        return

    if method not in METHOD_SCRIPTS:
        raise SystemExit(f"Unsupported --method {method!r}")
    resolved_config = config or DEFAULT_CONFIGS[method]
    resolved_run = run_name or f"{method}-ministral3-8b-seed{seed}"

    gpu_upper = gpu.strip().upper()
    if gpu_upper == "H100":
        fn = train_h100
    elif gpu_upper == "H200":
        fn = train_h200
    elif gpu_upper in ("4XH100", "H100:4"):
        fn = train_4xh100
    else:
        raise SystemExit(f"Unsupported --gpu {gpu!r}; use H100, H200, or 4xH100.")

    result = fn.remote(
        method=method,
        config=resolved_config,
        run_name=resolved_run,
        dataset=dataset,
        model_override=model_override,
        output_dir=output_dir,
        seed=seed,
        report_to=report_to,
        extra_args=extra_args,
        muon_nokernel=muon_nokernel,
        lit_density=lit_density,
        lit_seed=lit_seed,
    )
    print(f"Training completed: {result}", file=sys.stdout)
