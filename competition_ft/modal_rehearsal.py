"""Rehearse the judges' rerun on Modal from a fresh clone: `run.command` at full length on the Halo 1.3.0 image, then
the manifest's vLLM line and `finetune.eval_command` on the base model, the published adapter and the adapter just
trained. Only a clean `git clone` of this repo is in the containers; the data and the adapter come from HuggingFace.
    git clone <repo url> /tmp/rehearsal && git -C /tmp/rehearsal checkout <commit>
    uv run --no-project --python 3.12 --with modal==1.7.0 python competition_ft/modal_rehearsal.py \
        --clone-dir /tmp/rehearsal --commit <commit> --hf-secret huggingface-secret
Python 3.12 locally, because the images run 3.12 and Modal refuses a serialized function from another version.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

import modal

HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CACHE_VOLUME_NAME = "halo-hf-cache"
ARTIFACTS_VOLUME_NAME = "halo-dualdb-artifacts"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REPO = "/repo"
VLLM_URL = "http://127.0.0.1:8000/v1"
SMOKE_TRAIN_ARGS = ["--max_steps=3", "--save_strategy=steps", "--save_steps=3"]
SMOKE_EVAL_ARGS = ["--limit", "20"]

COMMON_ENV = {"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": REPO}


def verify_clean_clone(clone_dir: Path, commit: str) -> None:
    """Raise unless `clone_dir` is a git checkout of `commit` with no local change, untracked or ignored file."""
    head = subprocess.run(["git", "-C", str(clone_dir), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    if not head.startswith(commit):
        raise SystemExit(f"{clone_dir} is at {head}, not {commit}")
    status = subprocess.run(["git", "-C", str(clone_dir), "status", "--porcelain", "--untracked-files=all", "--ignored"],
                            check=True, capture_output=True, text=True).stdout
    if status.strip():
        raise SystemExit(f"{clone_dir} is not a clean clone:\n{status}")


def read_manifest_value(clone_dir: Path, section: str, key: str) -> str:
    """The quoted value of `<section>.<key>` in the clone's manifest."""
    manifest = (clone_dir / "competition" / "submission.yaml").read_text(encoding="utf-8")
    body = manifest.split(f"\n{section}:\n", 1)[1]
    match = re.search(rf'^  {key}: "([^"]+)"', body, flags=re.MULTILINE)
    if match is None:
        raise SystemExit(f"{section}.{key} is empty in {clone_dir}/competition/submission.yaml")
    return match.group(1)


def read_notes_vllm_line(clone_dir: Path) -> list[str]:
    """The vLLM launch line that competition/SUBMISSION.md gives the judges, as argv, with $ADAPTER left in place."""
    text = (clone_dir / "competition" / "SUBMISSION.md").read_text(encoding="utf-8")
    match = re.search(r"^vllm serve .+$", text, flags=re.MULTILINE)
    if match is None:
        raise SystemExit(f"no line starting with 'vllm serve' in {clone_dir}/competition/SUBMISSION.md")
    return shlex.split(match.group(0))


def output_dir_of(train_cmd: list[str]) -> str:
    dirs = [arg.split("=", 1)[1] for arg in train_cmd if arg.startswith("--output_dir=")]
    if len(dirs) != 1:
        raise SystemExit(f"run.command must pass one --output_dir=: {shlex.join(train_cmd)}")
    return dirs[0]


def build_image(registry_uri: str, clone_dir: Path) -> modal.Image:
    return (
        modal.Image.from_registry(registry_uri)
        .entrypoint([])
        .run_commands(
            "ln -sf $(command -v python3) /usr/local/bin/python",
            f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
        )
        .env(COMMON_ENV)
        .add_local_dir(str(clone_dir), remote_path=REPO, ignore=[".git", ".git/**"])
    )


def run_logged(cmd: list[str]) -> None:
    print(f"[rehearsal] cwd={REPO} $ {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def train(cmd: list[str], keep_as: str) -> str:
    """Run the training command, then copy its last checkpoint to the artifacts volume; return that path."""
    run_logged(cmd)
    checkpoints = sorted(Path(output_dir_of(cmd)).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise RuntimeError(f"no checkpoint under {output_dir_of(cmd)}")
    target = Path("/vol") / keep_as
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(checkpoints[-1], target)
    modal.Volume.from_name(ARTIFACTS_VOLUME_NAME).commit()
    print(f"[rehearsal] kept {checkpoints[-1]} as {ARTIFACTS_VOLUME_NAME}:{target}", flush=True)
    return str(target)


def serve_and_eval(vllm_cmd: list[str], eval_cmds: dict[str, list[str]]) -> dict[str, dict]:
    """Start vLLM, run each eval command against it, and return each report's multiseed metrics by served name."""
    print(f"[rehearsal] cwd={REPO} $ {shlex.join(vllm_cmd)} &", flush=True)
    server = subprocess.Popen(vllm_cmd, cwd=REPO)
    try:
        deadline = time.monotonic() + 900
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {server.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("vLLM was not healthy within 900 s")
            time.sleep(3)
        metrics = {}
        for name, cmd in eval_cmds.items():
            report = f"/tmp/dualdb_eval/{name.replace('/', '__')}.json"
            run_logged(["env", f"VLLM_SERVER_URL={VLLM_URL}", *cmd, "--output", report])
            metrics[name] = json.loads(Path(report).read_text(encoding="utf-8"))["multiseed"]["metrics"]
        return metrics
    finally:
        server.terminate()
        server.wait(timeout=60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clone-dir", type=Path, required=True, help="Fresh git clone of this repo.")
    parser.add_argument("--commit", required=True, help="Commit the clone must be at.")
    parser.add_argument("--hf-secret", default=None,
                        help="Modal secret with HF_TOKEN, needed only while the dataset or adapter is private.")
    parser.add_argument("--smoke", action="store_true", help="3 training steps and 20 eval items: a check, not a result.")
    args = parser.parse_args(argv)

    clone_dir = args.clone_dir.resolve()
    verify_clean_clone(clone_dir, args.commit)
    train_cmd = shlex.split(read_manifest_value(clone_dir, "run", "command")) + (SMOKE_TRAIN_ARGS if args.smoke else [])
    adapter = read_manifest_value(clone_dir, "finetune", "checkpoint")
    eval_template = read_manifest_value(clone_dir, "finetune", "eval_command")
    keep_as = f"rehearsal/{args.commit[:12]}{'-smoke' if args.smoke else ''}"

    def eval_cmd(name: str) -> list[str]:
        return shlex.split(eval_template.replace("<served model name>", name)) + (SMOKE_EVAL_ARGS if args.smoke else [])

    secrets = [modal.Secret.from_name(args.hf_secret)] if args.hf_secret else []
    volumes = {"/cache": modal.Volume.from_name(HF_CACHE_VOLUME_NAME),
               "/vol": modal.Volume.from_name(ARTIFACTS_VOLUME_NAME)}
    app = modal.App("halo-ft-mistral-rehearsal")
    train_fn = app.function(image=build_image(HOPPER_IMAGE_URI, clone_dir), gpu="H100", timeout=7200,
                            volumes=volumes, secrets=secrets, serialized=True)(train)
    eval_fn = app.function(image=build_image(VLLM_IMAGE_URI, clone_dir), gpu="H100", timeout=7200,
                           volumes=volumes, secrets=secrets, serialized=True)(serve_and_eval)

    vllm_line = read_notes_vllm_line(clone_dir)
    print(f"[rehearsal] train: {shlex.join(train_cmd)}")
    with modal.enable_output(), app.run():
        trained = train_fn.remote(train_cmd, keep_as)
        vllm_cmd = [arg.replace("$ADAPTER", adapter) for arg in vllm_line]
        vllm_cmd.insert(vllm_cmd.index("--lora-modules") + 2, f"rerun={trained}")
        metrics = eval_fn.remote(vllm_cmd, {BASE_MODEL: eval_cmd(BASE_MODEL), "dualdb": eval_cmd("dualdb"),
                                            "rerun": eval_cmd("rerun")})
    for name, values in metrics.items():
        exact = values["dual_db_exact"]
        print(f"[rehearsal] {name}: dual_db_exact {100 * exact['mean']:.2f} ± {100 * exact['std']:.2f}")
    print(json.dumps(metrics, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
