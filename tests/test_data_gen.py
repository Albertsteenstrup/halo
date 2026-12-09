"""The DualDB-SQL data rebuilds byte for byte, the training configs read it from the HuggingFace dataset, and the judge's
eval command runs as written from the repo root against a VLLM_SERVER_URL server. CPU only, no model, no network."""

import gzip
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from competition_ft.data_gen import build_sql_data as bsd

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_DATASET = "AlbertSteenstrup/dualdb-sql-diag-opsd"
CONFIGS = {
    "competition_ft/configs/diag-opsd-12dom-rehearse-ministral3-8b-lora.yaml": f"{HF_DATASET}:diag_opsd_12dom_rehearse@train",
    "competition_ft/configs/diag-opsd-rehearse-ministral3-8b-lora.yaml": f"{HF_DATASET}:diag_opsd_rehearse@train",
    "competition_ft/configs/diag-opsd-ministral3-8b-lora.yaml": f"{HF_DATASET}:diag_opsd@train",
    "competition_ft/configs/030-diag-opsd-scoped-lit.yaml": f"{HF_DATASET}:diag_opsd@train",
}
# Where a full set of base-model trajectories may sit on a working machine; the test skips without one.
TRAJECTORY_CANDIDATES = (
    REPO_ROOT / "competition_ft" / "data" / "train_k8_trajectories.jsonl",
    REPO_ROOT.parent / "data_v1" / "train_k8_trajectories.jsonl",
)
SLIM_CANDIDATES = (
    REPO_ROOT / "competition_ft" / "data" / "train_k8_rollouts.jsonl.gz",
    REPO_ROOT.parent / "data_v1" / "train_k8_rollouts.jsonl.gz",
)


@pytest.fixture(scope="module")
def items():
    return bsd.build_items()


def test_train_and_eval_regenerate_byte_for_byte(items):
    assert len(items["train.jsonl"]) == 1248 and len(items["eval.jsonl"]) == 312
    for name, rows in items.items():
        assert bsd.sha256_hex(bsd.jsonl_bytes(rows)) == bsd.EXPECTED_SHA256[name], name


def test_dense_clean_drops_the_36_flagged_items(items):
    kept = bsd.dense_clean(items["train.jsonl"])
    assert len(kept) == 1212
    assert not {row["id"] for row in kept} & bsd.DENSE_DROPPED_IDS
    assert bsd.sha256_hex(bsd.jsonl_bytes(kept)) == bsd.EXPECTED_SHA256["train_dense_clean.jsonl"]


def test_no_train_domain_or_id_is_in_eval(items):
    train, eval_rows = items["train.jsonl"], items["eval.jsonl"]
    assert not {r["domain"] for r in train} & {r["domain"] for r in eval_rows}
    assert not {r["id"] for r in train} & {r["id"] for r in eval_rows}


def _first_existing(paths):
    return next((p for p in paths if p.is_file()), None)


def test_diag_opsd_rebuilds_from_slim_rollouts(items):
    slim = _first_existing(SLIM_CANDIDATES)
    if slim is None:
        pytest.skip("no train_k8_rollouts.jsonl.gz in competition_ft/data/ or ../data_v1/")
    built = bsd.build_diag(bsd.dense_clean(items["train.jsonl"]), bsd.read_jsonl(slim))
    for name, data in built.items():
        assert bsd.sha256_hex(data) == bsd.EXPECTED_SHA256[name], name
    rows = [json.loads(line) for line in built["diag_opsd.jsonl"].decode().splitlines()]
    assert len(rows) == 586
    assert all(0.15 <= row["confidence"] <= 1.0 and row["privileged_solution"] for row in rows)


def test_twelve_domain_diag_rebuilds_apart_from_clock_hints(items):
    slim = _first_existing(SLIM_CANDIDATES)
    if slim is None:
        pytest.skip("no train_k8_rollouts.jsonl.gz in competition_ft/data/ or ../data_v1/")
    data = bsd.build_diag_12dom(bsd.dense_clean(items["train.jsonl"]), bsd.read_jsonl(slim))
    rows = [json.loads(line) for line in data.decode().splitlines()]
    assert len(rows) == 1168
    assert bsd.sha256_hex(bsd.jsonl_bytes(bsd.clock_free(rows))) == bsd.EXPECTED_SHA256["diag_opsd_12dom.jsonl"]
    six = set(bsd.build_diag(bsd.dense_clean(items["train.jsonl"]), bsd.read_jsonl(slim))["diag_opsd.jsonl"].splitlines())
    assert six <= set(data.splitlines())


def test_slim_rollouts_keep_what_the_builder_reads():
    full = _first_existing(TRAJECTORY_CANDIDATES)
    if full is None:
        pytest.skip("no full train_k8_trajectories.jsonl in competition_ft/data/ or ../data_v1/")
    slim = bsd.jsonl_bytes([bsd.slim_rollout(r) for r in bsd.read_jsonl(full)])
    assert bsd.sha256_hex(slim) == bsd.EXPECTED_SHA256["train_k8_rollouts.jsonl"]
    assert gzip.decompress(bsd.gzip_bytes(slim)) == slim


def test_configs_read_the_data_from_the_huggingface_dataset():
    for config, expected in CONFIGS.items():
        lines = (REPO_ROOT / config).read_text(encoding="utf-8").splitlines()
        dataset = [line.split("#")[0].split(":", 1)[1].strip() for line in lines if line.startswith("dataset:")]
        assert dataset == [expected], config


def test_configs_parse_under_halo_self_distill_arguments(tmp_path):
    pytest.importorskip("trl", reason="Halo's parser runs only inside the Halo image")
    from trl import SFTConfig  # noqa: PLC0415

    from halo.configs.distillation import SelfDistillScriptArguments  # noqa: PLC0415
    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415

    for config, expected in CONFIGS.items():
        parser = HaloArgumentParser((SelfDistillScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
        values = parser.load_values(
            [str(REPO_ROOT / config), "--report_to=none", "--seed=1001", f"--output_dir={tmp_path}"]
        )
        args, sft_config, _, _ = parser.parse_dict(values)
        assert args.dataset == expected
        assert sft_config.report_to == [] and sft_config.seed == 1001


class _GoldServer:
    """OpenAI-compatible stand-in that answers every task with its gold SQL, looked up by the task text."""

    def __init__(self, gold_by_question):
        outer = self
        self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"data": [{"id": "served-name"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                user = next(m["content"] for m in body["messages"] if m["role"] == "user")
                gold = next(sql for q, sql in gold_by_question.items() if q in user)
                self._send({"choices": [{"message": {"role": "assistant", "content": f"<final_sql>\n{gold}\n</final_sql>"},
                                         "finish_reason": "stop"}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_judge_eval_command_runs_as_written_with_vllm_server_url(items, tmp_path):
    gold = {row["question"]: row["gold_sql"] for row in items["eval.jsonl"][:6]}
    out = tmp_path / "report.json"
    with _GoldServer(gold) as server:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VLLM_API_KEY", "OPENAI_API_KEY")}
        env["VLLM_SERVER_URL"] = server.url
        cmd = [sys.executable, "-I", "competition_ft/eval_dualdb.py", "--model", "served-name", "--limit", "6",
               "--output", str(out)]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert bsd.sha256_hex((tmp_path / "eval.jsonl").read_bytes()) == bsd.EXPECTED_SHA256["eval.jsonl"]
    report = json.loads(out.read_text())
    assert report["config"]["base_url"] == server.url and report["config"]["model"] == "served-name"
    assert report["config"]["mode"] == "interactive" and report["config"]["max_turns"] == 4
    assert report["config"]["temperature"] == 0.2
    assert [seed["seed"] for seed in report["per_seed"]] == [42, 123, 456]
    assert report["multiseed"]["metrics"]["dual_db_exact"]["mean"] == 1.0
    assert {r["model"] for r in server.requests} == {"served-name"}
    assert {r["max_tokens"] for r in server.requests} == {1024}
    assert len(server.requests) == 18


def test_eval_command_scores_the_items_of_a_given_dataset(items, tmp_path):
    rows = items["eval.jsonl"][6:9]
    dataset = tmp_path / "mine.jsonl"
    dataset.write_bytes(bsd.jsonl_bytes(rows))
    out = tmp_path / "report.json"
    with _GoldServer({row["question"]: row["gold_sql"] for row in rows}) as server:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VLLM_API_KEY", "OPENAI_API_KEY")}
        env["VLLM_SERVER_URL"] = server.url
        cmd = [sys.executable, "-I", "competition_ft/eval_dualdb.py", "--model", "served-name",
               "--dataset", str(dataset), "--output", str(out)]
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "eval.jsonl").exists()
    assert json.loads(out.read_text())["multiseed"]["metrics"]["dual_db_exact"]["mean"] == 1.0
    assert len(server.requests) == 9


def test_manifest_eval_command_is_the_tested_script():
    manifest = (REPO_ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8")
    assert '  eval_command: "python competition_ft/eval_dualdb.py --model <served model name>"' in manifest


def test_a_sha256_mismatch_leaves_the_old_file_in_place(tmp_path):
    (tmp_path / "eval.jsonl").write_bytes(b"old\n")
    with pytest.raises(SystemExit):
        bsd.write_checked(tmp_path, "eval.jsonl", b"not the eval items\n", check=True)
    assert (tmp_path / "eval.jsonl").read_bytes() == b"old\n"
