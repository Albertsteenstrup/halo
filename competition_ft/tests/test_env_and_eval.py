"""End-to-end unit and integration tests for `sql_env.py` and `eval_vllm.py`.

Runs with Python stdlib `unittest` (and also compatible with `pytest`) against
the real `competition_ft/sql_verifier.py` engine and a local stdlib
`ThreadingHTTPServer` mock OpenAI `/v1/chat/completions` server.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import statistics
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition_ft import eval_vllm, sql_env, sql_verifier  # noqa: E402
from competition_ft.data_gen.build_sql_data import build_items  # noqa: E402


# ---------------------------------------------------------------------------
# Shared sample dual-DB fixtures
# ---------------------------------------------------------------------------

SAMPLE_DDL = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL
);
"""

SAMPLE_PRIMARY_INSERTS = """
INSERT INTO customers VALUES (1, 'Alice', 'gold'), (2, 'Bob', 'silver'), (3, 'Cara', 'gold');
INSERT INTO orders VALUES
    (10, 1, 120.0, 'paid'),
    (11, 1, 80.0, 'paid'),
    (12, 2, 50.0, 'cancelled'),
    (13, 3, 250.0, 'paid');
"""

# Different customer names and amounts so hardcoding primary DB values fails!
SAMPLE_SHADOW_INSERTS = """
INSERT INTO customers VALUES (1, 'Zoe', 'gold'), (2, 'Liam', 'gold'), (3, 'Noah', 'silver');
INSERT INTO orders VALUES
    (20, 1, 40.0, 'paid'),
    (21, 2, 310.0, 'paid'),
    (22, 2, 90.0, 'paid'),
    (23, 3, 500.0, 'cancelled');
"""

SAMPLE_GOLD_SQL = """
SELECT c.name, SUM(o.amount) AS total_paid
FROM customers c
JOIN orders o ON o.customer_id = c.id
WHERE o.status = 'paid'
GROUP BY c.id, c.name
ORDER BY total_paid DESC, c.name ASC
"""

# Matches primary DB exactly, fails shadow DB (overfit / hardcoded values).
SAMPLE_OVERFIT_SQL = """
SELECT 'Cara' AS name, 250.0 AS total_paid
UNION ALL
SELECT 'Alice' AS name, 200.0 AS total_paid
"""


def _make_context(**overrides: Any) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {
        "ddl": SAMPLE_DDL,
        "primary_inserts": SAMPLE_PRIMARY_INSERTS,
        "shadow_inserts": SAMPLE_SHADOW_INSERTS,
        "gold_sql": SAMPLE_GOLD_SQL,
        "order_sensitive": True,
        "domain": "commerce",
        "difficulty": "hard",
        "category": "aggregation",
    }
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Tests for SQLiteDualDBCore (Single-Turn & Interactive)
# ---------------------------------------------------------------------------


class TestSQLiteDualDBCore(unittest.TestCase):
    def test_single_turn_exact_match_final_tag_and_fenced_fallback(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=1)

        # Case 1: explicit <final_sql>
        state = core.init_state(_make_context())
        out = core.step(state, f"Reasoning.\n<final_sql>{SAMPLE_GOLD_SQL}</final_sql>")
        self.assertTrue(out.done)
        self.assertIsNone(out.observation)
        grade = core.grade(state)
        self.assertEqual(grade.objective, 1.0)
        self.assertEqual(grade.anti_stall, 0.0)
        self.assertEqual(grade.metrics["outcome/dual_db_exact"], 1.0)
        self.assertEqual(grade.metrics["outcome/primary_only_overfit"], 0.0)
        self.assertEqual(grade.metrics["outcome/syntax_valid"], 1.0)
        self.assertEqual(grade.metrics["outcome/format_valid"], 1.0)
        self.assertEqual(grade.metrics["episode/probe_count"], 0.0)

        # Case 2: fallback ```sql ... ```
        state2 = core.init_state(_make_context())
        out2 = core.step(state2, f"Here is the SQL:\n```sql\n{SAMPLE_GOLD_SQL}\n```")
        self.assertTrue(out2.done)
        grade2 = core.grade(state2)
        self.assertEqual(grade2.objective, 1.0)
        self.assertEqual(grade2.metrics["outcome/dual_db_exact"], 1.0)

    def test_single_turn_primary_only_overfit_caught_by_shadow_db(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=1)
        state = core.init_state(_make_context())
        out = core.step(state, f"<final_sql>{SAMPLE_OVERFIT_SQL}</final_sql>")
        self.assertTrue(out.done)

        grade = core.grade(state)
        self.assertTrue(grade.grade_dict["primary_exact"])
        self.assertFalse(grade.grade_dict["shadow_exact"])
        self.assertFalse(grade.grade_dict["dual_exact"])
        self.assertEqual(grade.grade_dict["error_category"], "primary_only_overfit")
        self.assertAlmostEqual(grade.objective, 0.15)
        self.assertEqual(grade.metrics["outcome/dual_db_exact"], 0.0)
        self.assertEqual(grade.metrics["outcome/primary_only_overfit"], 1.0)
        self.assertEqual(grade.metrics["outcome/syntax_valid"], 1.0)

    def test_single_turn_format_missing_and_probe_ignored(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=1)

        state = core.init_state(_make_context())
        out = core.step(state, "I think we should join customers and orders.")
        self.assertTrue(out.done)
        grade = core.grade(state)
        self.assertEqual(grade.objective, 0.0)
        self.assertEqual(grade.grade_dict["error_category"], "format_missing")
        self.assertEqual(grade.metrics["outcome/format_valid"], 0.0)

        # Emitting <probe_sql> on max_turns=1 terminates immediately without probing.
        state2 = core.init_state(_make_context())
        out2 = core.step(state2, "<probe_sql>SELECT * FROM customers</probe_sql>")
        self.assertTrue(out2.done)
        self.assertEqual(state2.probe_count, 0)
        grade2 = core.grade(state2)
        self.assertEqual(grade2.objective, 0.0)
        self.assertEqual(grade2.grade_dict["error_category"], "format_missing")

    def test_interactive_probe_error_then_valid_probe_then_repair_exact(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=4)
        state = core.init_state(_make_context())

        # Turn 1: probe with bad column name -> SQLite error observation + -0.05 shaping
        out1 = core.step(
            state,
            "Let me check customer revenue.\n"
            "<probe_sql>SELECT bad_col FROM customers</probe_sql>",
        )
        self.assertFalse(out1.done)
        self.assertIsNotNone(out1.observation)
        assert out1.observation is not None
        self.assertTrue(out1.observation.startswith("Observation:\n"))
        self.assertIn("Status: ERROR", out1.observation)
        self.assertIn("no such column", out1.observation.lower())
        self.assertEqual(state.probe_count, 1)
        self.assertEqual(state.probe_errors, 1)
        self.assertEqual(state.duplicate_probes, 0)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.05)

        # Turn 2: valid probe -> executes on primary_db ONLY (never leaks shadow_db!)
        out2 = core.step(
            state,
            "<probe_sql>SELECT name, tier FROM customers ORDER BY id</probe_sql>",
        )
        self.assertFalse(out2.done)
        assert out2.observation is not None
        self.assertIn("Status: OK", out2.observation)
        self.assertIn("Alice", out2.observation)
        self.assertIn("Cara", out2.observation)
        self.assertNotIn("Zoe", out2.observation)  # shadow-only row must not appear
        self.assertEqual(state.probe_count, 2)
        self.assertEqual(state.probe_errors, 1)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.05)

        # Turn 3: repaired final SQL -> terminates early and passes both DBs
        out3 = core.step(state, f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>")
        self.assertTrue(out3.done)
        self.assertIsNone(out3.observation)
        self.assertEqual(state.termination_reason, "final_sql")

        grade = core.grade(state)
        self.assertEqual(grade.objective, 1.0)
        self.assertAlmostEqual(grade.anti_stall, -0.05)
        self.assertEqual(grade.metrics["outcome/dual_db_exact"], 1.0)
        self.assertEqual(grade.metrics["episode/probe_count"], 2.0)
        self.assertEqual(grade.metrics["episode/probe_errors"], 1.0)
        self.assertEqual(grade.metrics["episode/duplicate_probes"], 0.0)

    def test_interactive_duplicate_and_error_probe_anti_stall_cap(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=7)
        state = core.init_state(_make_context())

        # Probe 1: valid (0.0)
        core.step(state, "<probe_sql>SELECT id FROM customers;</probe_sql>")
        self.assertAlmostEqual(state.anti_stall_penalty, 0.0)

        # Probe 2: duplicate with different whitespace/case (-0.05)
        out2 = core.step(state, "<probe_sql>  select   id   from customers </probe_sql>")
        self.assertFalse(out2.done)
        self.assertEqual(state.duplicate_probes, 1)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.05)

        # Probe 3: syntax error (-0.10)
        core.step(state, "<probe_sql>SELECT FROM WHERE</probe_sql>")
        self.assertEqual(state.probe_errors, 1)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.10)

        # Probe 4: duplicate (-0.15)
        core.step(state, "<probe_sql>SELECT id FROM customers</probe_sql>")
        self.assertEqual(state.duplicate_probes, 2)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.15)

        # Probe 5: non-readonly error (-0.20)
        core.step(state, "<probe_sql>DELETE FROM customers</probe_sql>")
        self.assertEqual(state.probe_errors, 2)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.20)

        # Probe 6: another error -> stays capped at -0.20!
        out6 = core.step(state, "<probe_sql>SELECT * FROM nonexistent_tbl</probe_sql>")
        self.assertEqual(state.probe_errors, 3)
        self.assertAlmostEqual(state.anti_stall_penalty, -0.20)
        self.assertAlmostEqual(out6.penalty_delta, 0.0)

        # Final turn: submit gold SQL
        out7 = core.step(state, f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>")
        self.assertTrue(out7.done)
        grade = core.grade(state)
        self.assertEqual(grade.objective, 1.0)
        self.assertAlmostEqual(grade.anti_stall, -0.20)

    def test_interactive_unproductive_turn_nudge_and_final_turn_termination(self) -> None:
        core = sql_env.SQLiteDualDBCore(max_turns=3)
        state = core.init_state(_make_context())

        # Turn 1: neither <probe_sql> nor <final_sql>
        out1 = core.step(state, "Let me think carefully about the schema first.")
        self.assertFalse(out1.done)
        self.assertEqual(out1.event, "format_nudge")
        self.assertEqual(state.unproductive_turns, 1)
        assert out1.observation is not None
        self.assertIn("Format reminder", out1.observation)

        # Turn 2: fenced SQL without tags on intermediate turn -> nudges to use tags
        out2 = core.step(state, "```sql\nSELECT 1\n```")
        self.assertFalse(out2.done)
        self.assertEqual(state.unproductive_turns, 2)

        # Turn 3 (final turn): fallback fenced SQL terminates and grades!
        out3 = core.step(state, f"Final answer:\n```sql\n{SAMPLE_GOLD_SQL}\n```")
        self.assertTrue(out3.done)
        self.assertIsNone(out3.observation)
        grade = core.grade(state)
        self.assertEqual(grade.objective, 1.0)

    def test_probe_observation_caps_at_15_rows(self) -> None:
        ddl = "CREATE TABLE nums (n INTEGER PRIMARY KEY);"
        inserts = "\n".join(f"INSERT INTO nums VALUES ({i});" for i in range(1, 26))
        ctx = _make_context(
            ddl=ddl,
            primary_inserts=inserts,
            shadow_inserts="INSERT INTO nums VALUES (100);",
            gold_sql="SELECT COUNT(*) FROM nums",
        )
        core = sql_env.SQLiteDualDBCore(max_turns=4)
        state = core.init_state(ctx)
        out = core.step(state, "<probe_sql>SELECT n FROM nums ORDER BY n</probe_sql>")
        self.assertFalse(out.done)
        assert out.observation is not None
        self.assertIn("rows_shown: 15", out.observation)
        self.assertIn("15", out.observation)
        self.assertNotIn("\n16\n", out.observation)


# ---------------------------------------------------------------------------
# Tests for Halo EnvironmentBase Adapter & Registry Compliance
# ---------------------------------------------------------------------------


@dataclass
class _FakeEpisodeGrade:
    objective: float
    shaping: Dict[str, float] = field(default_factory=dict)


@dataclass
class _FakeTrajectory:
    messages: List[Dict[str, str]]
    info: Dict[str, Any] = field(default_factory=dict)


class _FakeStepOutcome(Tuple[Any, ...]):
    """Mirrors Halo's 5-field `StepOutcome` NamedTuple unpacked via `*result`."""

    def __new__(
        cls,
        trajectory: Any,
        reward: float,
        done: bool,
        truncated: bool,
        info: Dict[str, Any],
    ) -> "_FakeStepOutcome":
        return super().__new__(cls, (trajectory, reward, done, truncated, info))

    @property
    def trajectory(self) -> Any:
        return self[0]

    @property
    def reward(self) -> float:
        return self[1]

    @property
    def done(self) -> bool:
        return self[2]

    @property
    def truncated(self) -> bool:
        return self[3]

    @property
    def info(self) -> Dict[str, Any]:
        return self[4]


class _FakeEnvironmentBase:
    def __init__(self, max_turns: int = 4, **kwargs: Any) -> None:
        self.max_turns = max_turns
        self.extra_kwargs = kwargs

    def _init_trajectory(
        self,
        prompt: Any,
        context: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> _FakeTrajectory:
        msgs: List[Dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        if isinstance(prompt, list):
            msgs.extend(prompt)
        else:
            msgs.append({"role": "user", "content": str(prompt)})
        return _FakeTrajectory(messages=msgs, info=dict(extra_info or {}))

    def _recover_length_cutoff(self, trajectory: _FakeTrajectory) -> _FakeStepOutcome:
        trajectory.info["recovered_cutoff"] = True
        return _FakeStepOutcome(trajectory, 0.0, False, False, {})

    def _recover_empty_turn(self, trajectory: _FakeTrajectory) -> _FakeStepOutcome:
        trajectory.info["recovered_empty"] = True
        return _FakeStepOutcome(trajectory, 0.0, False, False, {})

    def rollout_metrics(self, trajectory: _FakeTrajectory) -> Dict[str, float]:
        return {"episode/empty_turns": 0.0}

    def step(
        self,
        trajectory: _FakeTrajectory,
        action: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> _FakeStepOutcome:
        # Mirrors Halo's EnvironmentBase.step(): base class appends assistant turn,
        # and `_step_single` returns a 5-field StepOutcome unpacked via `*result`.
        trajectory.messages.append({"role": "assistant", "content": action})
        res = self._step_single(trajectory, action, context=context)  # type: ignore[attr-defined]
        # Verify 5-element unpacking matches Halo's `self._finalize_step(episode_id, *result, context)`.
        t, r, d, trunc, inf = res
        return _FakeStepOutcome(t, r, d, trunc, inf)


class TestHaloAdapterCompliance(unittest.TestCase):
    def test_contract_constants_and_full_episode_lifecycle(self) -> None:
        registered: Dict[str, Callable[..., Any]] = {}

        def fake_register(name: str, factory: Callable[..., Any]) -> None:
            registered[name] = factory

        env_cls = sql_env.register_sql_environment(
            name="sqlite_dual_db",
            registry_fn=fake_register,
            base_cls=_FakeEnvironmentBase,
            episode_grade_cls=_FakeEpisodeGrade,
            step_outcome_cls=_FakeStepOutcome,
        )
        self.assertIn("sqlite_dual_db", registered)
        self.assertEqual(env_cls.DEFAULT_MAX_TURNS, 4)
        self.assertTrue(env_cls.requires_answer)
        self.assertEqual(env_cls.SHAPING_COMPONENTS, ("anti_stall",))
        self.assertEqual(
            env_cls.context_fields,
            [
                "ddl",
                "primary_inserts",
                "shadow_inserts",
                "order_sensitive",
                "domain",
                "difficulty",
                "category",
            ],
        )

        # All 6 Halo nudges must be declared as non-empty strings.
        for attr in (
            "LENGTH_CUTOFF_NUDGE",
            "EMPTY_TURN_NUDGE",
            "LENGTH_CUTOFF_NUDGE_NO_REASONING",
            "EMPTY_TURN_NUDGE_NO_REASONING",
            "LENGTH_CUTOFF_IN_CALL_NUDGE",
            "LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING",
        ):
            val = getattr(env_cls, attr, None)
            self.assertIsInstance(val, str, msg=f"Missing nudge {attr}")
            self.assertTrue(val.strip(), msg=f"Empty nudge {attr}")

        env = registered["sqlite_dual_db"]({"max_turns": 4})
        self.assertEqual(env.system_prompt, sql_env.SYSTEM_PROMPT_INTERACTIVE)
        ctx = _make_context()
        # Simulate Halo passing ground-truth gold SQL via `answer` key.
        ctx.pop("gold_sql")
        ctx["answer"] = SAMPLE_GOLD_SQL

        traj = env._reset_single("Find paid totals per customer.", context=ctx)
        self.assertEqual(traj.messages[0]["role"], "system")
        self.assertEqual(
            traj.info["slices"],
            {"difficulty": "hard", "domain": "commerce", "category": "aggregation"},
        )

        # Verify engine-cut and empty-turn routing through TurnRecoveryMixin.
        cut_res = env.step(traj, "partial...", context={**ctx, "finish_reason": "length"})
        self.assertFalse(cut_res.done)
        self.assertTrue(traj.info.get("recovered_cutoff"))
        empty_res = env.step(traj, "   ", context=ctx)
        self.assertFalse(empty_res.done)
        self.assertTrue(traj.info.get("recovered_empty"))

        # Fresh episode for clean turn-by-turn role verification.
        traj = env._reset_single("Find paid totals per customer.", context=ctx)

        # Turn 1 via base.step(): verify _step_single does NOT double-append assistant!
        res1 = env.step(
            traj, "<probe_sql>SELECT * FROM missing_table</probe_sql>", context=ctx
        )
        self.assertEqual(res1.reward, 0.0)
        self.assertFalse(res1.done)
        self.assertFalse(res1.truncated)
        roles_after_t1 = [m["role"] for m in traj.messages]
        self.assertEqual(roles_after_t1, ["system", "user", "assistant", "user"])
        self.assertTrue(traj.messages[-1]["content"].startswith("Observation:\n"))

        # Turn 2: submit final SQL
        res2 = env.step(
            traj, f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>", context=ctx
        )
        self.assertEqual(res2.reward, 0.0)
        self.assertTrue(res2.done)
        roles_after_t2 = [m["role"] for m in traj.messages]
        self.assertEqual(
            roles_after_t2, ["system", "user", "assistant", "user", "assistant"]
        )

        grade = env._grade_episode(traj, context=ctx)
        self.assertIsInstance(grade, _FakeEpisodeGrade)
        self.assertEqual(grade.objective, 1.0)
        self.assertEqual(grade.shaping, {"anti_stall": -0.05})
        self.assertEqual(
            traj.info["gdpo_components"],
            {"exec_valid": 1.0, "primary_match": 1.0, "shadow_match": 1.0, "anti_stall": 0.95},
        )
        self.assertEqual(traj.info["gdpo_weights"], sql_env.GDPO_WEIGHTS)

        metrics = env.rollout_metrics(traj)
        expected_keys = {
            "episode/empty_turns",
            "outcome/solve_rate",
            "outcome/dual_db_exact",
            "outcome/primary_only_overfit",
            "outcome/syntax_valid",
            "outcome/format_valid",
            "episode/probe_count",
            "episode/probe_errors",
            "episode/duplicate_probes",
        }
        self.assertEqual(set(metrics.keys()), expected_keys)
        self.assertEqual(metrics["outcome/solve_rate"], 1.0)
        self.assertEqual(metrics["outcome/dual_db_exact"], 1.0)
        self.assertEqual(metrics["outcome/primary_only_overfit"], 0.0)
        self.assertEqual(metrics["outcome/syntax_valid"], 1.0)
        self.assertEqual(metrics["outcome/format_valid"], 1.0)
        self.assertEqual(metrics["episode/probe_count"], 1.0)
        self.assertEqual(metrics["episode/probe_errors"], 1.0)
        self.assertEqual(metrics["episode/duplicate_probes"], 0.0)


# ---------------------------------------------------------------------------
# End-to-End Tests for eval_vllm.py with Local ThreadingHTTPServer Mock
# ---------------------------------------------------------------------------


class _MockOpenAIServer:
    """Thread-safe local OpenAI `/v1/models` and `/v1/chat/completions` mock."""

    def __init__(
        self,
        model_id: str,
        responder: Callable[[Dict[str, Any]], str],
    ) -> None:
        self.model_id = model_id
        self.responder = responder
        self.requests_lock = threading.Lock()
        self.recorded_requests: List[Dict[str, Any]] = []
        self.recorded_auth_headers: List[Optional[str]] = []

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass  # silence server stderr logs in unit tests

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    body = json.dumps(
                        {"object": "list", "data": [{"id": parent.model_id}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                auth = self.headers.get("Authorization")
                with parent.requests_lock:
                    parent.recorded_requests.append(payload)
                    parent.recorded_auth_headers.append(auth)

                reply = parent.responder(payload)
                resp = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": payload.get("model", parent.model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url_no_v1(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _write_mock_dataset(path: Path) -> None:
    rows = [
        {
            "id": "task_exact",
            "prompt": "TASK_EXACT: Compute paid order totals per customer.",
            **_make_context(difficulty="moderate", domain="commerce", category="aggregation"),
        },
        {
            "id": "task_overfit",
            "prompt": "TASK_OVERFIT: Compute paid order totals per customer.",
            **_make_context(difficulty="hard", domain="commerce", category="aggregation"),
        },
        {
            "id": "task_seed_sensitive",
            "prompt": "TASK_SEED_SENSITIVE: Compute paid order totals per customer.",
            **_make_context(difficulty="extra_hard", domain="finance", category="window"),
        },
        {
            "id": "task_repair",
            "prompt": "TASK_REPAIR: Fix the query for paid order totals per customer.",
            **_make_context(difficulty="bug_repair", domain="finance", category="repair"),
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


class TestEvalVLLMEndToEnd(unittest.TestCase):
    def test_url_normalization_and_deterministic_seed(self) -> None:
        self.assertEqual(
            eval_vllm.normalize_base_url("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000/v1",
        )
        self.assertEqual(
            eval_vllm.normalize_base_url("https://demo.modal.run/v1/"),
            "https://demo.modal.run/v1",
        )
        self.assertEqual(
            eval_vllm.normalize_base_url("https://demo.modal.run/v1/chat/completions"),
            "https://demo.modal.run/v1",
        )

        # Deterministic SHA-256 seed check.
        expected_digest = hashlib.sha256(b"42:row_1:2").digest()
        expected_seed = int.from_bytes(expected_digest[:4], "big") & 0x7FFFFFFF
        self.assertEqual(eval_vllm.derive_request_seed(42, "row_1", 2), expected_seed)
        self.assertNotEqual(
            eval_vllm.derive_request_seed(42, "row_1", 1),
            eval_vllm.derive_request_seed(42, "row_1", 2),
        )

    def test_a_prompt_that_is_a_list_of_chat_messages_is_sent_as_messages(self) -> None:
        item = build_items()["eval.jsonl"][0]
        self.assertEqual([turn["role"] for turn in item["prompt"]], ["system", "user"])
        self.assertIn("\n", item["prompt"][1]["content"])
        for default in (sql_env.SYSTEM_PROMPT_SINGLE, sql_env.SYSTEM_PROMPT_INTERACTIVE):
            self.assertEqual(eval_vllm._build_initial_messages(item, default), item["prompt"])
        self.assertEqual(
            eval_vllm._build_initial_messages({"prompt": "Count the orders."}, "DEFAULT"),
            [{"role": "system", "content": "DEFAULT"}, {"role": "user", "content": "Count the orders."}],
        )

    def test_single_turn_3_seeds_cli_and_secret_hygiene(self) -> None:
        seeds = [42, 123, 456]
        # Make `task_seed_sensitive` pass ONLY for seed 42 & 123 (via its derived request seed!)
        passing_req_seeds = {
            eval_vllm.derive_request_seed(42, "task_seed_sensitive", 1),
            eval_vllm.derive_request_seed(123, "task_seed_sensitive", 1),
        }

        def responder(payload: Dict[str, Any]) -> str:
            user_text = payload["messages"][-1]["content"]
            req_seed = payload["seed"]
            if "TASK_EXACT" in user_text:
                return f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>"
            if "TASK_OVERFIT" in user_text:
                return f"<final_sql>{SAMPLE_OVERFIT_SQL}</final_sql>"
            if "TASK_SEED_SENSITIVE" in user_text:
                if req_seed in passing_req_seeds:
                    return f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>"
                return "<final_sql>SELECT name, 0.0 AS total_paid FROM customers</final_sql>"
            if "TASK_REPAIR" in user_text:
                return "I forgot to include SQL tags."
            return ""

        fake_secret = "sk-test-never-leak-987654321"
        old_env_url = os.environ.get("VLLM_SERVER_URL")
        old_env_key = os.environ.get("VLLM_API_KEY")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset_path = tmp / "val.jsonl"
            output_path = tmp / "results.json"
            traj_path = tmp / "trajs.jsonl"
            _write_mock_dataset(dataset_path)

            with _MockOpenAIServer("ministral-3-8b-mock", responder) as srv:
                try:
                    os.environ["VLLM_SERVER_URL"] = srv.base_url_no_v1
                    os.environ["VLLM_API_KEY"] = fake_secret

                    stdout_buf = io.StringIO()
                    with redirect_stdout(stdout_buf):
                        rc = eval_vllm.main(
                            [
                                "--dataset",
                                str(dataset_path),
                                "--mode",
                                "single",
                                "--seeds",
                                "42,123,456",
                                "--max_workers",
                                "4",
                                "--output",
                                str(output_path),
                                "--save_trajectories",
                                str(traj_path),
                            ]
                        )
                finally:
                    if old_env_url is None:
                        os.environ.pop("VLLM_SERVER_URL", None)
                    else:
                        os.environ["VLLM_SERVER_URL"] = old_env_url
                    if old_env_key is None:
                        os.environ.pop("VLLM_API_KEY", None)
                    else:
                        os.environ["VLLM_API_KEY"] = old_env_key

                self.assertEqual(rc, 0)
                stdout_text = stdout_buf.getvalue()

                # Verify Authorization header reached server, but secret NEVER leaked.
                self.assertTrue(
                    all(h == f"Bearer {fake_secret}" for h in srv.recorded_auth_headers)
                )
                self.assertNotIn(fake_secret, stdout_text)

                report = json.loads(output_path.read_text(encoding="utf-8"))
                self.assertNotIn(fake_secret, output_path.read_text(encoding="utf-8"))
                self.assertNotIn(fake_secret, traj_path.read_text(encoding="utf-8"))

                # Verify auto-discovered model, normalized base URL, default multi-seed temp=0.2.
                self.assertEqual(report["config"]["model"], "ministral-3-8b-mock")
                self.assertTrue(report["config"]["base_url"].endswith("/v1"))
                self.assertEqual(report["config"]["max_turns"], 1)
                self.assertAlmostEqual(report["config"]["temperature"], 0.2)
                self.assertEqual(report["config"]["seeds"], seeds)

                # Verify per-seed scores: seed 42 -> 2/4=0.5, seed 123 -> 2/4=0.5, seed 456 -> 1/4=0.25.
                per_seed = {s["seed"]: s for s in report["per_seed"]}
                self.assertAlmostEqual(per_seed[42]["dual_db_exact"], 0.5)
                self.assertAlmostEqual(per_seed[123]["dual_db_exact"], 0.5)
                self.assertAlmostEqual(per_seed[456]["dual_db_exact"], 0.25)
                self.assertAlmostEqual(per_seed[42]["primary_only_overfit"], 0.25)
                self.assertAlmostEqual(per_seed[42]["format_valid"], 0.75)

                # Verify 3-seed mean ± std & spread.
                dual_stats = report["multiseed"]["metrics"]["dual_db_exact"]
                expected_vals = [0.5, 0.5, 0.25]
                self.assertAlmostEqual(dual_stats["mean"], statistics.mean(expected_vals))
                self.assertAlmostEqual(dual_stats["std"], statistics.stdev(expected_vals))
                self.assertAlmostEqual(dual_stats["min"], 0.25)
                self.assertAlmostEqual(dual_stats["max"], 0.5)
                self.assertAlmostEqual(dual_stats["spread"], 0.25)

                # Verify breakdowns exist for difficulty, domain, error_category.
                self.assertEqual(
                    set(report["multiseed"]["by_difficulty"].keys()),
                    {"moderate", "hard", "extra_hard", "bug_repair"},
                )
                self.assertEqual(
                    set(report["multiseed"]["by_domain"].keys()),
                    {"commerce", "finance"},
                )
                self.assertIn("primary_only_overfit", report["multiseed"]["by_error_category"])
                self.assertIn("format_missing", report["multiseed"]["by_error_category"])

                # Verify trajectories JSONL count (3 seeds * 4 rows = 12) and deterministic seeds.
                trajs = [
                    json.loads(line)
                    for line in traj_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(trajs), 12)
                for ep in trajs:
                    expected_s = eval_vllm.derive_request_seed(ep["seed"], ep["row_id"], 1)
                    self.assertEqual(ep["request_seeds"], [expected_s])
                self.assertEqual(len(srv.recorded_requests), 12)

                # Summary table includes mean ± std and difficulty slices.
                self.assertIn("Multi-seed Mean ± Std [Min–Max]", stdout_text)
                self.assertIn("bug_repair", stdout_text)

    def test_interactive_mode_3_seeds_probe_repair_loop(self) -> None:
        def responder(payload: Dict[str, Any]) -> str:
            msgs = payload["messages"]
            first_user = next(m["content"] for m in msgs if m["role"] == "user")
            assistant_turns = sum(1 for m in msgs if m["role"] == "assistant")

            if "TASK_EXACT" in first_user:
                if assistant_turns == 0:
                    return "<probe_sql>SELECT bad_column FROM customers</probe_sql>"
                if assistant_turns == 1:
                    # Verify previous observation contained SQLite error.
                    assert "Status: ERROR" in msgs[-1]["content"]
                    return "<probe_sql>SELECT id, name FROM customers</probe_sql>"
                # Turn 3: verify observation came from primary_db, then submit gold SQL.
                assert "Alice" in msgs[-1]["content"]
                return f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>"

            if "TASK_OVERFIT" in first_user:
                return f"<final_sql>{SAMPLE_OVERFIT_SQL}</final_sql>"

            if "TASK_SEED_SENSITIVE" in first_user:
                return f"<final_sql>{SAMPLE_GOLD_SQL}</final_sql>"

            # TASK_REPAIR: never emits valid SQL across all 4 turns -> format_missing
            return "Thinking without emitting tags."

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset_path = tmp / "val.jsonl"
            output_path = tmp / "interactive_results.json"
            traj_path = tmp / "interactive_trajs.jsonl"
            _write_mock_dataset(dataset_path)

            with _MockOpenAIServer("ministral-3-8b-interactive", responder) as srv:
                report = eval_vllm.run_evaluation(
                    dataset=str(dataset_path),
                    base_url=srv.base_url_no_v1,
                    mode="interactive",
                    seeds=(42, 123, 456),
                    temperature=0.0,
                    max_workers=4,
                    output=str(output_path),
                    save_trajectories=str(traj_path),
                )

            self.assertEqual(report["config"]["mode"], "interactive")
            self.assertEqual(report["config"]["max_turns"], 4)
            self.assertEqual(report["config"]["temperature"], 0.0)

            for s in report["per_seed"]:
                # task_exact (after 2 probes + repair) + task_seed_sensitive = 2/4 exact
                self.assertAlmostEqual(s["dual_db_exact"], 0.5)
                self.assertAlmostEqual(s["primary_only_overfit"], 0.25)
                # 2 probes on task_exact across 4 rows => avg_probes = 0.5
                self.assertAlmostEqual(s["avg_probes"], 0.5)
                self.assertEqual(s["generation_errors"], 0)

            trajs = [
                json.loads(line)
                for line in traj_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(trajs), 12)
            exact_ep = next(ep for ep in trajs if ep["row_id"] == "task_exact" and ep["seed"] == 42)
            self.assertEqual(exact_ep["turns_used"], 3)
            self.assertEqual(exact_ep["probe_count"], 2)
            self.assertEqual(exact_ep["probe_errors"], 1)
            self.assertAlmostEqual(exact_ep["anti_stall"], -0.05)
            self.assertEqual(
                exact_ep["request_seeds"],
                [
                    eval_vllm.derive_request_seed(42, "task_exact", 1),
                    eval_vllm.derive_request_seed(42, "task_exact", 2),
                    eval_vllm.derive_request_seed(42, "task_exact", 3),
                ],
            )
            repair_ep = next(ep for ep in trajs if ep["row_id"] == "task_repair" and ep["seed"] == 42)
            self.assertEqual(repair_ep["turns_used"], 4)
            self.assertEqual(repair_ep["error_category"], "format_missing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
