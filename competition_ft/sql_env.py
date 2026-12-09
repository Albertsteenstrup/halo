"""Dual-DB SQLite environment (standalone core + Halo 1.3.0 EnvironmentBase adapter).

Uses only the Python standard library (plus optional conditional `halo` imports
when running inside the Halo Docker image) and delegates SQL execution/grading
to `competition_ft/sql_verifier.py`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

DEFAULT_MAX_TURNS = 4
DEFAULT_PROBE_TIMEOUT_MS = 1000
DEFAULT_PROBE_MAX_ROWS = 15
ANTI_STALL_STEP_PENALTY = -0.05
ANTI_STALL_MAX_PENALTY = -0.20

SHAPING_COMPONENTS: Tuple[str, ...] = ("anti_stall",)

GDPO_WEIGHTS: Dict[str, float] = {
    "exec_valid": 0.20,
    "primary_match": 0.25,
    "shadow_match": 1.00,
    "anti_stall": 0.15,
}

# NOPO-inspired: a visible-DB pass that fails the hidden DB is a shortcut, not a solve.
# The negative value keeps the shadow axis informative even when no rollout solves it.
PRIMARY_ONLY_SHADOW_SCORE = -0.5

REQUIRED_CONTEXT_FIELDS: List[str] = [
    "ddl",
    "primary_inserts",
    "shadow_inserts",
    "order_sensitive",
    "domain",
    "difficulty",
    "category",
]

# Halo EnvironmentBase required nudge constants.
LENGTH_CUTOFF_NUDGE = (
    "Your previous response hit the token limit before finishing. Keep your "
    "reasoning brief and emit either a single <probe_sql>...</probe_sql> "
    "query or your final <final_sql>...</final_sql> answer."
)
EMPTY_TURN_NUDGE = (
    "Your previous response was empty. Emit either a single "
    "<probe_sql>...</probe_sql> query to inspect the primary database or your "
    "final <final_sql>...</final_sql> answer."
)
LENGTH_CUTOFF_NUDGE_NO_REASONING = (
    "Your previous response hit the token limit. Output only a concise "
    "<probe_sql>...</probe_sql> query or your final <final_sql>...</final_sql> "
    "answer."
)
EMPTY_TURN_NUDGE_NO_REASONING = (
    "Your previous response was empty. Output a <probe_sql>...</probe_sql> "
    "query or your final <final_sql>...</final_sql> answer."
)
LENGTH_CUTOFF_IN_CALL_NUDGE = (
    "Your SQL block was cut off at the token limit before closing the tag. "
    "Keep the query concise and close <probe_sql>...</probe_sql> or "
    "<final_sql>...</final_sql>."
)
LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
    "Your SQL block was cut off before closing the tag. Output a complete "
    "<probe_sql>...</probe_sql> or <final_sql>...</final_sql> block."
)

# Explicit system prompts (prevents Ministral 3 default hub template date injection).
SYSTEM_PROMPT_SINGLE = (
    "You are an expert SQLite analyst. Given a database schema and a task, "
    "write a single read-only SQLite SELECT/WITH query that generalizes to "
    "unseen data with the same schema. Do not hardcode specific row values "
    "unless explicitly requested by the task. Put your final query inside "
    "<final_sql>...</final_sql> tags."
)

SYSTEM_PROMPT_INTERACTIVE = (
    "You are an expert SQLite analyst with read-only access to a sample "
    "database matching the target schema. On intermediate turns you may "
    "inspect the database by emitting a single read-only query inside "
    "<probe_sql>...</probe_sql> tags to check edge cases, NULLs, or query "
    "results. When ready, submit your final generalizable SQLite query inside "
    "<final_sql>...</final_sql> tags. Your final query is graded on both the "
    "sample database and a hidden database with different rows, so never "
    "hardcode sample values."
)

_EXPLICIT_FINAL_SQL_RE = re.compile(
    r"<final_sql>\s*(.*?)\s*</final_sql>",
    re.IGNORECASE | re.DOTALL,
)


def _load_default_verifier() -> Any:
    """Import `competition_ft.sql_verifier` (or local `sql_verifier`) on demand."""
    try:
        from competition_ft import sql_verifier  # type: ignore

        return sql_verifier
    except ImportError:
        pass

    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)
    return importlib.import_module("sql_verifier")


def has_explicit_final_sql_tag(text: str) -> bool:
    """Return True iff `text` contains a non-empty `<final_sql>...</final_sql>` tag."""
    if not text:
        return False
    matches = _EXPLICIT_FINAL_SQL_RE.findall(text)
    if not matches:
        return False
    inner = matches[-1].strip()
    inner = re.sub(
        r"^```(?:(?:sql|sqlite3?)\b[ \t]*)?\r?\n?(.*?)\r?\n?```$",
        r"\1",
        inner,
        flags=re.IGNORECASE | re.DOTALL,
    ).strip()
    return bool(inner)


def normalize_probe_sql(sql: str) -> str:
    """Canonicalize SQL whitespace/semicolons/case for duplicate-probe detection."""
    cleaned = sql.strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", cleaned).lower()


def _format_cell(value: Any, max_cell_chars: int) -> str:
    if value is None:
        text = "NULL"
    else:
        text = str(value).replace("\n", "\\n").replace("\r", "\\r")
    if len(text) > max_cell_chars:
        return text[: max_cell_chars - 3] + "..."
    return text


def format_probe_observation(
    exec_result: Any,
    max_rows: int = DEFAULT_PROBE_MAX_ROWS,
    max_cell_chars: int = 80,
) -> str:
    """Render a compact, high-signal tabular observation for a SQLite probe."""
    if not getattr(exec_result, "ok", False):
        err_type = getattr(exec_result, "error_type", None) or "sqlite_error"
        err_msg = getattr(exec_result, "error_message", None) or "Unknown SQLite error"
        return f"Status: ERROR ({err_type})\nMessage: {err_msg}"

    columns: Sequence[str] = getattr(exec_result, "columns", None) or ()
    rows: Sequence[Sequence[Any]] = getattr(exec_result, "rows", None) or ()
    shown_rows = list(rows[:max_rows])
    total_returned = len(rows)
    truncated = total_returned > max_rows

    col_names = [str(c) for c in columns]
    col_header = ", ".join(col_names) if col_names else "(none)"
    if truncated:
        trunc_note = f", truncated to {max_rows}"
    elif total_returned == max_rows and max_rows > 0:
        trunc_note = f" (row limit {max_rows})"
    else:
        trunc_note = ""
    lines = [
        f"Status: OK | columns: [{col_header}] | rows_shown: {len(shown_rows)}{trunc_note}"
    ]

    if not shown_rows:
        lines.append("(0 rows)")
        return "\n".join(lines)

    if col_names:
        lines.append(" | ".join(col_names))
        lines.append(" | ".join("-" * max(3, min(len(c), 16)) for c in col_names))

    for row in shown_rows:
        formatted = [_format_cell(cell, max_cell_chars) for cell in row]
        lines.append(" | ".join(formatted))

    return "\n".join(lines)


def _normalize_context(
    context: Optional[Dict[str, Any]],
    answer: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = dict(context or {})
    ddl = str(ctx.get("ddl") or "")
    primary_inserts = str(
        ctx.get("primary_inserts")
        if ctx.get("primary_inserts") is not None
        else (ctx.get("primary_sql") or "")
    )
    shadow_inserts = str(
        ctx.get("shadow_inserts")
        if ctx.get("shadow_inserts") is not None
        else (ctx.get("shadow_sql") or "")
    )
    gold_sql = str(
        answer
        if answer is not None
        else (
            ctx.get("gold_sql")
            if ctx.get("gold_sql") is not None
            else (ctx.get("answer") or "")
        )
    )
    order_sensitive = bool(ctx.get("order_sensitive", False))
    domain = str(ctx.get("domain") or "unknown")
    difficulty = str(ctx.get("difficulty") or "unknown")
    category = str(ctx.get("category") or "unknown")
    return {
        "ddl": ddl,
        "primary_inserts": primary_inserts,
        "shadow_inserts": shadow_inserts,
        "gold_sql": gold_sql,
        "order_sensitive": order_sensitive,
        "domain": domain,
        "difficulty": difficulty,
        "category": category,
    }


@dataclass
class EpisodeState:
    """JSON-serializable per-episode state for `SQLiteDualDBCore`."""

    max_turns: int
    context: Dict[str, Any]
    turn: int = 0
    done: bool = False
    termination_reason: str = ""
    probe_count: int = 0
    probe_errors: int = 0
    duplicate_probes: int = 0
    unproductive_turns: int = 0
    seen_probes: List[str] = field(default_factory=list)
    last_probe_sql: Optional[str] = None
    last_assistant_text: str = ""
    final_submission_text: Optional[str] = None
    anti_stall_penalty: float = 0.0
    grade_dict: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EpisodeState":
        return cls(
            max_turns=int(data["max_turns"]),
            context=dict(data["context"]),
            turn=int(data.get("turn", 0)),
            done=bool(data.get("done", False)),
            termination_reason=str(data.get("termination_reason", "")),
            probe_count=int(data.get("probe_count", 0)),
            probe_errors=int(data.get("probe_errors", 0)),
            duplicate_probes=int(data.get("duplicate_probes", 0)),
            unproductive_turns=int(data.get("unproductive_turns", 0)),
            seen_probes=list(data.get("seen_probes", [])),
            last_probe_sql=data.get("last_probe_sql"),
            last_assistant_text=str(data.get("last_assistant_text", "")),
            final_submission_text=data.get("final_submission_text"),
            anti_stall_penalty=float(data.get("anti_stall_penalty", 0.0)),
            grade_dict=dict(data["grade_dict"]) if data.get("grade_dict") else None,
        )


@dataclass
class StepOutcome:
    """Result of one assistant turn processed by `SQLiteDualDBCore.step`."""

    done: bool
    observation: Optional[str]
    event: str
    probe_sql: Optional[str] = None
    final_sql: Optional[str] = None
    penalty_delta: float = 0.0


@dataclass
class GradeOutcome:
    """Result of grading a finished episode on both primary and shadow DBs."""

    objective: float
    anti_stall: float
    dual_grade: Any
    grade_dict: Dict[str, Any]
    metrics: Dict[str, float]
    gdpo_components: Dict[str, float] = field(default_factory=dict)
    gdpo_weights: Dict[str, float] = field(default_factory=lambda: dict(GDPO_WEIGHTS))


class SQLiteDualDBCore:
    """Pure-Python Dual-DB SQLite environment engine (zero Halo dependency)."""

    def __init__(
        self,
        max_turns: int = DEFAULT_MAX_TURNS,
        probe_timeout_ms: int = DEFAULT_PROBE_TIMEOUT_MS,
        probe_max_rows: int = DEFAULT_PROBE_MAX_ROWS,
        anti_stall_step_penalty: float = ANTI_STALL_STEP_PENALTY,
        anti_stall_max_penalty: float = ANTI_STALL_MAX_PENALTY,
        verifier: Any = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        if anti_stall_step_penalty > 0:
            raise ValueError(
                f"anti_stall_step_penalty must be <= 0, got {anti_stall_step_penalty}"
            )
        if anti_stall_max_penalty > 0:
            raise ValueError(
                f"anti_stall_max_penalty must be <= 0, got {anti_stall_max_penalty}"
            )
        self.max_turns = int(max_turns)
        self.probe_timeout_ms = int(probe_timeout_ms)
        self.probe_max_rows = int(probe_max_rows)
        self.anti_stall_step_penalty = float(anti_stall_step_penalty)
        self.anti_stall_max_penalty = float(anti_stall_max_penalty)
        self._verifier = verifier

    @property
    def verifier(self) -> Any:
        if self._verifier is None:
            self._verifier = _load_default_verifier()
        return self._verifier

    def init_state(
        self,
        context: Optional[Dict[str, Any]],
        answer: Optional[str] = None,
    ) -> EpisodeState:
        normalized = _normalize_context(context, answer=answer)
        return EpisodeState(max_turns=self.max_turns, context=normalized)

    def _apply_anti_stall_penalty(self, state: EpisodeState) -> float:
        prev = state.anti_stall_penalty
        updated = max(
            self.anti_stall_max_penalty,
            round(prev + self.anti_stall_step_penalty, 6),
        )
        state.anti_stall_penalty = updated
        return round(updated - prev, 6)

    def step(self, state: EpisodeState, assistant_text: str) -> StepOutcome:
        """Advance episode by one assistant turn and return observation/done state."""
        if state.done:
            return StepOutcome(
                done=True,
                observation=None,
                event="already_done",
                final_sql=self.verifier.extract_final_sql(
                    state.final_submission_text or ""
                ),
            )

        text = assistant_text or ""
        state.turn += 1
        state.last_assistant_text = text

        # Single-turn mode: always terminate on turn 1 and grade on primary + shadow DB.
        if state.max_turns == 1:
            state.done = True
            state.termination_reason = "single_turn"
            state.final_submission_text = text
            extracted = self.verifier.extract_final_sql(text)
            return StepOutcome(
                done=True,
                observation=None,
                event="final_sql" if extracted else "single_turn_end",
                final_sql=extracted,
            )

        explicit_final = has_explicit_final_sql_tag(text)

        # Final turn of multi-turn mode: always terminate and grade whatever was emitted.
        if state.turn >= state.max_turns:
            state.done = True
            state.termination_reason = "final_sql" if explicit_final else "max_turns"
            state.final_submission_text = text
            extracted = self.verifier.extract_final_sql(text)
            return StepOutcome(
                done=True,
                observation=None,
                event="final_sql" if explicit_final else "max_turns",
                final_sql=extracted,
            )

        # Intermediate turns (1 .. max_turns - 1):
        # 1. Explicit <final_sql> terminates immediately.
        if explicit_final:
            state.done = True
            state.termination_reason = "final_sql"
            state.final_submission_text = text
            extracted = self.verifier.extract_final_sql(text)
            return StepOutcome(
                done=True,
                observation=None,
                event="final_sql",
                final_sql=extracted,
            )

        # 2. <probe_sql> executes read-only against primary_db ONLY.
        probe_sql = self.verifier.extract_probe_sql(text)
        if probe_sql is not None and probe_sql.strip():
            state.probe_count += 1
            state.last_probe_sql = probe_sql

            norm = normalize_probe_sql(probe_sql)
            is_duplicate = norm in state.seen_probes
            if is_duplicate:
                state.duplicate_probes += 1
            else:
                state.seen_probes.append(norm)

            exec_res = self.verifier.execute_readonly_sql(
                state.context["ddl"],
                state.context["primary_inserts"],
                probe_sql,
                timeout_ms=self.probe_timeout_ms,
                max_rows=self.probe_max_rows,
            )
            is_error = not bool(getattr(exec_res, "ok", False))
            if is_error:
                state.probe_errors += 1

            penalty_delta = 0.0
            if is_error or is_duplicate:
                penalty_delta = self._apply_anti_stall_penalty(state)

            obs_body = format_probe_observation(
                exec_res, max_rows=self.probe_max_rows
            )
            if is_duplicate:
                obs_body += (
                    "\nNote: duplicate probe query. Try a different probe or "
                    "submit your final answer in <final_sql>...</final_sql>."
                )
            turns_left = state.max_turns - state.turn
            obs_body += f"\nTurns remaining: {turns_left}."
            return StepOutcome(
                done=False,
                observation=f"Observation:\n{obs_body}",
                event="probe_error" if is_error else ("probe_duplicate" if is_duplicate else "probe"),
                probe_sql=probe_sql,
                penalty_delta=penalty_delta,
            )

        # 3. Neither <final_sql> nor <probe_sql>: nudge with concise format reminder.
        state.unproductive_turns += 1
        turns_left = state.max_turns - state.turn
        nudge = (
            "Observation:\n"
            "Format reminder: emit a read-only <probe_sql>SELECT ...</probe_sql> "
            "query to inspect the primary database, or submit your final query in "
            "<final_sql>SELECT ...</final_sql> tags. "
            f"Turns remaining: {turns_left}."
        )
        return StepOutcome(
            done=False,
            observation=nudge,
            event="format_nudge",
        )

    def grade(self, state: EpisodeState) -> GradeOutcome:
        """Grade the final submission against BOTH primary_db and shadow_db."""
        submission = (
            state.final_submission_text
            if state.final_submission_text is not None
            else state.last_assistant_text
        )
        ctx = state.context
        dual_grade = self.verifier.verify_dual_db(
            submission,
            ctx["ddl"],
            ctx["primary_inserts"],
            ctx["shadow_inserts"],
            ctx["gold_sql"],
            order_sensitive=bool(ctx.get("order_sensitive", False)),
            raw_sql=False,
        )

        grade_dict = {
            "dual_exact": bool(dual_grade.dual_exact),
            "primary_exact": bool(dual_grade.primary_exact),
            "shadow_exact": bool(dual_grade.shadow_exact),
            "primary_exec_ok": bool(dual_grade.primary_exec_ok),
            "shadow_exec_ok": bool(dual_grade.shadow_exec_ok),
            "format_valid": bool(dual_grade.format_valid),
            "column_count_match": bool(dual_grade.column_count_match),
            "error_category": str(dual_grade.error_category),
            "reward": float(dual_grade.reward),
            "details": getattr(dual_grade, "details", None),
        }
        state.grade_dict = grade_dict

        metrics = self.compute_metrics(state, grade_dict)
        gdpo_components = self.compute_gdpo_components(state, grade_dict)
        return GradeOutcome(
            objective=float(dual_grade.reward),
            anti_stall=float(state.anti_stall_penalty),
            dual_grade=dual_grade,
            grade_dict=grade_dict,
            metrics=metrics,
            gdpo_components=gdpo_components,
            gdpo_weights=dict(GDPO_WEIGHTS),
        )

    @staticmethod
    def compute_gdpo_components(
        state: EpisodeState,
        grade_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Decoupled 4-axis verifiable reward vector for GDPO.

        ``shadow_match`` is 1.0 for a true dual-DB solve, ``PRIMARY_ONLY_SHADOW_SCORE``
        for a primary-only overfit that fails the hidden DB, and 0.0 otherwise. The
        other axes stay in [0, 1].
        """
        g = grade_dict if grade_dict is not None else (state.grade_dict or {})
        primary_exec_ok = bool(g.get("primary_exec_ok", False))
        shadow_exec_ok = bool(g.get("shadow_exec_ok", False))
        column_count_match = bool(g.get("column_count_match", False))
        primary_exact = bool(g.get("primary_exact", False))
        shadow_exact = bool(g.get("shadow_exact", False))
        anti_stall_score = round(max(0.0, min(1.0, 1.0 + float(state.anti_stall_penalty))), 6)
        if primary_exact and shadow_exact:
            shadow_score = 1.0
        elif primary_exact and not shadow_exact:
            shadow_score = PRIMARY_ONLY_SHADOW_SCORE
        else:
            shadow_score = 0.0
        return {
            "exec_valid": 1.0 if (primary_exec_ok and shadow_exec_ok and column_count_match) else 0.0,
            "primary_match": 1.0 if primary_exact else 0.0,
            "shadow_match": shadow_score,
            "anti_stall": anti_stall_score,
        }

    @staticmethod
    def compute_metrics(
        state: EpisodeState,
        grade_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        g = grade_dict if grade_dict is not None else (state.grade_dict or {})
        dual_exact = bool(g.get("dual_exact", False))
        primary_exact = bool(g.get("primary_exact", False))
        shadow_exact = bool(g.get("shadow_exact", False))
        primary_exec_ok = bool(g.get("primary_exec_ok", False))
        shadow_exec_ok = bool(g.get("shadow_exec_ok", False))
        format_valid = bool(g.get("format_valid", False))

        return {
            "outcome/solve_rate": 1.0 if dual_exact else 0.0,
            "outcome/dual_db_exact": 1.0 if dual_exact else 0.0,
            "outcome/primary_only_overfit": (
                1.0 if (primary_exact and not shadow_exact) else 0.0
            ),
            "outcome/syntax_valid": (
                1.0 if (primary_exec_ok and shadow_exec_ok) else 0.0
            ),
            "outcome/format_valid": 1.0 if format_valid else 0.0,
            "episode/probe_count": float(state.probe_count),
            "episode/probe_errors": float(state.probe_errors),
            "episode/duplicate_probes": float(state.duplicate_probes),
        }


def _extract_action_text(action: Any) -> str:
    if action is None:
        return ""
    if isinstance(action, str):
        return action
    if isinstance(action, dict):
        content = action.get("content")
        return "" if content is None else str(content)
    for attr in ("content", "text", "response"):
        if hasattr(action, attr):
            val = getattr(action, attr)
            if val is not None:
                return str(val)
    return str(action)


def _append_user_observation(trajectory: Any, observation: str) -> None:
    """Append ONLY a user observation message matching `trajectory.messages` element type."""
    messages = getattr(trajectory, "messages", None)
    if messages is None:
        return
    if messages:
        sample = messages[0]
        sample_cls = type(sample)
        if not isinstance(sample, dict):
            if hasattr(sample_cls, "user") and callable(getattr(sample_cls, "user")):
                messages.append(sample_cls.user(observation))
                return
            try:
                messages.append(sample_cls(role="user", content=observation))
                return
            except TypeError:
                pass
    messages.append({"role": "user", "content": observation})


def _last_assistant_from_trajectory(trajectory: Any) -> str:
    messages = getattr(trajectory, "messages", None) or []
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        if role == "assistant":
            return _extract_action_text(msg)
    return ""


def _resolve_halo_symbols(
    base_cls: Optional[Type[Any]] = None,
    episode_grade_cls: Optional[Type[Any]] = None,
    step_outcome_cls: Optional[Type[Any]] = None,
) -> Tuple[Type[Any], Type[Any], Type[Any], Tuple[str, ...]]:
    if (
        base_cls is not None
        and episode_grade_cls is not None
        and step_outcome_cls is not None
    ):
        return base_cls, episode_grade_cls, step_outcome_cls, ("length", "abort")

    env_mod = importlib.import_module("halo.environments.environment_base")
    resolved_base = base_cls or getattr(env_mod, "EnvironmentBase")

    resolved_grade = episode_grade_cls or getattr(env_mod, "EpisodeGrade", None)
    if resolved_grade is None:
        scoring_mod = importlib.import_module(
            "halo.environments.episodes.episode_scoring"
        )
        resolved_grade = getattr(scoring_mod, "EpisodeGrade")

    resolved_step = step_outcome_cls or getattr(env_mod, "StepOutcome", None)
    if resolved_step is None:
        msg_mod = importlib.import_module("halo.environments.episodes.messages")
        resolved_step = getattr(msg_mod, "StepOutcome")

    try:
        resp_mod = importlib.import_module("halo.inference.response")
        cut_reasons = tuple(getattr(resp_mod, "ENGINE_CUT_FINISH_REASONS"))
    except ImportError:
        cut_reasons = ("length", "abort")

    return resolved_base, resolved_grade, resolved_step, cut_reasons


def build_halo_environment_class(
    base_cls: Optional[Type[Any]] = None,
    episode_grade_cls: Optional[Type[Any]] = None,
    step_outcome_cls: Optional[Type[Any]] = None,
) -> Type[Any]:
    """Dynamically construct the Halo `EnvironmentBase` subclass for Dual-DB SQL.

    Matches Halo 1.3.0's `EnvironmentBase` contract (`_step_single` returns a
    5-field `StepOutcome`, `_grade_episode` returns `EpisodeGrade`, `rollout_metrics`
    merges `super().rollout_metrics(trajectory)`, and `_reset_single` sets an
    explicit `system_prompt` so Ministral 3 never injects its daily-date default).
    """
    resolved_base, resolved_grade, resolved_step, cut_reasons = _resolve_halo_symbols(
        base_cls=base_cls,
        episode_grade_cls=episode_grade_cls,
        step_outcome_cls=step_outcome_cls,
    )

    class SQLiteDualDBEnvironment(resolved_base):  # type: ignore[misc,valid-type]
        DEFAULT_MAX_TURNS = DEFAULT_MAX_TURNS
        requires_answer = True
        SHAPING_COMPONENTS = SHAPING_COMPONENTS
        context_fields = list(REQUIRED_CONTEXT_FIELDS)

        LENGTH_CUTOFF_NUDGE = LENGTH_CUTOFF_NUDGE
        EMPTY_TURN_NUDGE = EMPTY_TURN_NUDGE
        LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE_NO_REASONING
        EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE_NO_REASONING
        LENGTH_CUTOFF_IN_CALL_NUDGE = LENGTH_CUTOFF_IN_CALL_NUDGE
        LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
            LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
        )

        def __init__(
            self,
            max_turns: int = DEFAULT_MAX_TURNS,
            probe_timeout_ms: int = DEFAULT_PROBE_TIMEOUT_MS,
            probe_max_rows: int = DEFAULT_PROBE_MAX_ROWS,
            anti_stall_step_penalty: float = ANTI_STALL_STEP_PENALTY,
            anti_stall_max_penalty: float = ANTI_STALL_MAX_PENALTY,
            system_prompt: Optional[str] = None,
            verifier: Any = None,
            **kwargs: Any,
        ) -> None:
            try:
                super().__init__(max_turns=max_turns, **kwargs)
            except TypeError:
                super().__init__(**kwargs)
            self.max_turns = int(max_turns)
            self.system_prompt = (
                system_prompt
                if system_prompt is not None
                else (
                    SYSTEM_PROMPT_SINGLE
                    if self.max_turns == 1
                    else SYSTEM_PROMPT_INTERACTIVE
                )
            )
            self._core = SQLiteDualDBCore(
                max_turns=self.max_turns,
                probe_timeout_ms=probe_timeout_ms,
                probe_max_rows=probe_max_rows,
                anti_stall_step_penalty=anti_stall_step_penalty,
                anti_stall_max_penalty=anti_stall_max_penalty,
                verifier=verifier,
            )

        def _reset_single(
            self,
            prompt: Any,
            context: Optional[Dict[str, Any]] = None,
        ) -> Any:
            ctx = dict(context or {})
            state = self._core.init_state(ctx)
            extra_info = {
                "sql_state": state.to_dict(),
                "completed": False,
                "slices": {
                    "difficulty": state.context["difficulty"],
                    "domain": state.context["domain"],
                    "category": state.context["category"],
                },
            }
            # Avoid duplicate system turns if a list prompt already starts with one.
            has_system = (
                isinstance(prompt, list)
                and bool(prompt)
                and isinstance(prompt[0], dict)
                and prompt[0].get("role") == "system"
            )
            sys_prompt = None if has_system else self.system_prompt
            return self._init_trajectory(
                prompt, ctx, system_prompt=sys_prompt, extra_info=extra_info
            )

        def _step_single(
            self,
            trajectory: Any,
            action: Any,
            context: Optional[Dict[str, Any]] = None,
        ) -> Any:
            # Never hand-append assistant messages here: Halo's EnvironmentBase.step()
            # owns appending assistant messages so sampled token IDs & logprobs stay intact.
            ctx = context or {}
            finish_reason = ctx.get("finish_reason")
            action_text = _extract_action_text(action)

            # Route engine-cut or empty turns through Halo's TurnRecoveryMixin when available.
            if (
                finish_reason in cut_reasons
                and hasattr(self, "_recover_length_cutoff")
                and callable(getattr(self, "_recover_length_cutoff"))
            ):
                return self._recover_length_cutoff(trajectory)
            if (
                not action_text.strip()
                and hasattr(self, "_recover_empty_turn")
                and callable(getattr(self, "_recover_empty_turn"))
            ):
                return self._recover_empty_turn(trajectory)

            info = trajectory.info
            if "sql_state" in info:
                state = EpisodeState.from_dict(info["sql_state"])
            else:
                state = self._core.init_state(ctx)

            outcome = self._core.step(state, action_text)

            info["sql_state"] = state.to_dict()
            info["completed"] = outcome.done
            info["last_event"] = outcome.event

            if not outcome.done and outcome.observation:
                _append_user_observation(trajectory, outcome.observation)

            return resolved_step(
                trajectory=trajectory,
                reward=0.0,
                done=outcome.done,
                truncated=False,
                info={},
            )

        def _grade_episode(
            self,
            trajectory: Any,
            context: Optional[Dict[str, Any]] = None,
        ) -> Any:
            info = trajectory.info
            if "sql_state" in info:
                state = EpisodeState.from_dict(info["sql_state"])
            else:
                state = self._core.init_state(context or {})
                state.final_submission_text = _last_assistant_from_trajectory(
                    trajectory
                )

            if state.final_submission_text is None and not state.last_assistant_text:
                state.final_submission_text = _last_assistant_from_trajectory(
                    trajectory
                )

            grade_outcome = self._core.grade(state)
            info["sql_state"] = state.to_dict()
            info["sql_grade"] = grade_outcome.grade_dict
            info["sql_metrics"] = grade_outcome.metrics
            info["gdpo_components"] = dict(grade_outcome.gdpo_components)
            info["gdpo_weights"] = dict(grade_outcome.gdpo_weights)

            return resolved_grade(
                objective=grade_outcome.objective,
                shaping={"anti_stall": grade_outcome.anti_stall},
            )

        def rollout_metrics(self, trajectory: Any) -> Dict[str, float]:
            base_metrics: Dict[str, float] = {}
            parent_fn = getattr(super(), "rollout_metrics", None)
            if callable(parent_fn):
                try:
                    base_metrics = dict(parent_fn(trajectory))
                except Exception:
                    base_metrics = {}

            info = getattr(trajectory, "info", {}) or {}
            cached = info.get("sql_metrics")
            if isinstance(cached, dict):
                own = {k: float(v) for k, v in cached.items()}
            elif "sql_state" in info:
                state = EpisodeState.from_dict(info["sql_state"])
                own = self._core.compute_metrics(state)
            else:
                own = {
                    "outcome/dual_db_exact": 0.0,
                    "outcome/primary_only_overfit": 0.0,
                    "outcome/syntax_valid": 0.0,
                    "outcome/format_valid": 0.0,
                    "episode/probe_count": 0.0,
                    "episode/probe_errors": 0.0,
                    "episode/duplicate_probes": 0.0,
                }
            base_metrics.update(own)
            return base_metrics

    SQLiteDualDBEnvironment.__name__ = "SQLiteDualDBEnvironment"
    return SQLiteDualDBEnvironment


def register_sql_environment(
    name: str = "sqlite_dual_db",
    registry_fn: Optional[Callable[[str, Callable[..., Any]], Any]] = None,
    base_cls: Optional[Type[Any]] = None,
    episode_grade_cls: Optional[Type[Any]] = None,
    step_outcome_cls: Optional[Type[Any]] = None,
) -> Type[Any]:
    """Register `"sqlite_dual_db"` in `halo.environments.registry` without core edits."""
    env_cls = build_halo_environment_class(
        base_cls=base_cls,
        episode_grade_cls=episode_grade_cls,
        step_outcome_cls=step_outcome_cls,
    )
    if registry_fn is None:
        registry_mod = importlib.import_module("halo.environments.registry")
        registry_fn = getattr(registry_mod, "register_environment")

    def _factory(env_config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Any:
        merged = dict(env_config or {})
        merged.update(kwargs)
        return env_cls(**merged)

    registry_fn(name, _factory)
    return env_cls


def launch_environmental_grpo(
    argv: Optional[Sequence[str]] = None,
    env_name: str = "sqlite_dual_db",
    halo_script_path: Optional[str] = None,
) -> Any:
    """Register `"sqlite_dual_db"` and delegate to Halo's `environmental.py` `main()`.

    Allows running Async GRPO with our custom environment inside the stock Halo
    1.3.0 container with zero edits to Halo's core codebase:
        python3 competition_ft/sql_env.py --env_name=sqlite_dual_db ...
    """
    register_sql_environment(name=env_name)

    if argv is not None:
        sys.argv = [sys.argv[0], *list(argv)]

    if halo_script_path:
        script = Path(halo_script_path).resolve()
        spec = importlib.util.spec_from_file_location("halo_environmental_main", script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load Halo launcher from {script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.main()

    # Try standard import path first, then locate `scripts/training/grpo/environmental.py`.
    try:
        mod = importlib.import_module("scripts.training.grpo.environmental")
        return mod.main()
    except ImportError:
        candidates = [
            Path.cwd() / "scripts/training/grpo/environmental.py",
            Path(os.environ.get("HALO_ROOT", ""))
            / "scripts/training/grpo/environmental.py",
        ]
        for candidate in candidates:
            if candidate.is_file():
                spec = importlib.util.spec_from_file_location(
                    "halo_environmental_main", candidate
                )
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod.main()
        raise ImportError(
            "Could not import `scripts.training.grpo.environmental`. Run from the "
            "Halo repository root or set HALO_ROOT / pass --halo-script-path."
        )


if __name__ == "__main__":
    launch_environmental_grpo()
