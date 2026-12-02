"""SQLite WAL-backed trace and evaluation store implementing TraceStoreProtocol."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mini_agent.schemas import (
    EvalRunDetail,
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunDetail,
    RunEvent,
    RunFinishUpdate,
    RunRecord,
    StepRecord,
)
from mini_agent.trace.base import TraceNotFoundError

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    workspace TEXT NOT NULL,
    strategy TEXT NOT NULL,
    model TEXT NOT NULL,
    sandbox_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    total_turns INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    final_answer TEXT NOT NULL DEFAULT '',
    eval_run_id TEXT,
    eval_task_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_started_at ON runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_strategy ON runs(strategy, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_eval ON runs(eval_run_id, eval_task_id);

CREATE TABLE IF NOT EXISTS steps (
    step_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    turn INTEGER NOT NULL,
    step_type TEXT NOT NULL,
    thought TEXT,
    tool_name TEXT,
    tool_source TEXT,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    result_preview TEXT,
    result_full TEXT,
    ok INTEGER NOT NULL DEFAULT 1,
    error_msg TEXT,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    context_raw_tokens INTEGER NOT NULL DEFAULT 0,
    context_sent_tokens INTEGER NOT NULL DEFAULT 0,
    context_saved_tokens INTEGER NOT NULL DEFAULT 0,
    context_folded_count INTEGER NOT NULL DEFAULT 0,
    context_summarized_turns INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_steps_run_order ON steps(run_id, turn);
CREATE INDEX IF NOT EXISTS idx_steps_tool ON steps(step_type, tool_name);

CREATE TABLE IF NOT EXISTS run_diffs (
    diff_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    change_type TEXT NOT NULL,
    additions INTEGER NOT NULL DEFAULT 0,
    deletions INTEGER NOT NULL DEFAULT 0,
    unified_diff TEXT NOT NULL,
    original_content BLOB,
    new_content BLOB
);

CREATE INDEX IF NOT EXISTS idx_run_diffs_run_id ON run_diffs(run_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mode TEXT NOT NULL,
    model TEXT NOT NULL,
    strategy TEXT NOT NULL,
    task_count INTEGER NOT NULL DEFAULT 0,
    passed_count INTEGER NOT NULL DEFAULT 0,
    pass_rate REAL NOT NULL DEFAULT 0.0,
    avg_tokens REAL NOT NULL DEFAULT 0.0,
    avg_cost_usd REAL NOT NULL DEFAULT 0.0,
    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
    p50_latency_ms REAL NOT NULL DEFAULT 0.0,
    p95_latency_ms REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    report_md_path TEXT,
    report_html_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_started_at ON eval_runs(started_at DESC);

CREATE TABLE IF NOT EXISTS eval_results (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL REFERENCES eval_runs(eval_run_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    category TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    run_id TEXT,
    passed INTEGER NOT NULL DEFAULT 0,
    tests_passed INTEGER NOT NULL DEFAULT 0,
    tests_total INTEGER NOT NULL DEFAULT 0,
    turns INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    error_summary TEXT,
    UNIQUE(eval_run_id, task_id)
);

CREATE INDEX IF NOT EXISTS idx_eval_results_eval_run ON eval_results(eval_run_id, task_id);
"""


def _dt_to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _iso_to_dt(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * fraction
    lower = int(pos)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = pos - lower
    return float(sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight)


class SQLiteTraceStore:
    """Thread-safe SQLite WAL persistence for runs, trace steps, diffs, and evaluations."""

    def __init__(self, db_path: Path | str = Path("data/mini_agent.db")) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._write_lock = threading.RLock()
        self._conn_lock = threading.RLock()
        self._local = threading.local()
        self._connections: set[sqlite3.Connection] = set()
        self._memory_conn: sqlite3.Connection | None = None

        self._initialize_schema()

    def _open_connection(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self.db_path)
        conn = sqlite3.connect(
            target,
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        with self._conn_lock:
            self._connections.add(conn)
        return conn

    def _conn(self) -> sqlite3.Connection:
        if self._is_memory:
            with self._conn_lock:
                if self._memory_conn is None:
                    self._memory_conn = self._open_connection()
                return self._memory_conn

        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    @contextlib.contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory:
            with self._write_lock:
                yield self._conn()
        else:
            yield self._conn()

    def _initialize_schema(self) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def close(self) -> None:
        """Close all SQLite connections managed by this store."""
        with self._write_lock, self._conn_lock:
            for conn in list(self._connections):
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
            self._memory_conn = None
            if hasattr(self._local, "conn"):
                delattr(self._local, "conn")

    def __enter__(self) -> SQLiteTraceStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _assert_run_exists(self, conn: sqlite3.Connection, run_id: str) -> None:
        row = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise TraceNotFoundError(run_id)

    def create_run(self, run: RunRecord) -> str:
        """Persist the initial header and return its run_id."""
        with self._write_lock:
            conn = self._conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO runs (
                        run_id, task, workspace, strategy, model, sandbox_mode,
                        status, started_at, finished_at, duration_ms, total_turns,
                        prompt_tokens, completion_tokens, total_tokens, cached_tokens,
                        estimated_cost_usd, final_answer, eval_run_id, eval_task_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.task,
                        str(run.workspace),
                        run.strategy,
                        run.model,
                        run.sandbox_mode,
                        run.status,
                        _dt_to_iso(run.started_at),
                        _dt_to_iso(run.finished_at),
                        run.duration_ms,
                        run.total_turns,
                        run.prompt_tokens,
                        run.completion_tokens,
                        run.total_tokens,
                        run.cached_tokens,
                        run.estimated_cost_usd,
                        run.final_answer,
                        run.eval_run_id,
                        run.eval_task_id,
                    ),
                )
        return run.run_id

    def append_step(self, step: StepRecord) -> None:
        """Append a trace step to its run."""
        with self._write_lock:
            conn = self._conn()
            self._assert_run_exists(conn, step.run_id)
            with conn:
                conn.execute(
                    """
                    INSERT INTO steps (
                        step_id, run_id, turn, step_type, thought, tool_name, tool_source,
                        arguments_json, result_preview, result_full, ok, error_msg,
                        latency_ms, prompt_tokens, completion_tokens,
                        context_raw_tokens, context_sent_tokens, context_saved_tokens,
                        context_folded_count, context_summarized_turns, cost_usd, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        step.step_id,
                        step.run_id,
                        step.turn,
                        step.step_type,
                        step.thought,
                        step.tool_name,
                        step.tool_source,
                        json.dumps(step.arguments_json, ensure_ascii=False),
                        step.result_preview,
                        step.result_full,
                        1 if step.ok else 0,
                        step.error_msg,
                        step.latency_ms,
                        step.prompt_tokens,
                        step.completion_tokens,
                        step.context_raw_tokens,
                        step.context_sent_tokens,
                        step.context_saved_tokens,
                        step.context_folded_count,
                        step.context_summarized_turns,
                        step.cost_usd,
                        _dt_to_iso(step.created_at),
                    ),
                )

    def save_diffs(self, run_id: str, diffs: list[FileDiff]) -> None:
        """Replace the run's diff snapshot with the supplied collection."""
        with self._write_lock:
            conn = self._conn()
            self._assert_run_exists(conn, run_id)
            with conn:
                conn.execute("DELETE FROM run_diffs WHERE run_id = ?", (run_id,))
                for diff in diffs:
                    conn.execute(
                        """
                        INSERT INTO run_diffs (
                            diff_id, run_id, file_path, change_type,
                            additions, deletions, unified_diff,
                            original_content, new_content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            diff.diff_id,
                            run_id,
                            diff.file_path,
                            diff.change_type,
                            diff.additions,
                            diff.deletions,
                            diff.unified_diff,
                            sqlite3.Binary(diff.original_content)
                            if diff.original_content is not None
                            else None,
                            sqlite3.Binary(diff.new_content)
                            if diff.new_content is not None
                            else None,
                        ),
                    )

    def finish_run(self, run_id: str, summary: RunFinishUpdate) -> None:
        """Update the run header with its terminal outcome and totals."""
        with self._write_lock:
            conn = self._conn()
            self._assert_run_exists(conn, run_id)
            with conn:
                conn.execute(
                    """
                    UPDATE runs
                    SET status = ?,
                        finished_at = ?,
                        duration_ms = ?,
                        total_turns = ?,
                        prompt_tokens = ?,
                        completion_tokens = ?,
                        total_tokens = ?,
                        cached_tokens = ?,
                        estimated_cost_usd = ?,
                        final_answer = ?
                    WHERE run_id = ?
                    """,
                    (
                        summary.status,
                        _dt_to_iso(summary.finished_at),
                        summary.duration_ms,
                        summary.total_turns,
                        summary.prompt_tokens,
                        summary.completion_tokens,
                        summary.total_tokens,
                        summary.cached_tokens,
                        summary.estimated_cost_usd,
                        summary.final_answer,
                        run_id,
                    ),
                )

    def list_runs(self, limit: int = 50, strategy: str | None = None) -> list[RunRecord]:
        """Return the newest matching headers first, up to the requested limit."""
        if limit < 0:
            raise ValueError("limit must be nonnegative")
        if limit == 0:
            return []

        with self._read_conn() as conn:
            if strategy is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE strategy = ?
                    ORDER BY started_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (strategy, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM runs
                    ORDER BY started_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_run(row) for row in rows]

    def get_run_detail(self, run_id: str) -> RunDetail:
        """Load the run header, ordered steps and file diffs."""
        with self._read_conn() as conn:
            run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run_row is None:
                raise TraceNotFoundError(run_id)

            step_rows = conn.execute(
                """
                SELECT * FROM steps
                WHERE run_id = ?
                ORDER BY turn ASC, rowid ASC
                """,
                (run_id,),
            ).fetchall()
            diff_rows = conn.execute(
                """
                SELECT * FROM run_diffs
                WHERE run_id = ?
                ORDER BY rowid ASC
                """,
                (run_id,),
            ).fetchall()
        return RunDetail(
            run=self._row_to_run(run_row),
            steps=[self._row_to_step(row) for row in step_rows],
            diffs=[self._row_to_diff(row) for row in diff_rows],
        )

    def save_eval_run(self, eval_run: EvalRunRecord, results: list[EvalTaskResult]) -> str:
        """Upsert the header and supplied outcomes by task ID for resumable evaluation."""
        with self._write_lock:
            conn = self._conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO eval_runs (
                        eval_run_id, name, mode, model, strategy,
                        task_count, passed_count, pass_rate,
                        avg_tokens, avg_cost_usd, avg_latency_ms,
                        p50_latency_ms, p95_latency_ms,
                        started_at, finished_at, report_md_path, report_html_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(eval_run_id) DO UPDATE SET
                        name = excluded.name,
                        mode = excluded.mode,
                        model = excluded.model,
                        strategy = excluded.strategy,
                        task_count = excluded.task_count,
                        passed_count = excluded.passed_count,
                        pass_rate = excluded.pass_rate,
                        avg_tokens = excluded.avg_tokens,
                        avg_cost_usd = excluded.avg_cost_usd,
                        avg_latency_ms = excluded.avg_latency_ms,
                        p50_latency_ms = excluded.p50_latency_ms,
                        p95_latency_ms = excluded.p95_latency_ms,
                        started_at = excluded.started_at,
                        finished_at = excluded.finished_at,
                        report_md_path = excluded.report_md_path,
                        report_html_path = excluded.report_html_path
                    """,
                    (
                        eval_run.eval_run_id,
                        eval_run.name,
                        eval_run.mode,
                        eval_run.model,
                        eval_run.strategy,
                        eval_run.task_count,
                        eval_run.passed_count,
                        eval_run.pass_rate,
                        eval_run.avg_tokens,
                        eval_run.avg_cost_usd,
                        eval_run.avg_latency_ms,
                        eval_run.p50_latency_ms,
                        eval_run.p95_latency_ms,
                        _dt_to_iso(eval_run.started_at),
                        _dt_to_iso(eval_run.finished_at),
                        str(eval_run.report_md_path) if eval_run.report_md_path else None,
                        str(eval_run.report_html_path) if eval_run.report_html_path else None,
                    ),
                )
                for res in results:
                    conn.execute(
                        """
                        INSERT INTO eval_results (
                            id, eval_run_id, task_id, category, difficulty,
                            run_id, passed, tests_passed, tests_total,
                            turns, total_tokens, cost_usd, duration_ms, error_summary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(eval_run_id, task_id) DO UPDATE SET
                            id = excluded.id,
                            category = excluded.category,
                            difficulty = excluded.difficulty,
                            run_id = excluded.run_id,
                            passed = excluded.passed,
                            tests_passed = excluded.tests_passed,
                            tests_total = excluded.tests_total,
                            turns = excluded.turns,
                            total_tokens = excluded.total_tokens,
                            cost_usd = excluded.cost_usd,
                            duration_ms = excluded.duration_ms,
                            error_summary = excluded.error_summary
                        """,
                        (
                            res.id,
                            eval_run.eval_run_id,
                            res.task_id,
                            res.category,
                            res.difficulty,
                            res.run_id,
                            1 if res.passed else 0,
                            res.tests_passed,
                            res.tests_total,
                            res.turns,
                            res.total_tokens,
                            res.cost_usd,
                            res.duration_ms,
                            res.error_summary,
                        ),
                    )
        return eval_run.eval_run_id

    def list_eval_runs(self) -> list[EvalRunRecord]:
        """List evaluation headers, newest first."""
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY started_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_eval_run(row) for row in rows]

    def get_eval_detail(self, eval_run_id: str) -> EvalRunDetail:
        """Load an evaluation header and its task outcomes."""
        with self._read_conn() as conn:
            header = conn.execute(
                "SELECT * FROM eval_runs WHERE eval_run_id = ?", (eval_run_id,)
            ).fetchone()
            if header is None:
                raise TraceNotFoundError(eval_run_id)

            result_rows = conn.execute(
                """
                SELECT * FROM eval_results
                WHERE eval_run_id = ?
                ORDER BY task_id ASC, rowid ASC
                """,
                (eval_run_id,),
            ).fetchall()
        return EvalRunDetail(
            eval_run=self._row_to_eval_run(header),
            results=[self._row_to_eval_result(row) for row in result_rows],
        )

    def export_run_jsonl(self, run_id: str, out_path: Path) -> Path:
        """Write UTF-8 JSONL in event order, one RunEvent per line, and return its path."""
        detail = self.get_run_detail(run_id)
        run = detail.run
        events: list[RunEvent] = [
            RunEvent(
                run_id=run.run_id,
                turn=0,
                event_type="run_started",
                timestamp=run.started_at,
                payload={
                    "task": run.task,
                    "workspace": str(run.workspace),
                    "strategy": run.strategy,
                    "model": run.model,
                    "sandbox_mode": run.sandbox_mode,
                    "eval_run_id": run.eval_run_id,
                    "eval_task_id": run.eval_task_id,
                },
            )
        ]

        seen_turns: set[int] = set()
        last_ts = run.started_at
        for step in detail.steps:
            last_ts = step.created_at
            if step.turn > 0 and step.turn not in seen_turns:
                seen_turns.add(step.turn)
                events.append(
                    RunEvent(
                        run_id=run.run_id,
                        turn=step.turn,
                        event_type="turn_started",
                        timestamp=step.created_at,
                        payload={"turn": step.turn},
                    )
                )

            if step.step_type == "context_compact":
                events.append(
                    RunEvent(
                        run_id=run.run_id,
                        turn=step.turn,
                        event_type="context_compacted",
                        timestamp=step.created_at,
                        payload={
                            "step_id": step.step_id,
                            "raw_tokens": step.context_raw_tokens,
                            "sent_tokens": step.context_sent_tokens,
                            "saved_tokens": step.context_saved_tokens,
                            "folded_count": step.context_folded_count,
                            "summarized_turns": step.context_summarized_turns,
                        },
                    )
                )
            elif step.step_type == "llm_call":
                events.append(
                    RunEvent(
                        run_id=run.run_id,
                        turn=step.turn,
                        event_type="llm_responded",
                        timestamp=step.created_at,
                        payload={
                            "step_id": step.step_id,
                            "ok": step.ok,
                            "thought": step.thought,
                            "error_msg": step.error_msg,
                            "latency_ms": step.latency_ms,
                            "prompt_tokens": step.prompt_tokens,
                            "completion_tokens": step.completion_tokens,
                            "cost_usd": step.cost_usd,
                            "context_raw_tokens": step.context_raw_tokens,
                            "context_sent_tokens": step.context_sent_tokens,
                            "context_saved_tokens": step.context_saved_tokens,
                        },
                    )
                )
            elif step.step_type in {"tool_call", "mcp_call"}:
                events.append(
                    RunEvent(
                        run_id=run.run_id,
                        turn=step.turn,
                        event_type="tool_finished",
                        timestamp=step.created_at,
                        payload={
                            "step_id": step.step_id,
                            "step_type": step.step_type,
                            "tool_name": step.tool_name,
                            "tool_source": step.tool_source,
                            "arguments": step.arguments_json,
                            "ok": step.ok,
                            "error_msg": step.error_msg,
                            "latency_ms": step.latency_ms,
                            "result_preview": step.result_preview,
                            "result_full": step.result_full,
                        },
                    )
                )
            elif step.step_type == "final" and run.status == "running":
                events.append(
                    RunEvent(
                        run_id=run.run_id,
                        turn=step.turn,
                        event_type="llm_responded",
                        timestamp=step.created_at,
                        payload={
                            "step_id": step.step_id,
                            "is_final": True,
                            "content": step.result_full or step.result_preview or "",
                        },
                    )
                )

        if detail.diffs:
            events.append(
                RunEvent(
                    run_id=run.run_id,
                    turn=run.total_turns,
                    event_type="diff_updated",
                    timestamp=run.finished_at or last_ts,
                    payload={
                        "count": len(detail.diffs),
                        "files": [
                            {
                                "diff_id": d.diff_id,
                                "file_path": d.file_path,
                                "change_type": d.change_type,
                                "additions": d.additions,
                                "deletions": d.deletions,
                            }
                            for d in detail.diffs
                        ],
                    },
                )
            )

        if run.status != "running" or run.finished_at is not None:
            events.append(
                RunEvent(
                    run_id=run.run_id,
                    turn=run.total_turns,
                    event_type="run_finished",
                    timestamp=run.finished_at or last_ts,
                    payload={
                        "status": run.status,
                        "total_turns": run.total_turns,
                        "duration_ms": run.duration_ms,
                        "prompt_tokens": run.prompt_tokens,
                        "completion_tokens": run.completion_tokens,
                        "total_tokens": run.total_tokens,
                        "cached_tokens": run.cached_tokens,
                        "estimated_cost_usd": run.estimated_cost_usd,
                        "final_answer": run.final_answer,
                    },
                )
            )

        target_path = Path(out_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("w", encoding="utf-8", newline="\n") as fh:
            for event in events:
                fh.write(event.model_dump_json())
                fh.write("\n")
        return target_path

    def _compute_run_slice_stats(self, strategy: str | None = None) -> dict[str, Any]:
        with self._read_conn() as conn:
            if strategy is not None:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE strategy = ?", (strategy,)
                ).fetchall()
                ctx_row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(s.context_raw_tokens), 0) AS raw_tokens,
                        COALESCE(SUM(s.context_sent_tokens), 0) AS sent_tokens,
                        COALESCE(SUM(s.context_saved_tokens), 0) AS saved_tokens,
                        COALESCE(SUM(s.context_folded_count), 0) AS folded_count,
                        COALESCE(SUM(s.context_summarized_turns), 0) AS summarized_turns
                    FROM steps s
                    JOIN runs r ON r.run_id = s.run_id
                    WHERE s.step_type = 'llm_call' AND r.strategy = ?
                    """,
                    (strategy,),
                ).fetchone()
            else:
                rows = conn.execute("SELECT * FROM runs").fetchall()
                ctx_row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(context_raw_tokens), 0) AS raw_tokens,
                        COALESCE(SUM(context_sent_tokens), 0) AS sent_tokens,
                        COALESCE(SUM(context_saved_tokens), 0) AS saved_tokens,
                        COALESCE(SUM(context_folded_count), 0) AS folded_count,
                        COALESCE(SUM(context_summarized_turns), 0) AS summarized_turns
                    FROM steps
                    WHERE step_type = 'llm_call'
                    """
                ).fetchone()

        total_runs = len(rows)
        completed_runs = sum(1 for r in rows if r["status"] == "completed")
        failed_runs = sum(1 for r in rows if r["status"] == "failed")
        budget_exceeded_runs = sum(1 for r in rows if r["status"] == "budget_exceeded")
        cancelled_runs = sum(1 for r in rows if r["status"] == "cancelled")
        running_runs = sum(1 for r in rows if r["status"] == "running")
        finished_runs = total_runs - running_runs

        durations = sorted(
            float(r["duration_ms"]) for r in rows if r["status"] != "running"
        )
        if not durations and rows:
            durations = sorted(float(r["duration_ms"]) for r in rows)

        total_prompt = sum(int(r["prompt_tokens"]) for r in rows)
        total_completion = sum(int(r["completion_tokens"]) for r in rows)
        total_tokens = sum(int(r["total_tokens"]) for r in rows)
        total_cached = sum(int(r["cached_tokens"]) for r in rows)
        total_cost = sum(float(r["estimated_cost_usd"]) for r in rows)
        total_turns = sum(int(r["total_turns"]) for r in rows)

        raw_ctx = int(ctx_row["raw_tokens"]) if ctx_row is not None else 0
        sent_ctx = int(ctx_row["sent_tokens"]) if ctx_row is not None else 0
        saved_ctx = int(ctx_row["saved_tokens"]) if ctx_row is not None else 0
        folded_cnt = int(ctx_row["folded_count"]) if ctx_row is not None else 0
        summarized_cnt = int(ctx_row["summarized_turns"]) if ctx_row is not None else 0

        return {
            "total_runs": total_runs,
            "finished_runs": finished_runs,
            "completed_runs": completed_runs,
            "failed_runs": failed_runs,
            "budget_exceeded_runs": budget_exceeded_runs,
            "cancelled_runs": cancelled_runs,
            "running_runs": running_runs,
            "success_rate": (completed_runs / finished_runs) if finished_runs > 0 else 0.0,
            "avg_duration_ms": (sum(durations) / len(durations)) if durations else 0.0,
            "p50_duration_ms": _percentile(durations, 0.50),
            "p95_duration_ms": _percentile(durations, 0.95),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "total_cached_tokens": total_cached,
            "total_cost_usd": total_cost,
            "avg_tokens_per_run": (total_tokens / total_runs) if total_runs > 0 else 0.0,
            "avg_cost_usd_per_run": (total_cost / total_runs) if total_runs > 0 else 0.0,
            "avg_turns_per_run": (total_turns / total_runs) if total_runs > 0 else 0.0,
            "total_context_raw_tokens": raw_ctx,
            "total_context_sent_tokens": sent_ctx,
            "total_context_saved_tokens": saved_ctx,
            "total_context_folded_count": folded_cnt,
            "total_context_summarized_turns": summarized_cnt,
            "context_savings_rate": (saved_ctx / raw_ctx) if raw_ctx > 0 else 0.0,
        }

    def get_tool_stats(self, strategy: str | None = None) -> list[dict[str, Any]]:
        """Return per-tool call volume, success rate, and average latency."""
        with self._read_conn() as conn:
            if strategy is not None:
                rows = conn.execute(
                    """
                    SELECT
                        COALESCE(s.tool_name, 'unknown') AS tool_name,
                        COALESCE(s.tool_source, 'builtin') AS tool_source,
                        COUNT(*) AS call_count,
                        SUM(CASE WHEN s.ok = 1 THEN 1 ELSE 0 END) AS success_count,
                        SUM(CASE WHEN s.ok = 0 THEN 1 ELSE 0 END) AS failure_count,
                        AVG(s.latency_ms) AS avg_latency_ms
                    FROM steps s
                    JOIN runs r ON r.run_id = s.run_id
                    WHERE s.step_type IN ('tool_call', 'mcp_call') AND r.strategy = ?
                    GROUP BY s.tool_name, s.tool_source
                    ORDER BY call_count DESC, tool_name ASC
                    """,
                    (strategy,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        COALESCE(tool_name, 'unknown') AS tool_name,
                        COALESCE(tool_source, 'builtin') AS tool_source,
                        COUNT(*) AS call_count,
                        SUM(CASE WHEN ok = 1 THEN 1 ELSE 0 END) AS success_count,
                        SUM(CASE WHEN ok = 0 THEN 1 ELSE 0 END) AS failure_count,
                        AVG(latency_ms) AS avg_latency_ms
                    FROM steps
                    WHERE step_type IN ('tool_call', 'mcp_call')
                    GROUP BY tool_name, tool_source
                    ORDER BY call_count DESC, tool_name ASC
                    """
                ).fetchall()

        stats: list[dict[str, Any]] = []
        for row in rows:
            count = int(row["call_count"])
            successes = int(row["success_count"] or 0)
            failures = int(row["failure_count"] or 0)
            stats.append(
                {
                    "tool_name": str(row["tool_name"]),
                    "tool_source": str(row["tool_source"]),
                    "call_count": count,
                    "success_count": successes,
                    "failure_count": failures,
                    "success_rate": (successes / count) if count > 0 else 0.0,
                    "avg_latency_ms": float(row["avg_latency_ms"] or 0.0),
                }
            )
        return stats

    def get_strategy_comparison(self) -> dict[str, Any]:
        """Compare baseline vs optimized aggregate run performance and savings."""
        baseline = self._compute_run_slice_stats("baseline")
        optimized = self._compute_run_slice_stats("optimized")

        base_tokens = baseline["avg_tokens_per_run"]
        opt_tokens = optimized["avg_tokens_per_run"]
        token_savings_rate = (
            (base_tokens - opt_tokens) / base_tokens if base_tokens > 0 else 0.0
        )

        base_cost = baseline["avg_cost_usd_per_run"]
        opt_cost = optimized["avg_cost_usd_per_run"]
        cost_savings_rate = (base_cost - opt_cost) / base_cost if base_cost > 0 else 0.0

        return {
            "baseline": baseline,
            "optimized": optimized,
            "token_savings_rate": token_savings_rate,
            "cost_savings_rate": cost_savings_rate,
            "success_rate_delta": optimized["success_rate"] - baseline["success_rate"],
            "avg_duration_delta_ms": optimized["avg_duration_ms"] - baseline["avg_duration_ms"],
        }

    def get_aggregate_stats(self, strategy: str | None = None) -> dict[str, Any]:
        """Return overall KPIs, strategy comparison, and per-tool invocation stats."""
        summary = self._compute_run_slice_stats(strategy)
        comparison = self.get_strategy_comparison()
        summary["by_strategy"] = {
            "baseline": comparison["baseline"],
            "optimized": comparison["optimized"],
        }
        summary["strategy_comparison"] = comparison
        summary["tool_stats"] = self.get_tool_stats(strategy)
        return summary

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            run_id=str(row["run_id"]),
            task=str(row["task"]),
            workspace=Path(str(row["workspace"])),
            strategy=row["strategy"],
            model=str(row["model"]),
            sandbox_mode=str(row["sandbox_mode"]),
            status=row["status"],
            started_at=_iso_to_dt(row["started_at"]),
            finished_at=_iso_to_dt(row["finished_at"]),
            duration_ms=float(row["duration_ms"]),
            total_turns=int(row["total_turns"]),
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            total_tokens=int(row["total_tokens"]),
            cached_tokens=int(row["cached_tokens"]),
            estimated_cost_usd=float(row["estimated_cost_usd"]),
            final_answer=str(row["final_answer"]),
            eval_run_id=row["eval_run_id"],
            eval_task_id=row["eval_task_id"],
        )

    @staticmethod
    def _row_to_step(row: sqlite3.Row) -> StepRecord:
        raw_args = row["arguments_json"]
        arguments = json.loads(raw_args) if raw_args else {}
        return StepRecord(
            step_id=str(row["step_id"]),
            run_id=str(row["run_id"]),
            turn=int(row["turn"]),
            step_type=row["step_type"],
            thought=row["thought"],
            tool_name=row["tool_name"],
            tool_source=row["tool_source"],
            arguments_json=arguments,
            result_preview=row["result_preview"],
            result_full=row["result_full"],
            ok=bool(row["ok"]),
            error_msg=row["error_msg"],
            latency_ms=float(row["latency_ms"]),
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            context_raw_tokens=int(row["context_raw_tokens"]),
            context_sent_tokens=int(row["context_sent_tokens"]),
            context_saved_tokens=int(row["context_saved_tokens"]),
            context_folded_count=int(row["context_folded_count"]),
            context_summarized_turns=int(row["context_summarized_turns"]),
            cost_usd=float(row["cost_usd"]),
            created_at=_iso_to_dt(row["created_at"]),
        )

    @staticmethod
    def _row_to_diff(row: sqlite3.Row) -> FileDiff:
        orig = row["original_content"]
        new = row["new_content"]
        return FileDiff(
            diff_id=str(row["diff_id"]),
            run_id=str(row["run_id"]),
            file_path=str(row["file_path"]),
            change_type=row["change_type"],
            additions=int(row["additions"]),
            deletions=int(row["deletions"]),
            unified_diff=str(row["unified_diff"]),
            original_content=bytes(orig) if orig is not None else None,
            new_content=bytes(new) if new is not None else None,
        )

    @staticmethod
    def _row_to_eval_run(row: sqlite3.Row) -> EvalRunRecord:
        return EvalRunRecord(
            eval_run_id=str(row["eval_run_id"]),
            name=str(row["name"]),
            mode=row["mode"],
            model=str(row["model"]),
            strategy=row["strategy"],
            task_count=int(row["task_count"]),
            passed_count=int(row["passed_count"]),
            pass_rate=float(row["pass_rate"]),
            avg_tokens=float(row["avg_tokens"]),
            avg_cost_usd=float(row["avg_cost_usd"]),
            avg_latency_ms=float(row["avg_latency_ms"]),
            p50_latency_ms=float(row["p50_latency_ms"]),
            p95_latency_ms=float(row["p95_latency_ms"]),
            started_at=_iso_to_dt(row["started_at"]),
            finished_at=_iso_to_dt(row["finished_at"]),
            report_md_path=Path(str(row["report_md_path"])) if row["report_md_path"] else None,
            report_html_path=Path(str(row["report_html_path"]))
            if row["report_html_path"]
            else None,
        )

    @staticmethod
    def _row_to_eval_result(row: sqlite3.Row) -> EvalTaskResult:
        return EvalTaskResult(
            id=str(row["id"]),
            eval_run_id=str(row["eval_run_id"]),
            task_id=str(row["task_id"]),
            category=row["category"],
            difficulty=row["difficulty"],
            run_id=row["run_id"],
            passed=bool(row["passed"]),
            tests_passed=int(row["tests_passed"]),
            tests_total=int(row["tests_total"]),
            turns=int(row["turns"]),
            total_tokens=int(row["total_tokens"]),
            cost_usd=float(row["cost_usd"]),
            duration_ms=float(row["duration_ms"]),
            error_summary=row["error_summary"],
        )
