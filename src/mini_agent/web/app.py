"""FastAPI application factory, event broker, storage fallback, and runtime hooks."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import mimetypes
import os
import re
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_agent import __version__
from mini_agent.config import Settings
from mini_agent.schemas import (
    Category,
    Difficulty,
    EvalConfig,
    EvalMode,
    EvalRunDetail,
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunDetail,
    RunEvent,
    RunFinishUpdate,
    RunRecord,
    StepRecord,
    StrategyName,
)
from mini_agent.trace import (
    TraceNotFoundError,
    TraceStoreProtocol,
    estimate_cost_usd,
    estimate_tokens,
)

from .public_demo import SAMPLE_FILE, SAMPLE_FIXED, PublicDemo, prepare_demo_settings

# Prevent Windows registry misconfiguration from serving .js as text/plain under nosniff.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")

STATIC_DIR = Path(__file__).resolve().parent / "static"
CANONICAL_CATEGORIES: tuple[Category, ...] = (
    "algorithm",
    "parser",
    "multi_file",
    "long_context",
    "testing",
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


def sanitize_filename_token(value: str) -> str:
    """Restrict an identifier to safe header filename characters."""
    cleaned = _SAFE_FILENAME_RE.sub("_", value).strip("._-")
    return cleaned or "export"


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]. Returns 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def validate_relative_workspace_path(workspace: Path, raw_path: str) -> tuple[str, Path]:
    """Validate that raw_path stays strictly inside workspace with no traversal or symlink escape.

    Returns (normalized_posix_rel_path, resolved_target_path).
    Raises ValueError on any path traversal, absolute path, drive letter, null byte, or escape.
    """
    if not isinstance(raw_path, str):
        raise ValueError("file_path must be a string")
    if "\x00" in raw_path:
        raise ValueError("file_path contains null byte")
    stripped = raw_path.strip()
    if not stripped:
        raise ValueError("file_path must not be empty")
    if stripped.startswith(("/", "\\")):
        raise ValueError("absolute paths are forbidden")

    win_path = PureWindowsPath(stripped)
    posix_path = PurePosixPath(stripped.replace("\\", "/"))
    if win_path.is_absolute() or posix_path.is_absolute() or win_path.drive:
        raise ValueError("absolute or drive-qualified paths are forbidden")

    raw_segments = re.split(r"[/\\]+", stripped)
    clean_segments: list[str] = []
    for segment in raw_segments:
        if segment in ("", "."):
            continue
        if segment == "..":
            raise ValueError("parent directory traversal ('..') is forbidden")
        if ":" in segment:
            raise ValueError("drive letters or alternate data streams are forbidden")
        clean_segments.append(segment)

    if not clean_segments:
        raise ValueError("file_path resolves to workspace root")

    workspace_root = workspace.resolve()
    current = workspace_root
    for segment in clean_segments:
        current = current / segment
        if current.is_symlink():
            raise ValueError("symlinks cannot be rolled back across workspace boundary")
        if current.exists():
            resolved_part = current.resolve()
            if not resolved_part.is_relative_to(workspace_root):
                raise ValueError("path escapes workspace via symbolic link")

    resolved_target = current.resolve(strict=False)
    if not resolved_target.is_relative_to(workspace_root) or resolved_target == workspace_root:
        raise ValueError("resolved target escapes workspace root")

    normalized_rel = "/".join(clean_segments)
    return normalized_rel, resolved_target


def run_detail_to_events(detail: RunDetail) -> list[RunEvent]:
    """Convert a persisted RunDetail into canonical ordered RunEvent objects."""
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
            },
        )
    ]

    seen_turns: set[int] = set()
    for step in detail.steps:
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
                        "latency_ms": step.latency_ms,
                    },
                )
            )
        elif step.step_type in ("tool_call", "mcp_call"):
            events.append(
                RunEvent(
                    run_id=run.run_id,
                    turn=step.turn,
                    event_type="tool_started",
                    timestamp=step.created_at,
                    payload={
                        "step_id": step.step_id,
                        "step_type": step.step_type,
                        "tool_name": step.tool_name or "",
                        "tool_source": step.tool_source or "builtin",
                        "arguments": step.arguments_json,
                    },
                )
            )
            events.append(
                RunEvent(
                    run_id=run.run_id,
                    turn=step.turn,
                    event_type="tool_finished",
                    timestamp=step.created_at,
                    payload={
                        "step_id": step.step_id,
                        "step_type": step.step_type,
                        "tool_name": step.tool_name or "",
                        "tool_source": step.tool_source or "builtin",
                        "ok": step.ok,
                        "error_msg": step.error_msg,
                        "result_preview": step.result_preview or "",
                        "latency_ms": step.latency_ms,
                    },
                )
            )
        else:
            events.append(
                RunEvent(
                    run_id=run.run_id,
                    turn=step.turn,
                    event_type="llm_responded",
                    timestamp=step.created_at,
                    payload={
                        "step_id": step.step_id,
                        "step_type": step.step_type,
                        "thought": step.thought or "",
                        "result_preview": step.result_preview or "",
                        "prompt_tokens": step.prompt_tokens,
                        "completion_tokens": step.completion_tokens,
                        "cost_usd": step.cost_usd,
                        "latency_ms": step.latency_ms,
                        "ok": step.ok,
                        "error_msg": step.error_msg,
                    },
                )
            )

    if detail.diffs:
        events.append(
            RunEvent(
                run_id=run.run_id,
                turn=run.total_turns,
                event_type="diff_updated",
                timestamp=run.finished_at or run.started_at,
                payload={
                    "file_count": len(detail.diffs),
                    "files": [d.file_path for d in detail.diffs],
                    "additions": sum(d.additions for d in detail.diffs),
                    "deletions": sum(d.deletions for d in detail.diffs),
                },
            )
        )

    if run.status != "running":
        events.append(
            RunEvent(
                run_id=run.run_id,
                turn=run.total_turns,
                event_type="run_finished",
                timestamp=run.finished_at or datetime.now(UTC),
                payload={
                    "status": run.status,
                    "duration_ms": run.duration_ms,
                    "total_turns": run.total_turns,
                    "total_tokens": run.total_tokens,
                    "estimated_cost_usd": run.estimated_cost_usd,
                    "final_answer": run.final_answer,
                },
            )
        )

    return events


class InMemoryTraceStore:
    """Thread-safe TraceStoreProtocol implementation for standalone runs and testing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: dict[str, RunRecord] = {}
        self._steps: dict[str, list[StepRecord]] = {}
        self._diffs: dict[str, list[FileDiff]] = {}
        self._eval_runs: dict[str, EvalRunRecord] = {}
        self._eval_results: dict[str, dict[str, EvalTaskResult]] = {}

    def create_run(self, run: RunRecord) -> str:
        with self._lock:
            stored = run.model_copy(deep=True)
            self._runs[stored.run_id] = stored
            self._steps.setdefault(stored.run_id, [])
            self._diffs.setdefault(stored.run_id, [])
            return stored.run_id

    def append_step(self, step: StepRecord) -> None:
        with self._lock:
            if step.run_id not in self._runs:
                raise TraceNotFoundError(step.run_id)
            self._steps[step.run_id].append(step.model_copy(deep=True))

    def save_diffs(self, run_id: str, diffs: list[FileDiff]) -> None:
        with self._lock:
            if run_id not in self._runs:
                raise TraceNotFoundError(run_id)
            normalized: list[FileDiff] = []
            for diff in diffs:
                copy = diff.model_copy(deep=True)
                if copy.run_id is None:
                    copy = copy.model_copy(update={"run_id": run_id})
                normalized.append(copy)
            self._diffs[run_id] = normalized

    def finish_run(self, run_id: str, summary: RunFinishUpdate) -> None:
        with self._lock:
            existing = self._runs.get(run_id)
            if existing is None:
                raise TraceNotFoundError(run_id)
            self._runs[run_id] = existing.model_copy(
                update={
                    "status": summary.status,
                    "finished_at": summary.finished_at,
                    "duration_ms": summary.duration_ms,
                    "total_turns": summary.total_turns,
                    "final_answer": summary.final_answer,
                    "prompt_tokens": summary.prompt_tokens,
                    "completion_tokens": summary.completion_tokens,
                    "total_tokens": summary.total_tokens,
                    "cached_tokens": summary.cached_tokens,
                    "estimated_cost_usd": summary.estimated_cost_usd,
                }
            )

    def list_runs(self, limit: int = 50, strategy: str | None = None) -> list[RunRecord]:
        with self._lock:
            runs = list(self._runs.values())
            if strategy is not None:
                runs = [r for r in runs if r.strategy == strategy]
            runs.sort(key=lambda r: r.started_at, reverse=True)
            return [r.model_copy(deep=True) for r in runs[: max(0, limit)]]

    def get_run_detail(self, run_id: str) -> RunDetail:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                raise TraceNotFoundError(run_id)
            steps = [s.model_copy(deep=True) for s in self._steps.get(run_id, [])]
            diffs = [d.model_copy(deep=True) for d in self._diffs.get(run_id, [])]
            return RunDetail(run=run.model_copy(deep=True), steps=steps, diffs=diffs)

    def save_eval_run(self, eval_run: EvalRunRecord, results: list[EvalTaskResult]) -> str:
        with self._lock:
            stored = eval_run.model_copy(deep=True)
            self._eval_runs[stored.eval_run_id] = stored
            bucket = self._eval_results.setdefault(stored.eval_run_id, {})
            for result in results:
                bucket[result.task_id] = result.model_copy(deep=True)
            return stored.eval_run_id

    def list_eval_runs(self) -> list[EvalRunRecord]:
        with self._lock:
            runs = sorted(self._eval_runs.values(), key=lambda r: r.started_at, reverse=True)
            return [r.model_copy(deep=True) for r in runs]

    def get_eval_detail(self, eval_run_id: str) -> EvalRunDetail:
        with self._lock:
            eval_run = self._eval_runs.get(eval_run_id)
            if eval_run is None:
                raise TraceNotFoundError(eval_run_id)
            results = [
                r.model_copy(deep=True)
                for r in sorted(
                    self._eval_results.get(eval_run_id, {}).values(),
                    key=lambda item: item.task_id,
                )
            ]
            return EvalRunDetail(eval_run=eval_run.model_copy(deep=True), results=results)

    def export_run_jsonl(self, run_id: str, out_path: Path) -> Path:
        detail = self.get_run_detail(run_id)
        events = run_detail_to_events(detail)
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [event.model_dump_json() for event in events]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return target


@dataclass
class _RunChannel:
    events: list[RunEvent] = field(default_factory=list)
    closed: bool = False
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[RunEvent | None]]] = field(
        default_factory=list
    )


class RunEventBroker:
    """Thread-safe SSE pub/sub broker with replay buffer per active/recent run."""

    def __init__(self, max_cached_runs: int = 64) -> None:
        self._lock = threading.RLock()
        self._channels: dict[str, _RunChannel] = {}
        self._order: deque[str] = deque()
        self._max_cached_runs = max_cached_runs

    def register(self, run_id: str) -> None:
        with self._lock:
            if run_id not in self._channels:
                self._channels[run_id] = _RunChannel()
                self._order.append(run_id)
                self._evict_if_needed()

    def has_channel(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._channels

    def publish(self, event: RunEvent) -> None:
        with self._lock:
            channel = self._channels.get(event.run_id)
            if channel is None:
                channel = _RunChannel()
                self._channels[event.run_id] = channel
                self._order.append(event.run_id)
                self._evict_if_needed()
            channel.events.append(event)
            subs = list(channel.subscribers)
        for loop, queue in subs:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                except RuntimeError:
                    pass

    def close(self, run_id: str) -> None:
        with self._lock:
            channel = self._channels.get(run_id)
            if channel is None or channel.closed:
                return
            channel.closed = True
            subs = list(channel.subscribers)
        for loop, queue in subs:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, None)
                except RuntimeError:
                    pass

    def subscribe(
        self, run_id: str, loop: asyncio.AbstractEventLoop
    ) -> tuple[list[RunEvent], bool, asyncio.Queue[RunEvent | None] | None]:
        """Atomically snapshot existing events and subscribe to future ones if still open."""
        with self._lock:
            channel = self._channels.get(run_id)
            if channel is None:
                return [], True, None
            backlog = list(channel.events)
            if channel.closed:
                return backlog, True, None
            queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
            channel.subscribers.append((loop, queue))
            return backlog, False, queue

    def unsubscribe(
        self,
        run_id: str,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[RunEvent | None],
    ) -> None:
        with self._lock:
            channel = self._channels.get(run_id)
            if channel is None:
                return
            channel.subscribers = [
                pair for pair in channel.subscribers if pair != (loop, queue)
            ]

    def _evict_if_needed(self) -> None:
        while len(self._order) > self._max_cached_runs:
            oldest = self._order[0]
            channel = self._channels.get(oldest)
            if channel is not None and not channel.closed:
                break
            self._order.popleft()
            self._channels.pop(oldest, None)


class CreateRunRequest(BaseModel):
    """Payload accepted by POST /api/runs."""

    task: str = Field(min_length=1, max_length=10000)
    workspace: str = Field(default=".")
    strategy: StrategyName = "optimized"
    mode: EvalMode = "mock"
    model: str | None = None
    max_turns: int | None = Field(default=None, ge=1, le=50)
    token_budget: int | None = Field(default=None, ge=256, le=200000)


class EvalRunTriggerRequest(BaseModel):
    """Payload accepted by POST /api/evals/run."""

    mode: EvalMode = "mock"
    compare: bool = True
    strategy: StrategyName = "optimized"
    model: str | None = None
    task_ids: list[str] = Field(default_factory=list)
    concurrency: int = Field(default=1, ge=1, le=8)
    wait: bool = False


class EvalJobState(BaseModel):
    """State of a background or completed evaluation job."""

    job_id: str = Field(default_factory=lambda: str(uuid4()))
    status: str = "queued"
    mode: EvalMode = "mock"
    compare: bool = True
    strategy: StrategyName = "optimized"
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    baseline_eval_run_id: str | None = None
    optimized_eval_run_id: str | None = None
    eval_run_ids: list[str] = Field(default_factory=list)
    message: str = ""
    error: str | None = None


RunExecutor = Callable[
    [RunRecord, CreateRunRequest, Callable[[RunEvent], None], TraceStoreProtocol, Settings],
    None,
]
EvalExecutor = Callable[
    [EvalRunTriggerRequest, TraceStoreProtocol, Settings],
    dict[str, Any],
]
RollbackHandler = Callable[[RunDetail, str | None], dict[str, Any]]


@dataclass
class WebAppContext:
    """Shared dependencies attached to app.state.web_ctx."""

    store: TraceStoreProtocol
    settings: Settings
    broker: RunEventBroker
    run_executor: RunExecutor
    eval_executor: EvalExecutor
    rollback_handler: RollbackHandler
    custom_run_executor: bool = False
    custom_eval_executor: bool = False
    public_demo: PublicDemo | None = None
    eval_jobs: dict[str, EvalJobState] = field(default_factory=dict)
    eval_jobs_lock: threading.RLock = field(default_factory=threading.RLock)


def load_default_store(settings: Settings) -> TraceStoreProtocol:
    """Lazy-load SQLiteTraceStore from Pkg 2 when available, else fallback to InMemoryTraceStore."""
    try:
        mod = importlib.import_module("mini_agent.trace.store")
        cls = getattr(mod, "SQLiteTraceStore")
    except (ImportError, AttributeError):
        return InMemoryTraceStore()

    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    sig = inspect.signature(cls.__init__)
    params = [p for name, p in sig.parameters.items() if name != "self"]
    if not params:
        return cls()
    return cls(settings.db_path)


def default_rollback_handler(detail: RunDetail, file_path: str | None) -> dict[str, Any]:
    """Safely restore workspace files from persisted FileDiff snapshots."""
    workspace = detail.run.workspace
    if not workspace.exists() or not workspace.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {workspace}")

    selected: list[tuple[FileDiff, str, Path]] = []
    if file_path is not None:
        normalized_req, _ = validate_relative_workspace_path(workspace, file_path)
        matched: FileDiff | None = None
        for diff in detail.diffs:
            norm_diff, resolved_target = validate_relative_workspace_path(
                workspace, diff.file_path
            )
            if norm_diff == normalized_req:
                matched = diff
                selected.append((diff, norm_diff, resolved_target))
                break
        if matched is None:
            raise LookupError(f"File '{normalized_req}' has no recorded diff in this run")
    else:
        for diff in detail.diffs:
            norm_diff, resolved_target = validate_relative_workspace_path(
                workspace, diff.file_path
            )
            selected.append((diff, norm_diff, resolved_target))

    from mini_agent.tools.diff_manager import DiffManager

    diff_manager = DiffManager(workspace)
    rolled_back: list[str] = []
    missing: list[str] = []
    for diff, norm_path, target in selected:
        if diff.change_type == "added":
            if target.exists():
                diff_manager.register_snapshot(norm_path, None)
                diff_manager.rollback_file(norm_path)
                rolled_back.append(norm_path)
            else:
                missing.append(norm_path)
        else:
            assert diff.original_content is not None
            diff_manager.register_snapshot(norm_path, diff.original_content)
            diff_manager.rollback_file(norm_path)
            rolled_back.append(norm_path)

    return {
        "run_id": detail.run.run_id,
        "scope": "single_file" if file_path is not None else "all",
        "rolled_back_files": rolled_back,
        "missing_files": missing,
        "restored_count": len(rolled_back),
    }


def _find_sample_workspace_file(workspace: Path) -> str | None:
    """Return the first small text/code file in workspace for offline mock inspection."""
    if not workspace.exists() or not workspace.is_dir():
        return None
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"}
        ]
        for name in sorted(files):
            candidate = Path(root, name)
            try:
                if candidate.stat().st_size <= 100_000:
                    return candidate.relative_to(workspace).as_posix()
            except OSError:
                continue
    return None


def _build_offline_mock_script(
    workspace: Path, task: str, strategy: StrategyName, *, public_demo: bool = False
) -> list[dict[str, Any]]:
    """Build a deterministic multi-turn script that invokes real ToolRegistry tools."""
    sample_file = _find_sample_workspace_file(workspace)
    steps: list[dict[str, Any]] = [
        {
            "think": f"Step 1: list workspace files for task: {task[:80]}",
            "tool": "list_files",
            "args": {"dir": "."},
        }
    ]
    if sample_file is not None:
        steps.append(
            {
                "think": f"Step 2: read representative workspace file {sample_file}.",
                "tool": "read_file",
                "args": {"path": sample_file, "start": 1, "end": 80},
            }
        )
    else:
        steps.append(
            {
                "think": "Step 2: search workspace for source symbols.",
                "tool": "search_code",
                "args": {"pattern": "def|class"},
            }
        )
    if public_demo:
        steps.append(
            {
                "think": "Fix the arithmetic in the sample function.",
                "tool": "write_file",
                "args": {"path": SAMPLE_FILE, "content": SAMPLE_FIXED},
            }
        )
    steps.append(
        {
            "think": "Step 3: check workspace diff status before summarizing findings.",
            "tool": "git_diff",
            "args": {},
        }
    )
    target_desc = sample_file or "(empty workspace)"
    steps.append(
        {
            "final": (
                f"[Offline Mock {strategy}] Inspected workspace via ToolRegistry "
                f"(entry: {target_desc}) for task: {task}"
            )
        }
    )
    return steps


def _try_execute_with_real_runner(
    run: RunRecord,
    req: CreateRunRequest,
    emit: Callable[[RunEvent], None],
    store: TraceStoreProtocol,
    settings: Settings,
) -> bool:
    """Delegate execution to real Pkg 1/2 Sandbox, ToolRegistry, DiffManager, and AgentRunner."""
    from mini_agent.context.baseline import BaselineContextStrategy
    from mini_agent.context.optimized import OptimizedContextStrategy
    from mini_agent.core.loop import AgentRunner
    from mini_agent.llm.mock import ScriptedMockLLM
    from mini_agent.llm.openai_compat import OpenAICompatLLM
    from mini_agent.mcp.client import MCPManager
    from mini_agent.sandbox.native import NativeSandbox
    from mini_agent.tools.builtins import ToolRegistry
    from mini_agent.tools.diff_manager import DiffManager

    llm_client: Any
    if req.mode == "mock":
        script = _build_offline_mock_script(
            run.workspace, req.task, req.strategy, public_demo=settings.public_demo_mode
        )
        llm_client = ScriptedMockLLM(script, model=run.model)
    else:
        llm_client = OpenAICompatLLM(
            settings=settings,
            model=run.model,
        )

    strategy: Any = (
        OptimizedContextStrategy() if req.strategy == "optimized" else BaselineContextStrategy()
    )
    sandbox = NativeSandbox(policy=settings.sandbox_policy, workspace_root=run.workspace)
    diff_manager = DiffManager(run.workspace)
    registry = ToolRegistry(
        workspace_root=run.workspace,
        sandbox=sandbox,
        diff_manager=diff_manager,
    )

    mcp_manager: MCPManager | None = None
    if req.mode == "live":
        try:
            mcp_manager = MCPManager(registry)
            mcp_manager.add_builtin("ast")
        except Exception:
            if mcp_manager is not None:
                mcp_manager.close()
            mcp_manager = None

    effective_budget = req.token_budget
    if effective_budget is None:
        if req.mode == "mock" and req.strategy == "optimized" and not settings.public_demo_mode:
            effective_budget = min(settings.context_token_budget, 420)
        else:
            effective_budget = settings.context_token_budget

    runner = AgentRunner(
        llm=llm_client,
        tools=registry,
        context_strategy=strategy,
        trace_store=store,
        on_event=emit,
        diff_collector=diff_manager.get_diffs,
        settings=settings,
        max_turns=req.max_turns or settings.max_turns,
        token_budget=effective_budget,
        model_name=run.model,
        sandbox_mode=run.sandbox_mode,
    )
    try:
        runner.run(
            task=req.task,
            workspace=run.workspace,
            run_id=run.run_id,
            on_event=emit,
            create_run_record=False,
        )
    finally:
        if mcp_manager is not None:
            mcp_manager.close()
    return True


def default_run_executor(
    run: RunRecord,
    req: CreateRunRequest,
    emit: Callable[[RunEvent], None],
    store: TraceStoreProtocol,
    settings: Settings,
) -> None:
    """Execute a coding agent run via Pkg 2 AgentRunner or standalone mock simulation."""
    if _try_execute_with_real_runner(run, req, emit, store, settings):
        return

    if req.mode == "live":
        finish = RunFinishUpdate(
            status="failed",
            duration_ms=1.0,
            total_turns=0,
            final_answer="Live mode requires Pkg 2 AgentRunner (mini_agent.core.loop).",
        )
        store.finish_run(run.run_id, finish)
        emit(
            RunEvent(
                run_id=run.run_id,
                turn=0,
                event_type="run_finished",
                payload={
                    "status": finish.status,
                    "duration_ms": finish.duration_ms,
                    "total_turns": 0,
                    "final_answer": finish.final_answer,
                },
            )
        )
        return

    # Standalone offline simulation (used before Pkg 1/2 merge or in standalone web demo)
    started = datetime.now(UTC)
    emit(
        RunEvent(
            run_id=run.run_id,
            turn=0,
            event_type="run_started",
            timestamp=started,
            payload={
                "task": run.task,
                "workspace": str(run.workspace),
                "strategy": run.strategy,
                "model": run.model,
                "sandbox_mode": run.sandbox_mode,
            },
        )
    )

    workspace_files: list[str] = []
    if run.workspace.exists() and run.workspace.is_dir():
        for root, dirs, files in os.walk(run.workspace):
            dirs[:] = [
                d for d in sorted(dirs) if d not in {".git", ".venv", "__pycache__", "node_modules"}
            ]
            for name in sorted(files):
                rel = Path(root, name).relative_to(run.workspace).as_posix()
                workspace_files.append(rel)
                if len(workspace_files) >= 15:
                    break
            if len(workspace_files) >= 15:
                break

    raw_prompt = max(1200, estimate_tokens(req.task) * 40 + len(workspace_files) * 140)
    is_opt = req.strategy == "optimized"
    sent_prompt = int(raw_prompt * 0.56) if is_opt else raw_prompt
    saved_tokens = raw_prompt - sent_prompt
    comp_tokens_1 = 96
    comp_tokens_2 = 128

    # Turn 1
    emit(RunEvent(run_id=run.run_id, turn=1, event_type="turn_started", payload={"turn": 1}))

    if is_opt:
        compact_step = StepRecord(
            run_id=run.run_id,
            turn=1,
            step_type="context_compact",
            thought="Folded stale observations and pinned working memory.",
            latency_ms=4.2,
            context_raw_tokens=raw_prompt,
            context_sent_tokens=sent_prompt,
            context_saved_tokens=saved_tokens,
            context_folded_count=2,
            context_summarized_turns=0,
        )
        store.append_step(compact_step)
        emit(
            RunEvent(
                run_id=run.run_id,
                turn=1,
                event_type="context_compacted",
                payload={
                    "step_id": compact_step.step_id,
                    "raw_tokens": raw_prompt,
                    "sent_tokens": sent_prompt,
                    "saved_tokens": saved_tokens,
                    "folded_count": 2,
                    "summarized_turns": 0,
                },
            )
        )

    llm_step_1 = StepRecord(
        run_id=run.run_id,
        turn=1,
        step_type="llm_call",
        thought=f"Inspecting workspace files to address task: {req.task[:120]}",
        latency_ms=64.5 if is_opt else 88.0,
        prompt_tokens=sent_prompt,
        completion_tokens=comp_tokens_1,
        context_raw_tokens=raw_prompt,
        context_sent_tokens=sent_prompt,
        context_saved_tokens=saved_tokens,
        cost_usd=0.0,
    )
    store.append_step(llm_step_1)
    emit(
        RunEvent(
            run_id=run.run_id,
            turn=1,
            event_type="llm_responded",
            payload={
                "step_id": llm_step_1.step_id,
                "thought": llm_step_1.thought,
                "prompt_tokens": llm_step_1.prompt_tokens,
                "completion_tokens": llm_step_1.completion_tokens,
                "latency_ms": llm_step_1.latency_ms,
            },
        )
    )

    sample_file = workspace_files[0] if workspace_files else "README.md"
    tool_name = "ast_outline" if is_opt else "list_files"
    tool_source = "mcp:code" if is_opt else "builtin"
    step_type = "mcp_call" if is_opt else "tool_call"
    tool_args = {"path": sample_file} if is_opt else {"path": "."}
    preview_text = (
        f"Symbols in {sample_file}: main(), run()"
        if is_opt
        else "\n".join(workspace_files[:8]) or "(empty workspace)"
    )

    emit(
        RunEvent(
            run_id=run.run_id,
            turn=1,
            event_type="tool_started",
            payload={
                "tool_name": tool_name,
                "tool_source": tool_source,
                "arguments": tool_args,
            },
        )
    )
    tool_step = StepRecord(
        run_id=run.run_id,
        turn=1,
        step_type=step_type,
        tool_name=tool_name,
        tool_source=tool_source,
        arguments_json=tool_args,
        result_preview=preview_text,
        result_full=preview_text,
        ok=True,
        latency_ms=18.4,
    )
    store.append_step(tool_step)
    emit(
        RunEvent(
            run_id=run.run_id,
            turn=1,
            event_type="tool_finished",
            payload={
                "step_id": tool_step.step_id,
                "tool_name": tool_name,
                "tool_source": tool_source,
                "ok": True,
                "result_preview": preview_text,
                "latency_ms": tool_step.latency_ms,
            },
        )
    )

    # Turn 2: Final answer
    emit(RunEvent(run_id=run.run_id, turn=2, event_type="turn_started", payload={"turn": 2}))
    sent_turn2 = int(sent_prompt * 0.85) if is_opt else int(raw_prompt * 1.25)
    raw_turn2 = int(raw_prompt * 1.25)
    saved_turn2 = max(0, raw_turn2 - sent_turn2)
    answer = (
        f"[Offline Mock {run.strategy}] Inspected {len(workspace_files)} workspace file(s) "
        f"(entry: {sample_file}) for task: {req.task}"
    )
    final_step = StepRecord(
        run_id=run.run_id,
        turn=2,
        step_type="final",
        thought="Completed offline inspection and prepared summary.",
        result_preview=answer,
        result_full=answer,
        latency_ms=42.0 if is_opt else 63.0,
        prompt_tokens=sent_turn2,
        completion_tokens=comp_tokens_2,
        context_raw_tokens=raw_turn2,
        context_sent_tokens=sent_turn2,
        context_saved_tokens=saved_turn2,
        cost_usd=0.0,
    )
    store.append_step(final_step)
    emit(
        RunEvent(
            run_id=run.run_id,
            turn=2,
            event_type="llm_responded",
            payload={
                "step_id": final_step.step_id,
                "step_type": "final",
                "thought": final_step.thought,
                "result_preview": answer,
                "prompt_tokens": final_step.prompt_tokens,
                "completion_tokens": final_step.completion_tokens,
                "latency_ms": final_step.latency_ms,
            },
        )
    )

    total_prompt = llm_step_1.prompt_tokens + final_step.prompt_tokens
    total_completion = llm_step_1.completion_tokens + final_step.completion_tokens
    total_duration = (
        (4.2 if is_opt else 0.0)
        + llm_step_1.latency_ms
        + tool_step.latency_ms
        + final_step.latency_ms
    )
    cost = 0.0
    if run.model != "mock":
        try:
            cost = estimate_cost_usd(run.model, total_prompt, total_completion)
        except KeyError:
            cost = 0.0

    finish = RunFinishUpdate(
        status="completed",
        duration_ms=round(total_duration, 2),
        total_turns=2,
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        cached_tokens=int(total_prompt * 0.25) if is_opt else 0,
        estimated_cost_usd=cost,
        final_answer=answer,
    )
    store.finish_run(run.run_id, finish)
    emit(
        RunEvent(
            run_id=run.run_id,
            turn=2,
            event_type="run_finished",
            timestamp=finish.finished_at,
            payload={
                "status": finish.status,
                "duration_ms": finish.duration_ms,
                "total_turns": finish.total_turns,
                "total_tokens": finish.total_tokens,
                "estimated_cost_usd": finish.estimated_cost_usd,
                "final_answer": finish.final_answer,
            },
        )
    )


def _try_run_real_eval(
    req: EvalRunTriggerRequest,
    store: TraceStoreProtocol,
    settings: Settings,
) -> dict[str, Any] | None:
    """Run Pkg 3 EvalRunner + EvalReporter directly against the active trace store."""
    from mini_agent.eval.runner import EvalRunner

    model_name = req.model or ("mock" if req.mode == "mock" else settings.model)
    cfg = EvalConfig(
        mode=req.mode,
        model=model_name,
        strategy=req.strategy,
        task_ids=list(req.task_ids),
        concurrency=req.concurrency,
    )
    runner = EvalRunner(
        config=cfg,
        reports_dir=settings.reports_dir,
        trace_store=store,
        model=model_name,
    )

    if req.compare:
        cmp_result = runner.run_comparison(generate_report=True)
        b_id = cmp_result.baseline.eval_run.eval_run_id
        o_id = cmp_result.candidate.eval_run.eval_run_id
        return {
            "baseline_eval_run_id": b_id,
            "optimized_eval_run_id": o_id,
            "eval_run_ids": [b_id, o_id],
            "report_md_path": (
                str(cmp_result.candidate.eval_run.report_md_path)
                if cmp_result.candidate.eval_run.report_md_path
                else None
            ),
            "report_html_path": (
                str(cmp_result.candidate.eval_run.report_html_path)
                if cmp_result.candidate.eval_run.report_html_path
                else None
            ),
            "message": "Completed EvalRunner A/B comparison.",
        }

    detail = runner.run()
    eval_id = detail.eval_run.eval_run_id
    return {
        "baseline_eval_run_id": eval_id if req.strategy == "baseline" else None,
        "optimized_eval_run_id": eval_id if req.strategy == "optimized" else None,
        "eval_run_ids": [eval_id],
        "message": f"Completed EvalRunner run ({req.strategy}).",
    }


def _standalone_eval_catalog() -> list[tuple[str, str, Category, Difficulty]]:
    """Deterministic 30-task metadata mirror used only when Pkg 3 is not yet installed."""
    titles = [
        # Algorithm (T01-T06)
        ("T01", "Pagination off-by-one boundary", "algorithm", "easy"),
        ("T02", "LRU Cache update recency refresh", "algorithm", "medium"),
        ("T03", "Interval merge unsorted & touching edges", "algorithm", "medium"),
        ("T04", "Token bucket rate limiter burst guard", "algorithm", "medium"),
        ("T05", "Topological sort cycle & lexical order", "algorithm", "hard"),
        ("T06", "Recursive JSON patch shared default bug", "algorithm", "hard"),
        # Parser (T07-T12)
        ("T07", "CSV quoted commas & escaped quotes", "parser", "easy"),
        ("T08", "SemVer prerelease precedence", "parser", "medium"),
        ("T09", "Cron step */15 & range expansion", "parser", "medium"),
        ("T10", "URL query encoding edge cases", "parser", "easy"),
        ("T11", "Markdown table escaped pipes", "parser", "medium"),
        ("T12", "ISO-8601 timezone window overlap", "parser", "hard"),
        # Multi-file (T13-T18)
        ("T13", "Cart cross-module discount stacking", "multi_file", "easy"),
        ("T14", "Config precedence env > file > default", "multi_file", "medium"),
        ("T15", "Event bus unsubscribe during dispatch", "multi_file", "medium"),
        ("T16", "Mini SQL filter/sort NULL semantics", "multi_file", "hard"),
        ("T17", "DI container circular dependency check", "multi_file", "hard"),
        ("T18", "Log batcher flush on close leak", "multi_file", "medium"),
        # Long context (T19-T24)
        ("T19", "Middleware route ordering in large app", "long_context", "medium"),
        ("T20", "Double-entry ledger rounding drift", "long_context", "hard"),
        ("T21", "DAG scheduler retry backoff math", "long_context", "medium"),
        ("T22", "Template engine nested loop scope leak", "long_context", "hard"),
        ("T23", "Prefix wildcard cache invalidation", "long_context", "hard"),
        ("T24", "RBAC permission inheritance conflict", "long_context", "hard"),
        # Testing (T25-T30)
        ("T25", "Password validator fix + edge tests", "testing", "easy"),
        ("T26", "Retry decorator exception preservation", "testing", "medium"),
        ("T27", "State machine illegal transition guard", "testing", "medium"),
        ("T28", "Atomic KV store crash recovery tests", "testing", "hard"),
        ("T29", "Text patch boundary fix + unit tests", "testing", "medium"),
        ("T30", "Priority queue timeout cancellation", "testing", "hard"),
    ]
    return titles  # type: ignore[return-value]


def default_eval_executor(
    req: EvalRunTriggerRequest,
    store: TraceStoreProtocol,
    settings: Settings,
) -> dict[str, Any]:
    """Run EvalRunner (Pkg 3) if available, otherwise run standalone offline mock A/B simulation."""
    if not settings.public_demo_mode:
        real_result = _try_run_real_eval(req, store, settings)
        if real_result is not None:
            return real_result

    if req.mode == "live":
        raise RuntimeError("Live evaluation requires Pkg 3 EvalRunner (mini_agent.eval.runner).")

    catalog = _standalone_eval_catalog()
    if req.task_ids:
        wanted = set(req.task_ids)
        catalog = [row for row in catalog if row[0] in wanted]
    if not catalog:
        raise ValueError("No matching benchmark tasks found for requested task_ids")

    strategies: list[StrategyName] = (
        ["baseline", "optimized"] if req.compare else [req.strategy]
    )
    created: dict[str, str] = {}
    model_name = req.model or "mock"

    for strategy in strategies:
        eval_run_id = str(uuid4())
        started_at = datetime.now(UTC)
        results: list[EvalTaskResult] = []
        latencies: list[float] = []
        token_totals: list[int] = []
        costs: list[float] = []
        passed_count = 0

        for idx, (task_id, title, category, difficulty) in enumerate(catalog):
            is_opt = strategy == "optimized"
            diff_mult = {"easy": 1.0, "medium": 1.35, "hard": 1.75}[difficulty]
            cat_mult = 2.4 if category == "long_context" else 1.0

            # Deterministic simulation reflecting long-context window pressure on baseline
            if is_opt:
                passed = task_id not in {"T24"}
                base_tokens = int(1450 * diff_mult * (1.25 if category == "long_context" else 1.0))
                latency_ms = round(140.0 * diff_mult + (idx % 5) * 18.0, 1)
                turns = 2 if difficulty == "easy" else 3
            else:
                passed = task_id not in {"T06", "T16", "T19", "T20", "T22", "T23", "T24", "T28"}
                base_tokens = int(2350 * diff_mult * cat_mult)
                latency_ms = round(210.0 * diff_mult * (1.4 if category == "long_context" else 1.0)
                                   + (idx % 5) * 24.0, 1)
                turns = 3 if difficulty == "easy" else (5 if category == "long_context" else 4)

            if passed:
                passed_count += 1

            prompt_t = int(base_tokens * 0.82)
            comp_t = base_tokens - prompt_t
            raw_t = int(prompt_t * (1.72 if is_opt else 1.0))
            saved_t = max(0, raw_t - prompt_t)
            cost_usd = 0.0

            run_record = RunRecord(
                task=f"[{task_id}] {title}",
                workspace=Path(f"fixtures/{task_id.lower()}"),
                strategy=strategy,
                model=model_name,
                sandbox_mode="native-mock",
                status="completed" if passed else "failed",
                started_at=started_at,
                finished_at=datetime.now(UTC),
                duration_ms=latency_ms,
                total_turns=turns,
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                total_tokens=base_tokens,
                cached_tokens=int(prompt_t * 0.3) if is_opt else 0,
                estimated_cost_usd=cost_usd,
                final_answer=(
                    f"Fixed {title} and verified hidden tests."
                    if passed
                    else f"Failed to resolve {title} within context window."
                ),
                eval_run_id=eval_run_id,
                eval_task_id=task_id,
            )
            store.create_run(run_record)
            store.append_step(
                StepRecord(
                    run_id=run_record.run_id,
                    turn=1,
                    step_type="context_compact" if is_opt else "llm_call",
                    thought=(
                        "Compacted observations via working memory + AST outline."
                        if is_opt
                        else "Reading workspace files under FIFO window."
                    ),
                    latency_ms=round(latency_ms * 0.35, 1),
                    prompt_tokens=prompt_t // 2,
                    completion_tokens=comp_t // 2,
                    context_raw_tokens=raw_t,
                    context_sent_tokens=prompt_t,
                    context_saved_tokens=saved_t,
                    context_folded_count=3 if is_opt else 0,
                    context_summarized_turns=1 if is_opt and category == "long_context" else 0,
                )
            )
            store.append_step(
                StepRecord(
                    run_id=run_record.run_id,
                    turn=1,
                    step_type="mcp_call" if is_opt else "tool_call",
                    tool_name="ast_outline" if is_opt else "read_file",
                    tool_source="mcp:code" if is_opt else "builtin",
                    arguments_json={"path": f"{task_id.lower()}_module.py"},
                    result_preview=f"Inspected symbols for {title}",
                    result_full=f"Inspected symbols for {title}",
                    ok=True,
                    latency_ms=round(latency_ms * 0.25, 1),
                )
            )
            store.append_step(
                StepRecord(
                    run_id=run_record.run_id,
                    turn=turns,
                    step_type="tool_call",
                    tool_name="run_command",
                    tool_source="builtin",
                    arguments_json={"command": "pytest -q"},
                    result_preview="4 passed" if passed else "1 failed, 3 passed",
                    result_full="4 passed in 0.08s" if passed else "AssertionError in hidden tests",
                    ok=passed,
                    error_msg=None if passed else "Hidden test assertion failed",
                    latency_ms=round(latency_ms * 0.40, 1),
                    prompt_tokens=prompt_t - (prompt_t // 2),
                    completion_tokens=comp_t - (comp_t // 2),
                )
            )
            mod_file = f"{task_id.lower()}_module.py"
            old_bytes = f"def solve(x):\n    # buggy {task_id}\n    return x\n".encode("utf-8")
            new_bytes = (
                f"def solve(x):\n    # fixed {task_id} ({strategy})\n    return x + 1\n".encode(
                    "utf-8"
                )
            )
            store.save_diffs(
                run_record.run_id,
                [
                    FileDiff(
                        run_id=run_record.run_id,
                        file_path=mod_file,
                        change_type="modified",
                        additions=2,
                        deletions=2,
                        unified_diff=(
                            f"--- a/{mod_file}\n"
                            f"+++ b/{mod_file}\n"
                            "@@ -1,3 +1,3 @@\n"
                            " def solve(x):\n"
                            f"-    # buggy {task_id}\n"
                            "-    return x\n"
                            f"+    # fixed {task_id} ({strategy})\n"
                            "+    return x + 1\n"
                        ),
                        original_content=old_bytes,
                        new_content=new_bytes,
                    )
                ],
            )

            latencies.append(latency_ms)
            token_totals.append(base_tokens)
            costs.append(cost_usd)
            results.append(
                EvalTaskResult(
                    eval_run_id=eval_run_id,
                    task_id=task_id,
                    category=category,
                    difficulty=difficulty,
                    run_id=run_record.run_id,
                    passed=passed,
                    tests_passed=4 if passed else 2,
                    tests_total=4,
                    turns=turns,
                    total_tokens=base_tokens,
                    cost_usd=cost_usd,
                    duration_ms=latency_ms,
                    error_summary=None if passed else "Context truncation missed edge condition",
                )
            )

        count = len(results)
        eval_record = EvalRunRecord(
            eval_run_id=eval_run_id,
            name=f"Offline Mock Eval ({strategy})",
            mode="mock",
            model=model_name,
            strategy=strategy,
            task_count=count,
            passed_count=passed_count,
            pass_rate=passed_count / count if count else 0.0,
            avg_tokens=round(sum(token_totals) / count, 1) if count else 0.0,
            avg_cost_usd=round(sum(costs) / count, 6) if count else 0.0,
            avg_latency_ms=round(sum(latencies) / count, 1) if count else 0.0,
            p50_latency_ms=round(percentile(latencies, 50), 1),
            p95_latency_ms=round(percentile(latencies, 95), 1),
            started_at=started_at,
            finished_at=datetime.now(UTC),
        )
        store.save_eval_run(eval_record, results)
        created[strategy] = eval_run_id

    return {
        "baseline_eval_run_id": created.get("baseline"),
        "optimized_eval_run_id": created.get("optimized"),
        "eval_run_ids": list(created.values()),
        "message": f"Completed offline mock evaluation ({len(catalog)} tasks).",
    }


def create_app(
    store: TraceStoreProtocol | None = None,
    *,
    settings: Settings | None = None,
    run_executor: RunExecutor | None = None,
    eval_executor: EvalExecutor | None = None,
    rollback_handler: RollbackHandler | None = None,
) -> FastAPI:
    """Create and configure the mini-agent FastAPI web console application."""
    resolved_settings = settings or Settings()
    if resolved_settings.public_demo_mode:
        if store is None:
            resolved_settings = prepare_demo_settings(resolved_settings)
        resolved_settings = resolved_settings.model_copy(
            update={"api_key": None, "model": "mock", "sandbox_allow_network": False}
        )
        run_executor = eval_executor = rollback_handler = None
    resolved_store = store if store is not None else load_default_store(resolved_settings)
    public_demo = PublicDemo() if resolved_settings.public_demo_mode else None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if public_demo is not None:
                public_demo.close()
                if store is None:
                    close_store = getattr(resolved_store, "close", None)
                    if close_store is not None:
                        close_store()

    app = FastAPI(
        title="mini-agent Console",
        version=__version__,
        description="Local web console for B1 coding agent runs, traces, diffs, and evals.",
        lifespan=lifespan,
    )

    app.state.web_ctx = WebAppContext(
        store=resolved_store,
        settings=resolved_settings,
        broker=RunEventBroker(),
        run_executor=run_executor or default_run_executor,
        eval_executor=eval_executor or default_eval_executor,
        rollback_handler=rollback_handler or default_rollback_handler,
        custom_run_executor=run_executor is not None,
        custom_eval_executor=eval_executor is not None,
        public_demo=public_demo,
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable[..., Any]) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if public_demo is None:
            response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type:
            csp = _CSP_HEADER
            if public_demo is not None:
                csp = csp.replace(
                    "frame-ancestors 'none'",
                    "frame-ancestors 'self' https://huggingface.co",
                )
            response.headers.setdefault("Content-Security-Policy", csp)
        return response

    @app.exception_handler(TraceNotFoundError)
    async def handle_trace_not_found(request: Request, exc: TraceNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"Resource not found: {exc}"})

    from .routes_eval import router as eval_router
    from .routes_runs import router as runs_router

    app.include_router(runs_router)
    app.include_router(eval_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
        )

    return app
