"""HTTP and SSE routes for agent runs, traces, diffs, rollback, and JSONL export."""

from __future__ import annotations

import asyncio
import platform
import tempfile
import threading
from collections import defaultdict
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

from mini_agent import __version__
from mini_agent.schemas import (
    RunDetail,
    RunEvent,
    RunFinishUpdate,
    RunRecord,
    StrategyName,
)
from mini_agent.trace import TraceNotFoundError

from .app import (
    CreateRunRequest,
    WebAppContext,
    percentile,
    run_detail_to_events,
    sanitize_filename_token,
    validate_relative_workspace_path,
)
from .public_demo import SANDBOX_MODE

router = APIRouter(prefix="/api", tags=["runs"])

RunStatusFilter = Literal["running", "completed", "failed", "budget_exceeded", "cancelled"]


class RollbackRequest(BaseModel):
    """Optional request body for POST /api/runs/{run_id}/rollback."""

    file_path: str | None = None


def _ctx(request: Request) -> WebAppContext:
    return request.app.state.web_ctx


def _compute_tool_stats(details: list[RunDetail]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for detail in details:
        for step in detail.steps:
            if step.step_type not in ("tool_call", "mcp_call") or not step.tool_name:
                continue
            source = step.tool_source or ("mcp" if step.step_type == "mcp_call" else "builtin")
            key = (step.tool_name, source)
            bucket = buckets.setdefault(
                key,
                {
                    "tool_name": step.tool_name,
                    "tool_source": source,
                    "calls": 0,
                    "successes": 0,
                    "failures": 0,
                    "total_latency_ms": 0.0,
                },
            )
            bucket["calls"] += 1
            if step.ok:
                bucket["successes"] += 1
            else:
                bucket["failures"] += 1
            bucket["total_latency_ms"] += float(step.latency_ms)

    stats: list[dict[str, Any]] = []
    for bucket in buckets.values():
        calls = bucket["calls"]
        stats.append(
            {
                "tool_name": bucket["tool_name"],
                "tool_source": bucket["tool_source"],
                "calls": calls,
                "successes": bucket["successes"],
                "failures": bucket["failures"],
                "success_rate": round(bucket["successes"] / calls, 4) if calls else 0.0,
                "avg_latency_ms": round(bucket["total_latency_ms"] / calls, 2) if calls else 0.0,
            }
        )
    stats.sort(key=lambda item: (-item["calls"], item["tool_name"]))
    return stats


def _compute_run_metrics(detail: RunDetail) -> dict[str, Any]:
    llm_ms = 0.0
    tool_ms = 0.0
    mcp_ms = 0.0
    compact_ms = 0.0
    raw_tokens = 0
    sent_tokens = 0
    saved_tokens = 0
    folded_count = 0
    summarized_turns = 0

    turn_buckets: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "saved_tokens": 0,
            "latency_ms": 0.0,
        }
    )

    waterfall: list[dict[str, Any]] = []
    cursor_ms = 0.0

    for step in detail.steps:
        dur = float(step.latency_ms)
        if step.step_type in ("llm_call", "final"):
            llm_ms += dur
        elif step.step_type == "tool_call":
            tool_ms += dur
        elif step.step_type == "mcp_call":
            mcp_ms += dur
        elif step.step_type == "context_compact":
            compact_ms += dur

        raw_tokens += step.context_raw_tokens
        sent_tokens += step.context_sent_tokens
        saved_tokens += step.context_saved_tokens
        folded_count += step.context_folded_count
        summarized_turns += step.context_summarized_turns

        turn_num = step.turn if step.turn > 0 else 1
        tb = turn_buckets[turn_num]
        tb["prompt_tokens"] += step.prompt_tokens
        tb["completion_tokens"] += step.completion_tokens
        tb["total_tokens"] += step.prompt_tokens + step.completion_tokens
        tb["saved_tokens"] += step.context_saved_tokens
        tb["latency_ms"] = round(tb["latency_ms"] + dur, 2)

        label = step.tool_name or step.step_type
        waterfall.append(
            {
                "step_id": step.step_id,
                "turn": step.turn,
                "step_type": step.step_type,
                "label": label,
                "tool_source": step.tool_source or "",
                "start_ms": round(cursor_ms, 2),
                "duration_ms": round(dur, 2),
                "ok": step.ok,
                "prompt_tokens": step.prompt_tokens,
                "completion_tokens": step.completion_tokens,
            }
        )
        cursor_ms += dur

    turns = [
        {"turn": turn, **turn_buckets[turn]}
        for turn in sorted(turn_buckets.keys())
    ]

    return {
        "total_steps": len(detail.steps),
        "llm_latency_ms": round(llm_ms, 2),
        "tool_latency_ms": round(tool_ms, 2),
        "mcp_latency_ms": round(mcp_ms, 2),
        "context_compact_latency_ms": round(compact_ms, 2),
        "context_raw_tokens": raw_tokens,
        "context_sent_tokens": sent_tokens,
        "context_saved_tokens": saved_tokens,
        "context_savings_pct": round((saved_tokens / raw_tokens) * 100.0, 2)
        if raw_tokens > 0
        else 0.0,
        "context_folded_count": folded_count,
        "context_summarized_turns": summarized_turns,
        "turns": turns,
        "waterfall": waterfall,
        "tool_stats": _compute_tool_stats([detail]),
    }


def _format_sse(event: RunEvent) -> str:
    return (
        f"id: {event.event_id}\n"
        f"event: {event.event_type}\n"
        f"data: {event.model_dump_json()}\n\n"
    )


@router.get("/health")
def get_health(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    return {
        "status": "ok",
        "version": __version__,
        "store_backend": type(ctx.store).__name__,
        "model": ctx.settings.model,
        "has_api_key": ctx.settings.api_key is not None,
        "public_demo_mode": ctx.public_demo is not None,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@router.get("/overview")
def get_overview(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    runs = ctx.store.list_runs(limit=1000)
    total_runs = len(runs)
    completed_runs = sum(1 for r in runs if r.status == "completed")
    running_runs = sum(1 for r in runs if r.status == "running")
    failed_runs = sum(
        1 for r in runs if r.status in ("failed", "budget_exceeded", "cancelled")
    )
    terminal_runs = total_runs - running_runs
    success_rate = (completed_runs / terminal_runs) if terminal_runs > 0 else 0.0

    durations = [float(r.duration_ms) for r in runs if r.status != "running"]
    total_tokens = sum(r.total_tokens for r in runs)
    prompt_tokens = sum(r.prompt_tokens for r in runs)
    completion_tokens = sum(r.completion_tokens for r in runs)
    cached_tokens = sum(r.cached_tokens for r in runs)
    total_cost_usd = sum(float(r.estimated_cost_usd) for r in runs)

    strategies: dict[str, dict[str, Any]] = {}
    for strategy_name in ("baseline", "optimized"):
        group = [r for r in runs if r.strategy == strategy_name]
        g_total = len(group)
        g_completed = sum(1 for r in group if r.status == "completed")
        g_terminal = sum(1 for r in group if r.status != "running")
        g_durations = [float(r.duration_ms) for r in group if r.status != "running"]
        g_tokens = sum(r.total_tokens for r in group)
        g_cost = sum(float(r.estimated_cost_usd) for r in group)
        g_turns = sum(r.total_turns for r in group)
        strategies[strategy_name] = {
            "run_count": g_total,
            "completed_count": g_completed,
            "success_rate": round(g_completed / g_terminal, 4) if g_terminal > 0 else 0.0,
            "avg_duration_ms": round(sum(g_durations) / len(g_durations), 2)
            if g_durations
            else 0.0,
            "p95_duration_ms": round(percentile(g_durations, 95), 2),
            "avg_tokens": round(g_tokens / g_total, 1) if g_total > 0 else 0.0,
            "total_tokens": g_tokens,
            "total_cost_usd": round(g_cost, 6),
            "avg_turns": round(g_turns / g_total, 2) if g_total > 0 else 0.0,
        }

    base_avg_tokens = strategies["baseline"]["avg_tokens"]
    opt_avg_tokens = strategies["optimized"]["avg_tokens"]
    token_savings_pct: float | None = None
    if (
        strategies["baseline"]["run_count"] > 0
        and strategies["optimized"]["run_count"] > 0
        and base_avg_tokens > 0
    ):
        token_savings_pct = round(((base_avg_tokens - opt_avg_tokens) / base_avg_tokens) * 100.0, 2)

    recent_details: list[RunDetail] = []
    for run in runs[:100]:
        try:
            recent_details.append(ctx.store.get_run_detail(run.run_id))
        except TraceNotFoundError:
            continue

    eval_count = len(ctx.store.list_eval_runs())

    return {
        "total_runs": total_runs,
        "completed_runs": completed_runs,
        "failed_runs": failed_runs,
        "running_runs": running_runs,
        "terminal_runs": terminal_runs,
        "success_rate": round(success_rate, 4),
        "avg_duration_ms": round(sum(durations) / len(durations), 2) if durations else 0.0,
        "p50_duration_ms": round(percentile(durations, 50), 2),
        "p95_duration_ms": round(percentile(durations, 95), 2),
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "avg_tokens": round(total_tokens / total_runs, 1) if total_runs > 0 else 0.0,
        "total_cost_usd": round(total_cost_usd, 6),
        "token_savings_pct": token_savings_pct,
        "strategies": strategies,
        "tool_stats": _compute_tool_stats(recent_details),
        "eval_count": eval_count,
    }


@router.get("/runs")
def list_runs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    strategy: StrategyName | None = Query(default=None),
    status: RunStatusFilter | None = Query(default=None),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    ctx = _ctx(request)
    fetch_limit = limit if not (status or q) else max(limit * 4, 250)
    runs = ctx.store.list_runs(limit=fetch_limit, strategy=strategy)

    if status is not None:
        runs = [r for r in runs if r.status == status]
    if q:
        needle = q.strip().lower()
        if needle:
            runs = [
                r
                for r in runs
                if needle in r.task.lower()
                or needle in r.run_id.lower()
                or (r.eval_task_id and needle in r.eval_task_id.lower())
            ]

    sliced = runs[:limit]
    return {
        "runs": [r.model_dump(mode="json") for r in sliced],
        "total": len(sliced),
    }


@router.get("/runs/{run_id}")
def get_run_detail(request: Request, run_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    detail = ctx.store.get_run_detail(run_id)
    payload = detail.model_dump(mode="json")
    payload["metrics"] = _compute_run_metrics(detail)
    if ctx.public_demo is not None:
        payload["rollback_available"] = ctx.public_demo.rollback_workspace(detail.run) is not None
    return payload


@router.post("/runs", status_code=201)
def create_run(request: Request, body: CreateRunRequest) -> dict[str, Any]:
    ctx = _ctx(request)
    task_text = body.task.strip()
    if not task_text:
        raise HTTPException(status_code=400, detail="Task must not be empty")
    if ctx.public_demo is not None:
        if body.workspace != ".":
            raise HTTPException(status_code=400, detail="Public demo uses an isolated workspace")
        if body.mode != "mock":
            raise HTTPException(status_code=400, detail="Public demo supports offline runs only")
        ctx.public_demo.limit(request)
        body = body.model_copy(update={"model": None, "max_turns": 6, "token_budget": 6000})
        workspace_path = Path(".")
    else:
        if "\x00" in body.workspace:
            raise HTTPException(status_code=400, detail="Invalid workspace path")
        workspace_path = Path(body.workspace).expanduser().resolve()
        if not workspace_path.exists() or not workspace_path.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Workspace directory does not exist: {body.workspace}",
            )

    if body.mode == "live" and ctx.settings.api_key is None and not ctx.custom_run_executor:
        raise HTTPException(
            status_code=400,
            detail=(
                "Live mode requires an API key "
                "(set DEEPSEEK_API_KEY, LLM_API_KEY, or OPENAI_API_KEY)."
            ),
        )

    resolved_model = body.model or ("mock" if body.mode == "mock" else ctx.settings.model)
    sandbox_mode = (
        "native-win32" if platform.system() == "Windows" else "native-posix"
    )
    if ctx.public_demo is not None:
        sandbox_mode = SANDBOX_MODE
    elif body.mode == "mock":
        sandbox_mode = f"{sandbox_mode}-mock"

    run = RunRecord(
        task=task_text,
        workspace=workspace_path,
        strategy=body.strategy,
        model=resolved_model,
        sandbox_mode=sandbox_mode,
        status="running",
    )
    execution_run = run
    if ctx.public_demo is not None:
        workspace_path = ctx.public_demo.create_workspace(run)
        execution_run = run.model_copy(update={"workspace": workspace_path})
        run = run.model_copy(update={"workspace": Path("/demo/workspaces") / run.run_id})
    ctx.store.create_run(run)
    ctx.broker.register(run.run_id)

    req_copy = body.model_copy(update={"task": task_text, "workspace": str(workspace_path)})

    def _emit(event: RunEvent) -> None:
        normalized = (
            event if event.run_id == run.run_id else event.model_copy(update={"run_id": run.run_id})
        )
        if ctx.public_demo is not None and normalized.event_type == "run_started":
            normalized = normalized.model_copy(
                update={"payload": {**normalized.payload, "workspace": run.workspace.as_posix()}}
            )
        ctx.broker.publish(normalized)

    def _worker() -> None:
        try:
            ctx.run_executor(execution_run, req_copy, _emit, ctx.store, ctx.settings)
        except Exception as exc:  # pragma: no cover - defensive error path
            error_text = (
                "Public demo execution failed."
                if ctx.public_demo is not None
                else f"Run execution failed: {exc}"
            )
            try:
                ctx.store.finish_run(
                    run.run_id,
                    RunFinishUpdate(
                        status="failed",
                        duration_ms=0.0,
                        total_turns=0,
                        final_answer=error_text,
                    ),
                )
            except Exception:
                pass
            _emit(
                RunEvent(
                    run_id=run.run_id,
                    turn=0,
                    event_type="run_finished",
                    payload={"status": "failed", "final_answer": error_text},
                )
            )
        finally:
            ctx.broker.close(run.run_id)

    if ctx.public_demo is not None:
        ctx.public_demo.submit(_worker)
    else:
        worker = threading.Thread(
            target=_worker, name=f"mini-agent-run-{run.run_id[:8]}", daemon=True
        )
        worker.start()

    return {
        "run_id": run.run_id,
        "status": run.status,
        "stream_url": f"/api/runs/{run.run_id}/stream",
        "run": run.model_dump(mode="json"),
    }


@router.get("/runs/{run_id}/stream")
async def stream_run_events(request: Request, run_id: str) -> StreamingResponse:
    ctx = _ctx(request)

    has_live_channel = ctx.broker.has_channel(run_id)
    historical_detail: RunDetail | None = None
    if not has_live_channel:
        # Raises TraceNotFoundError -> 404 if unknown run_id
        historical_detail = ctx.store.get_run_detail(run_id)

    async def event_generator() -> AsyncIterator[str]:
        if historical_detail is not None:
            for event in run_detail_to_events(historical_detail):
                if await request.is_disconnected():
                    break
                yield _format_sse(event)
            return

        loop = asyncio.get_running_loop()
        backlog, already_closed, queue = ctx.broker.subscribe(run_id, loop)
        try:
            for event in backlog:
                if await request.is_disconnected():
                    return
                yield _format_sse(event)
                if event.event_type == "run_finished":
                    return

            if already_closed or queue is None:
                return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield _format_sse(item)
                if item.event_type == "run_finished":
                    break
        finally:
            if queue is not None:
                ctx.broker.unsubscribe(run_id, loop, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/runs/{run_id}/rollback")
def rollback_run(
    request: Request,
    run_id: str,
    body: RollbackRequest | None = Body(default=None),
) -> dict[str, Any]:
    ctx = _ctx(request)
    detail = ctx.store.get_run_detail(run_id)
    requested_path = body.file_path if body is not None else None
    if ctx.public_demo is not None:
        workspace = ctx.public_demo.rollback_workspace(detail.run)
        if workspace is None:
            raise HTTPException(status_code=403, detail="Rollback is limited to demo workspaces")
        execution_run = detail.run.model_copy(update={"workspace": workspace})
        detail = detail.model_copy(update={"run": execution_run})

    # Validate caller-provided path immediately before handing off to any rollback handler.
    if requested_path is not None:
        try:
            validate_relative_workspace_path(detail.run.workspace, requested_path)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file_path for rollback: {exc}",
            ) from exc

    try:
        return ctx.rollback_handler(detail, requested_path)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unsafe rollback path rejected: {exc}",
        ) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/runs/{run_id}/export")
def export_run(request: Request, run_id: str) -> Response:
    ctx = _ctx(request)
    safe_name = sanitize_filename_token(run_id)
    with tempfile.TemporaryDirectory(prefix="mini_agent_export_") as tmp_dir:
        out_path = Path(tmp_dir) / f"run_{safe_name}.jsonl"
        written = ctx.store.export_run_jsonl(run_id, out_path)
        content = written.read_bytes()

    return Response(
        content=content,
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="run_{safe_name}.jsonl"',
        },
    )
