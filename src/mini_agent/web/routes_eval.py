"""HTTP routes for benchmark evaluations, A/B comparisons, and mock/live eval triggers."""

from __future__ import annotations

import re
import threading
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from mini_agent.schemas import (
    EvalComparison,
    EvalMode,
    EvalRunDetail,
    EvalTaskResult,
    StrategyName,
)

from .app import (
    CANONICAL_CATEGORIES,
    EvalJobState,
    EvalRunTriggerRequest,
    WebAppContext,
)

router = APIRouter(prefix="/api/evals", tags=["evals"])

_TASK_NUM_RE = re.compile(r"(\d+)")


def _ctx(request: Request) -> WebAppContext:
    return request.app.state.web_ctx


def _task_sort_key(task_id: str) -> tuple[int, str]:
    match = _TASK_NUM_RE.search(task_id)
    return (int(match.group(1)) if match else 10**9, task_id)


def _category_breakdown(results: list[EvalTaskResult]) -> list[dict[str, Any]]:
    by_cat: dict[str, list[EvalTaskResult]] = {cat: [] for cat in CANONICAL_CATEGORIES}
    for res in results:
        by_cat.setdefault(res.category, []).append(res)

    rows: list[dict[str, Any]] = []
    for cat in CANONICAL_CATEGORIES:
        items = by_cat.get(cat, [])
        total = len(items)
        passed = sum(1 for item in items if item.passed)
        avg_tokens = round(sum(item.total_tokens for item in items) / total, 1) if total else 0.0
        avg_latency = round(sum(item.duration_ms for item in items) / total, 1) if total else 0.0
        rows.append(
            {
                "category": cat,
                "total": total,
                "passed": passed,
                "pass_rate": round(passed / total, 4) if total else 0.0,
                "avg_tokens": avg_tokens,
                "avg_latency_ms": avg_latency,
            }
        )
    return rows


def _build_comparison_payload(baseline: EvalRunDetail, candidate: EvalRunDetail) -> dict[str, Any]:
    comparison = EvalComparison(baseline=baseline, candidate=candidate)
    b_run = comparison.baseline.eval_run
    c_run = comparison.candidate.eval_run

    token_savings_pct = (
        round(((b_run.avg_tokens - c_run.avg_tokens) / b_run.avg_tokens) * 100.0, 2)
        if b_run.avg_tokens > 0
        else 0.0
    )

    summary_deltas = {
        "pass_rate_delta": round(c_run.pass_rate - b_run.pass_rate, 4),
        "pass_rate_delta_pp": round((c_run.pass_rate - b_run.pass_rate) * 100.0, 2),
        "passed_delta": c_run.passed_count - b_run.passed_count,
        "avg_tokens_delta": round(c_run.avg_tokens - b_run.avg_tokens, 1),
        "token_savings_pct": token_savings_pct,
        "avg_cost_delta_usd": round(c_run.avg_cost_usd - b_run.avg_cost_usd, 6),
        "avg_latency_delta_ms": round(c_run.avg_latency_ms - b_run.avg_latency_ms, 2),
        "p50_latency_delta_ms": round(c_run.p50_latency_ms - b_run.p50_latency_ms, 2),
        "p95_latency_delta_ms": round(c_run.p95_latency_ms - b_run.p95_latency_ms, 2),
    }

    base_cats = {row["category"]: row for row in _category_breakdown(comparison.baseline.results)}
    cand_cats = {row["category"]: row for row in _category_breakdown(comparison.candidate.results)}
    categories: list[dict[str, Any]] = []
    for cat in CANONICAL_CATEGORIES:
        bc = base_cats[cat]
        cc = cand_cats[cat]
        cat_token_savings = (
            round(((bc["avg_tokens"] - cc["avg_tokens"]) / bc["avg_tokens"]) * 100.0, 2)
            if bc["avg_tokens"] > 0
            else 0.0
        )
        categories.append(
            {
                "category": cat,
                "baseline_passed": bc["passed"],
                "baseline_total": bc["total"],
                "baseline_pass_rate": bc["pass_rate"],
                "baseline_avg_tokens": bc["avg_tokens"],
                "baseline_avg_latency_ms": bc["avg_latency_ms"],
                "candidate_passed": cc["passed"],
                "candidate_total": cc["total"],
                "candidate_pass_rate": cc["pass_rate"],
                "candidate_avg_tokens": cc["avg_tokens"],
                "candidate_avg_latency_ms": cc["avg_latency_ms"],
                "pass_rate_delta_pp": round((cc["pass_rate"] - bc["pass_rate"]) * 100.0, 2),
                "token_savings_pct": cat_token_savings,
            }
        )

    b_by_task = {r.task_id: r for r in comparison.baseline.results}
    c_by_task = {r.task_id: r for r in comparison.candidate.results}
    all_task_ids = sorted(set(b_by_task) | set(c_by_task), key=_task_sort_key)

    tasks: list[dict[str, Any]] = []
    for task_id in all_task_ids:
        b_item = b_by_task.get(task_id)
        c_item = c_by_task.get(task_id)
        ref = c_item or b_item
        assert ref is not None

        if b_item is not None and c_item is not None:
            if not b_item.passed and c_item.passed:
                change = "improved"
            elif b_item.passed and not c_item.passed:
                change = "regressed"
            elif b_item.passed and c_item.passed:
                change = "both_passed"
            else:
                change = "both_failed"
            token_delta = c_item.total_tokens - b_item.total_tokens
            latency_delta = round(c_item.duration_ms - b_item.duration_ms, 2)
        else:
            change = "single"
            token_delta = None
            latency_delta = None

        tasks.append(
            {
                "task_id": task_id,
                "category": ref.category,
                "difficulty": ref.difficulty,
                "baseline": b_item.model_dump(mode="json") if b_item is not None else None,
                "candidate": c_item.model_dump(mode="json") if c_item is not None else None,
                "status_change": change,
                "token_delta": token_delta,
                "latency_delta_ms": latency_delta,
            }
        )

    return {
        "baseline": comparison.baseline.model_dump(mode="json"),
        "candidate": comparison.candidate.model_dump(mode="json"),
        "summary_deltas": summary_deltas,
        "categories": categories,
        "tasks": tasks,
    }


@router.get("")
def list_evals(
    request: Request,
    strategy: StrategyName | None = Query(default=None),
    mode: EvalMode | None = Query(default=None),
) -> dict[str, Any]:
    ctx = _ctx(request)
    evals = ctx.store.list_eval_runs()
    if strategy is not None:
        evals = [e for e in evals if e.strategy == strategy]
    if mode is not None:
        evals = [e for e in evals if e.mode == mode]
    return {
        "evals": [e.model_dump(mode="json") for e in evals],
        "total": len(evals),
    }


@router.get("/compare")
def compare_evals(
    request: Request,
    baseline_id: str = Query(..., min_length=1),
    optimized_id: str | None = Query(default=None),
    candidate_id: str | None = Query(default=None),
) -> dict[str, Any]:
    ctx = _ctx(request)
    target_id = optimized_id or candidate_id
    if not target_id:
        raise HTTPException(
            status_code=422,
            detail="Query parameter 'optimized_id' (or 'candidate_id') is required.",
        )

    baseline = ctx.store.get_eval_detail(baseline_id)
    candidate = ctx.store.get_eval_detail(target_id)
    return _build_comparison_payload(baseline, candidate)


@router.get("/jobs")
def list_eval_jobs(request: Request) -> dict[str, Any]:
    ctx = _ctx(request)
    with ctx.eval_jobs_lock:
        jobs = sorted(
            ctx.eval_jobs.values(),
            key=lambda item: item.started_at,
            reverse=True,
        )
        return {
            "jobs": [job.model_dump(mode="json") for job in jobs],
            "total": len(jobs),
        }


@router.get("/jobs/{job_id}")
def get_eval_job(request: Request, job_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    with ctx.eval_jobs_lock:
        job = ctx.eval_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Eval job not found: {job_id}")
        return job.model_dump(mode="json")


@router.post("/run", status_code=202)
def trigger_eval_run(
    request: Request,
    body: EvalRunTriggerRequest | None = None,
) -> dict[str, Any]:
    ctx = _ctx(request)
    req = body or EvalRunTriggerRequest()

    if ctx.public_demo is not None:
        if req.mode != "mock":
            raise HTTPException(status_code=400, detail="Public demo supports offline evals only")
        ctx.public_demo.limit(request)
        req = req.model_copy(update={"model": None})

    if req.mode == "live" and ctx.settings.api_key is None and not ctx.custom_eval_executor:
        raise HTTPException(
            status_code=400,
            detail=(
                "Live evaluation requires an API key "
                "(set DEEPSEEK_API_KEY, LLM_API_KEY, or OPENAI_API_KEY)."
            ),
        )

    job = EvalJobState(
        status="running",
        mode=req.mode,
        compare=req.compare,
        strategy=req.strategy,
        message="Running benchmark evaluation...",
    )
    with ctx.eval_jobs_lock:
        ctx.eval_jobs[job.job_id] = job

    def _execute() -> None:
        try:
            outcome = ctx.eval_executor(req, ctx.store, ctx.settings)
            with ctx.eval_jobs_lock:
                current = ctx.eval_jobs[job.job_id]
                ctx.eval_jobs[job.job_id] = current.model_copy(
                    update={
                        "status": "completed",
                        "finished_at": datetime.now(UTC),
                        "baseline_eval_run_id": outcome.get("baseline_eval_run_id"),
                        "optimized_eval_run_id": outcome.get("optimized_eval_run_id"),
                        "eval_run_ids": list(outcome.get("eval_run_ids", [])),
                        "message": str(outcome.get("message", "Evaluation completed.")),
                        "error": None,
                    }
                )
        except Exception as exc:
            with ctx.eval_jobs_lock:
                current = ctx.eval_jobs[job.job_id]
                ctx.eval_jobs[job.job_id] = current.model_copy(
                    update={
                        "status": "failed",
                        "finished_at": datetime.now(UTC),
                        "message": "Evaluation failed.",
                        "error": str(exc),
                    }
                )

    if req.wait:
        _execute()
        with ctx.eval_jobs_lock:
            return ctx.eval_jobs[job.job_id].model_dump(mode="json")

    if ctx.public_demo is not None:
        ctx.public_demo.submit(_execute)
    else:
        thread = threading.Thread(
            target=_execute,
            name=f"mini-agent-eval-{job.job_id[:8]}",
            daemon=True,
        )
        thread.start()
    return job.model_dump(mode="json")


@router.get("/{eval_run_id}")
def get_eval_detail(request: Request, eval_run_id: str) -> dict[str, Any]:
    ctx = _ctx(request)
    detail = ctx.store.get_eval_detail(eval_run_id)
    payload = detail.model_dump(mode="json")
    payload["categories"] = _category_breakdown(detail.results)
    return payload
