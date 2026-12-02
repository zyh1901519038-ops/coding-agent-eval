"""Core synchronous agent runner with context compaction, budget guards, and trace events."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from mini_agent.config import Settings
from mini_agent.context.base import ContextStrategy
from mini_agent.context.baseline import BaselineContextStrategy
from mini_agent.core.prompts import get_system_prompt
from mini_agent.llm.base import LLMClient, LLMError
from mini_agent.schemas import (
    FileDiff,
    RunDetail,
    RunEvent,
    RunFinishUpdate,
    RunRecord,
    StepRecord,
    StepType,
    TerminalStatus,
    ToolCallRecord,
    ToolResult,
    ToolSpec,
    WorkingMemory,
)
from mini_agent.tools.base import ToolError, ToolProvider
from mini_agent.trace.base import TraceStoreProtocol

_MUTATING_TOOL_NAMES = {
    "write_file",
    "replace_in_file",
    "edit_file",
    "delete_file",
    "rollback_file",
}
_TEST_CMD_RE = re.compile(r"\b(pytest|unittest|test|tests)\b", re.IGNORECASE)
_SYMBOL_DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
_PYTEST_SUMMARY_RE = re.compile(
    r"(\d+\s+(?:passed|failed|error|errors|skipped).*|FAILED\s+\S+.*|AssertionError.*)",
    re.IGNORECASE,
)


def truncate_tool_output(text: str, limit: int = 8000) -> str:
    """Apply head-70%/tail-30% truncation so oversized outputs preserve both cause and tail."""
    if limit <= 0 or len(text) <= limit:
        return text
    marker = f"\n...[已截断，原长 {len(text)} 字符]...\n"
    if limit <= len(marker) + 10:
        return text[:limit] + f"\n...[已截断，原长 {len(text)}]"
    usable = limit - len(marker)
    head_len = int(usable * 0.7)
    tail_len = usable - head_len
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _append_unique(items: list[str], value: str, *, max_items: int) -> None:
    cleaned = value.strip()
    if not cleaned:
        return
    if cleaned in items:
        items.remove(cleaned)
    items.append(cleaned)
    if len(items) > max_items:
        del items[:-max_items]


def _extract_test_summary(content: str, ok: bool) -> str:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return "ok" if ok else "failed (empty output)"
    matches = [line for line in lines if _PYTEST_SUMMARY_RE.search(line)]
    if matches:
        summary = " | ".join(matches[-2:])
    else:
        summary = " | ".join(lines[-2:])
    return summary[:280]


def _brief_target(arguments: dict[str, Any]) -> str:
    for key in ("path", "file_path", "symbol", "pattern", "cmd", "command"):
        if arguments.get(key):
            return str(arguments[key])[:60]
    return ""


def _is_test_call(name: str, arguments: dict[str, Any]) -> bool:
    if name == "parse_pytest_output" or name.endswith("parse_pytest_output"):
        return True
    if name in {"run_command", "run_shell"}:
        cmd = str(arguments.get("cmd") or arguments.get("command") or "")
        return bool(_TEST_CMD_RE.search(cmd))
    return False


def _looks_like_failed_test(content: str) -> bool:
    lowered = content.lower()
    if "exit_code=" in lowered and "exit_code=0" not in lowered:
        return True
    return "FAILED" in content or "Traceback (most recent call last)" in content


def update_working_memory(
    memory: WorkingMemory,
    *,
    turn: int,
    call: ToolCallRecord,
    result: ToolResult,
    spec: ToolSpec | None,
) -> None:
    """Deterministically update WorkingMemory facts from one completed tool invocation."""
    args = call.arguments
    path = args.get("path") or args.get("file_path")
    is_mutating = call.name in _MUTATING_TOOL_NAMES or (spec is not None and not spec.read_only)

    if is_mutating and result.ok and path:
        _append_unique(memory.modified_files, str(path), max_items=20)

    if _is_test_call(call.name, args):
        memory.last_test_summary = _extract_test_summary(result.content, result.ok)

    if result.ok and (
        call.name in {"ast_outline", "find_references", "read_file", "search_code"}
        or call.name.endswith("ast_outline")
        or call.name.endswith("find_references")
    ):
        explicit_symbol = args.get("symbol")
        if explicit_symbol:
            _append_unique(memory.key_symbols, str(explicit_symbol), max_items=30)
        for match in _SYMBOL_DEF_RE.finditer(result.content[:6000]):
            _append_unique(memory.key_symbols, match.group(1), max_items=30)

    failed_test = _is_test_call(call.name, args) and _looks_like_failed_test(result.content)
    if not result.ok or failed_test:
        target = _brief_target(args)
        reason = result.error or _extract_test_summary(result.content, False)
        note = f"turn {turn}: {call.name}({target}) -> {reason[:120]}"
        _append_unique(memory.failed_attempts, note, max_items=10)

    summary_parts = [f"turn={turn}"]
    if memory.modified_files:
        summary_parts.append(f"modified={len(memory.modified_files)}")
    if memory.last_test_summary:
        summary_parts.append(f"test={memory.last_test_summary[:100]}")
    memory.summary = "; ".join(summary_parts)


def _diff_signature(diffs: list[FileDiff]) -> list[tuple[str, str, int, int, str]]:
    return [
        (d.file_path, d.change_type, d.additions, d.deletions, d.unified_diff) for d in diffs
    ]


class AgentRunner:
    """Synchronous coding-agent execution loop with TraceStore persistence and SSE events."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolProvider,
        context_strategy: ContextStrategy | None = None,
        trace_store: TraceStoreProtocol | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
        diff_collector: Callable[[], list[FileDiff]] | None = None,
        *,
        settings: Settings | None = None,
        max_turns: int | None = None,
        token_budget: int | None = None,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        model_name: str | None = None,
        sandbox_mode: str = "native",
        tool_output_char_limit: int = 8000,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.context_strategy: ContextStrategy = (
            context_strategy if context_strategy is not None else BaselineContextStrategy()
        )
        self.trace_store = trace_store
        self.on_event = on_event
        self.diff_collector = diff_collector
        self._settings = settings

        default_turns = settings.max_turns if settings is not None else 12
        default_budget = settings.context_token_budget if settings is not None else 6000
        self.max_turns = max_turns if max_turns is not None else default_turns
        self.token_budget = token_budget if token_budget is not None else default_budget
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd
        self.model_name = (
            model_name
            if model_name is not None
            else str(getattr(llm, "model", None) or (settings.model if settings else "unknown"))
        )
        self.sandbox_mode = sandbox_mode
        self.tool_output_char_limit = tool_output_char_limit
        self.cancel_check = cancel_check

    def run(
        self,
        task: str,
        workspace: Path | str = Path("."),
        *,
        run_id: str | None = None,
        eval_run_id: str | None = None,
        eval_task_id: str | None = None,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        token_budget: int | None = None,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        on_event: Callable[[RunEvent], None] | None = None,
        diff_collector: Callable[[], list[FileDiff]] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        create_run_record: bool = True,
    ) -> RunDetail:
        effective_max_turns = max_turns if max_turns is not None else self.max_turns
        effective_token_budget = token_budget if token_budget is not None else self.token_budget
        effective_max_total_tokens = (
            max_total_tokens if max_total_tokens is not None else self.max_total_tokens
        )
        effective_max_cost_usd = max_cost_usd if max_cost_usd is not None else self.max_cost_usd
        event_cb = on_event if on_event is not None else self.on_event
        collector = diff_collector if diff_collector is not None else self.diff_collector
        should_cancel = cancel_check if cancel_check is not None else self.cancel_check

        if effective_max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if effective_token_budget < 0:
            raise ValueError("token_budget must be nonnegative")

        workspace_path = Path(workspace)
        resolved_run_id = run_id or str(uuid4())
        run_record = RunRecord(
            run_id=resolved_run_id,
            task=task,
            workspace=workspace_path,
            strategy=self.context_strategy.name,
            model=self.model_name,
            sandbox_mode=self.sandbox_mode,
            status="running",
            eval_run_id=eval_run_id,
            eval_task_id=eval_task_id,
        )
        if self.trace_store is not None and create_run_record:
            self.trace_store.create_run(run_record)

        steps: list[StepRecord] = []
        latest_diffs: list[FileDiff] = []
        last_diff_sig: list[tuple[str, str, int, int, str]] = []

        def emit(turn: int, event_type: Any, payload: dict[str, Any]) -> None:
            if event_cb is None:
                return
            event_cb(
                RunEvent(
                    run_id=resolved_run_id,
                    turn=turn,
                    event_type=event_type,
                    payload=payload,
                )
            )

        def record_step(step: StepRecord) -> None:
            steps.append(step)
            if self.trace_store is not None:
                self.trace_store.append_step(step)

        def sync_diffs(turn: int) -> None:
            nonlocal latest_diffs, last_diff_sig
            if collector is None:
                return
            raw_diffs = collector()
            attached = [
                diff if diff.run_id == resolved_run_id else diff.model_copy(
                    update={"run_id": resolved_run_id}
                )
                for diff in raw_diffs
            ]
            sig = _diff_signature(attached)
            if sig == last_diff_sig:
                return
            latest_diffs = attached
            last_diff_sig = sig
            if self.trace_store is not None:
                self.trace_store.save_diffs(resolved_run_id, latest_diffs)
            emit(
                turn,
                "diff_updated",
                {
                    "count": len(latest_diffs),
                    "files": [
                        {
                            "diff_id": d.diff_id,
                            "file_path": d.file_path,
                            "change_type": d.change_type,
                            "additions": d.additions,
                            "deletions": d.deletions,
                        }
                        for d in latest_diffs
                    ],
                },
            )

        specs = self.tools.list_specs()
        spec_map = {spec.name: spec for spec in specs}
        openai_tools = self.tools.openai_schemas()

        resolved_prompt = (
            system_prompt
            if system_prompt is not None
            else get_system_prompt(self.context_strategy.name)
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": resolved_prompt},
            {"role": "user", "content": task},
        ]
        memory = WorkingMemory()

        emit(
            0,
            "run_started",
            {
                "task": task,
                "workspace": str(workspace_path),
                "strategy": self.context_strategy.name,
                "model": self.model_name,
                "sandbox_mode": self.sandbox_mode,
                "max_turns": effective_max_turns,
                "token_budget": effective_token_budget,
            },
        )

        run_t0 = time.perf_counter()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cached_tokens = 0
        total_cost_usd = 0.0
        turns_executed = 0
        final_answer = ""
        status: TerminalStatus = "budget_exceeded"

        for turn in range(1, effective_max_turns + 1):
            if should_cancel is not None and should_cancel():
                status = "cancelled"
                break

            turns_executed = turn
            emit(turn, "turn_started", {"turn": turn, "max_turns": effective_max_turns})

            ctx_messages, ctx_metrics = self.context_strategy.build(
                messages, memory, effective_token_budget
            )
            if (
                ctx_metrics.saved_tokens > 0
                or ctx_metrics.folded_count > 0
                or ctx_metrics.summarized_turns > 0
            ):
                compact_preview = (
                    f"raw={ctx_metrics.raw_tokens} sent={ctx_metrics.sent_tokens} "
                    f"saved={ctx_metrics.saved_tokens} folded={ctx_metrics.folded_count} "
                    f"summarized={ctx_metrics.summarized_turns}"
                )
                record_step(
                    StepRecord(
                        run_id=resolved_run_id,
                        turn=turn,
                        step_type="context_compact",
                        result_preview=compact_preview,
                        result_full=compact_preview,
                        ok=True,
                        context_raw_tokens=ctx_metrics.raw_tokens,
                        context_sent_tokens=ctx_metrics.sent_tokens,
                        context_saved_tokens=ctx_metrics.saved_tokens,
                        context_folded_count=ctx_metrics.folded_count,
                        context_summarized_turns=ctx_metrics.summarized_turns,
                    )
                )
                emit(turn, "context_compacted", ctx_metrics.model_dump(mode="json"))

            llm_t0 = time.perf_counter()
            try:
                response = self.llm.chat(ctx_messages, openai_tools or None)
            except (LLMError, Exception) as exc:
                llm_latency_ms = (time.perf_counter() - llm_t0) * 1000.0
                err_msg = str(exc)
                record_step(
                    StepRecord(
                        run_id=resolved_run_id,
                        turn=turn,
                        step_type="llm_call",
                        ok=False,
                        error_msg=err_msg,
                        latency_ms=llm_latency_ms,
                        context_raw_tokens=ctx_metrics.raw_tokens,
                        context_sent_tokens=ctx_metrics.sent_tokens,
                        context_saved_tokens=ctx_metrics.saved_tokens,
                        context_folded_count=ctx_metrics.folded_count,
                        context_summarized_turns=ctx_metrics.summarized_turns,
                    )
                )
                emit(
                    turn,
                    "llm_responded",
                    {
                        "ok": False,
                        "error": err_msg,
                        "latency_ms": llm_latency_ms,
                        "context_metrics": ctx_metrics.model_dump(mode="json"),
                    },
                )
                status = "failed"
                final_answer = f"LLM error: {err_msg}"
                break

            llm_latency_ms = (time.perf_counter() - llm_t0) * 1000.0
            usage = response.usage
            total_prompt_tokens += usage.prompt_tokens
            total_completion_tokens += usage.completion_tokens
            total_cached_tokens += usage.cached_tokens
            total_cost_usd += usage.estimated_cost_usd

            if response.content:
                final_answer = response.content

            record_step(
                StepRecord(
                    run_id=resolved_run_id,
                    turn=turn,
                    step_type="llm_call",
                    thought=response.content or None,
                    result_preview=response.content[:300] if response.content else None,
                    result_full=response.content or None,
                    ok=True,
                    latency_ms=llm_latency_ms,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    context_raw_tokens=ctx_metrics.raw_tokens,
                    context_sent_tokens=ctx_metrics.sent_tokens,
                    context_saved_tokens=ctx_metrics.saved_tokens,
                    context_folded_count=ctx_metrics.folded_count,
                    context_summarized_turns=ctx_metrics.summarized_turns,
                    cost_usd=usage.estimated_cost_usd,
                )
            )
            emit(
                turn,
                "llm_responded",
                {
                    "ok": True,
                    "content": response.content,
                    "tool_calls": [tc.model_dump(mode="json") for tc in response.tool_calls],
                    "usage": usage.model_dump(mode="json"),
                    "latency_ms": llm_latency_ms,
                    "context_metrics": ctx_metrics.model_dump(mode="json"),
                },
            )

            # No tool calls => assistant reached final answer.
            if not response.tool_calls:
                record_step(
                    StepRecord(
                        run_id=resolved_run_id,
                        turn=turn,
                        step_type="final",
                        result_preview=final_answer[:300],
                        result_full=final_answer,
                        ok=True,
                    )
                )
                status = "completed"
                break

            # Enforce cumulative token / cost budget guards before starting more tool work.
            total_used_tokens = total_prompt_tokens + total_completion_tokens
            if (
                effective_max_total_tokens is not None
                and total_used_tokens >= effective_max_total_tokens
            ) or (
                effective_max_cost_usd is not None and total_cost_usd >= effective_max_cost_usd
            ):
                status = "budget_exceeded"
                if not final_answer:
                    final_answer = "Stopped: token or cost budget exceeded."
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            mutated_this_turn = False
            for tc in response.tool_calls:
                spec = spec_map.get(tc.name)
                if spec is not None:
                    tool_source = spec.source
                elif tc.name.startswith("mcp__"):
                    parts = tc.name.split("__")
                    tool_source = f"mcp:{parts[1]}" if len(parts) >= 3 else "mcp:external"
                else:
                    tool_source = "builtin"

                step_type: StepType = "mcp_call" if tool_source.startswith("mcp:") else "tool_call"

                emit(
                    turn,
                    "tool_started",
                    {
                        "call_id": tc.id,
                        "tool_name": tc.name,
                        "tool_source": tool_source,
                        "arguments": tc.arguments,
                    },
                )

                tool_t0 = time.perf_counter()
                try:
                    tool_result = self.tools.call(tc.name, tc.arguments)
                except ToolError as exc:
                    tool_result = ToolResult(
                        ok=False,
                        content=f"[ToolError:{tc.name}] {exc}",
                        error=str(exc),
                    )
                except Exception as exc:
                    err_text = f"{type(exc).__name__}: {exc}"
                    tool_result = ToolResult(
                        ok=False,
                        content=f"[UnexpectedError:{tc.name}] {err_text}",
                        error=err_text,
                    )
                tool_latency_ms = (time.perf_counter() - tool_t0) * 1000.0

                full_output = tool_result.content
                if not tool_result.ok and tool_result.error:
                    if not full_output:
                        full_output = f"[ToolError:{tc.name}] {tool_result.error}"
                    elif tool_result.error not in full_output:
                        full_output = f"{full_output}\nERROR: {tool_result.error}"

                model_content = truncate_tool_output(full_output, limit=self.tool_output_char_limit)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": model_content,
                    }
                )

                update_working_memory(
                    memory,
                    turn=turn,
                    call=tc,
                    result=tool_result,
                    spec=spec,
                )

                preview = full_output[:300]
                record_step(
                    StepRecord(
                        run_id=resolved_run_id,
                        turn=turn,
                        step_type=step_type,
                        tool_name=tc.name,
                        tool_source=tool_source,
                        arguments_json=tc.arguments,
                        result_preview=preview,
                        result_full=full_output,
                        ok=tool_result.ok,
                        error_msg=tool_result.error if not tool_result.ok else None,
                        latency_ms=tool_latency_ms,
                    )
                )
                emit(
                    turn,
                    "tool_finished",
                    {
                        "call_id": tc.id,
                        "tool_name": tc.name,
                        "tool_source": tool_source,
                        "ok": tool_result.ok,
                        "error": tool_result.error if not tool_result.ok else None,
                        "latency_ms": tool_latency_ms,
                        "result_preview": preview,
                    },
                )

                if tc.name in _MUTATING_TOOL_NAMES or (spec is not None and not spec.read_only):
                    mutated_this_turn = True

            if mutated_this_turn:
                sync_diffs(turn)

        # Perform one final diff sync before closing out the run.
        sync_diffs(turns_executed)

        duration_ms = (time.perf_counter() - run_t0) * 1000.0
        finished_at = datetime.now(UTC)
        finish_update = RunFinishUpdate(
            status=status,
            finished_at=finished_at,
            duration_ms=duration_ms,
            total_turns=turns_executed,
            final_answer=final_answer,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            cached_tokens=total_cached_tokens,
            estimated_cost_usd=total_cost_usd,
        )
        if self.trace_store is not None:
            self.trace_store.finish_run(resolved_run_id, finish_update)

        final_run = run_record.model_copy(
            update={
                "status": finish_update.status,
                "finished_at": finish_update.finished_at,
                "duration_ms": finish_update.duration_ms,
                "total_turns": finish_update.total_turns,
                "final_answer": finish_update.final_answer,
                "prompt_tokens": finish_update.prompt_tokens,
                "completion_tokens": finish_update.completion_tokens,
                "total_tokens": finish_update.total_tokens,
                "cached_tokens": finish_update.cached_tokens,
                "estimated_cost_usd": finish_update.estimated_cost_usd,
            }
        )
        emit(
            turns_executed,
            "run_finished",
            {
                "status": final_run.status,
                "total_turns": final_run.total_turns,
                "duration_ms": final_run.duration_ms,
                "prompt_tokens": final_run.prompt_tokens,
                "completion_tokens": final_run.completion_tokens,
                "total_tokens": final_run.total_tokens,
                "cached_tokens": final_run.cached_tokens,
                "estimated_cost_usd": final_run.estimated_cost_usd,
                "final_answer": final_run.final_answer,
                "diff_count": len(latest_diffs),
            },
        )
        return RunDetail(run=final_run, steps=steps, diffs=latest_diffs)
