"""Offline-first evaluation runner with isolated workspaces and A/B comparison.

The runner is deliberately decoupled from the rest of the agent.  By default it
drives a small local agent loop with real filesystem tools and the offline
:class:`~mini_agent.eval.mock_solver.EvalMockLLM`; production packages can be
wired in later through the injectable ``runner_factory`` without changing the
evaluation contract.  Live mode lazily imports Pkg 2's OpenAI-compatible client
when it is available.

Every task gets a fresh temporary workspace, grading runs the hidden pytest
suite exactly once, and only aggregated outcomes leave the runner.  Baseline
and optimized strategies share the same fixtures, model, turn budget and
grading path so their comparison is apples-to-apples.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mini_agent.eval.mock_solver import OFFLINE_SIMULATION_NOTE, make_mock_llm
from mini_agent.eval.tasks import (
    TaskCase,
    TaskFixtureError,
    default_tasks,
    read_text,
    select_tasks,
)
from mini_agent.schemas import (
    BenchmarkTask,
    ContextMetrics,
    EvalComparison,
    EvalConfig,
    EvalRunDetail,
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunRecord,
    StepRecord,
    StrategyName,
    ToolResult,
    WorkingMemory,
)
from mini_agent.tools.base import ToolError
from mini_agent.trace.pricing import estimate_tokens

PYTEST_TIMEOUT_S = 30
TOOL_TIMEOUT_S = 20
SUITE_TEMP_PREFIX = "mini_agent_eval_"
DEFAULT_REPORTS_DIR = Path("reports")

RunnerFactory = Callable[["EvalTaskRequest"], "EvalTaskOutcome"]


class EvalRunnerError(RuntimeError):
    """Evaluation setup failed (unknown task, live mode unavailable, bad patch)."""


@dataclass(frozen=True)
class GradeOutcome:
    """Result of running one task's hidden tests."""

    passed: bool
    tests_passed: int
    tests_total: int
    exit_code: int | None
    output: str
    duration_ms: float

    @property
    def failed_tests(self) -> int:
        """Number of hidden tests that did not pass."""
        return max(0, self.tests_total - self.tests_passed)


@dataclass(frozen=True)
class EvalTaskRequest:
    """Everything an injected runner needs to execute one fixture."""

    case: TaskCase
    workspace: Path
    strategy: StrategyName
    mode: str
    model: str

    @property
    def task(self) -> BenchmarkTask:
        """Frozen benchmark descriptor for this request."""
        return self.case.benchmark

    @property
    def prompt(self) -> str:
        """Natural-language task prompt shown to the solver."""
        return self.case.prompt

    @property
    def max_turns(self) -> int:
        """Turn budget for this fixture."""
        return self.case.max_turns

    @property
    def token_budget(self) -> int:
        """Context token budget for this fixture."""
        return self.case.token_budget


@dataclass
class EvalTaskOutcome:
    """Agent-level output before hidden-test grading."""

    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: float = 0.0
    final_answer: str = ""
    run_id: str | None = None
    error_summary: str | None = None
    steps: list[StepRecord] = field(default_factory=list)
    diffs: list[FileDiff] = field(default_factory=list)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List every workspace file as a relative path.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest in the workspace and report captured output.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search workspace text files with a Python regular expression.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Local tool executor
# ---------------------------------------------------------------------------


class LocalToolExecutor:
    """Minimal real tool provider used when Pkg 1 is not wired in yet."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self.written_files: list[str] = []
        self._originals: dict[str, bytes | None] = {}
        self.test_runs = 0
        self._call_count = 0

    def schemas(self) -> list[dict[str, Any]]:
        """Return a defensive copy of the OpenAI tool schemas."""
        return [json.loads(json.dumps(schema)) for schema in TOOL_SCHEMAS]

    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Dispatch one tool call, converting failures into a ToolResult."""
        self._call_count += 1
        try:
            if name == "list_files":
                return ToolResult(ok=True, content=self._list_files())
            if name == "read_file":
                return ToolResult(ok=True, content=self._read_file(str(arguments["path"])))
            if name == "write_file":
                return ToolResult(
                    ok=True,
                    content=self._write_file(
                        str(arguments["path"]), str(arguments.get("content", ""))
                    ),
                )
            if name == "run_tests":
                return ToolResult(ok=True, content=self._run_tests())
            if name == "search_code":
                return ToolResult(ok=True, content=self._search_code(str(arguments["pattern"])))
            raise ToolError(f"unknown tool: {name}")
        except (KeyError, ToolError, OSError, ValueError) as exc:
            return ToolResult(ok=False, content="", error=f"{type(exc).__name__}: {exc}")

    def _resolve(self, relative_path: str) -> Path:
        if not relative_path or "\x00" in relative_path:
            raise ToolError("path must be a non-empty relative path")
        candidate = Path(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ToolError("path must stay inside the workspace")
        target = (self.workspace / candidate).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ToolError("path must stay inside the workspace")
        return target

    def _list_files(self) -> str:
        entries = sorted(
            path.relative_to(self.workspace).as_posix()
            for path in self.workspace.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        )
        return "[list_files]\n" + "\n".join(entries)

    def _read_file(self, relative_path: str) -> str:
        target = self._resolve(relative_path)
        if not target.is_file():
            raise ToolError(f"no such file: {relative_path}")
        if target.stat().st_size > 400_000:
            raise ToolError("file is too large to read in one call")
        body = read_text(target)
        return f"[read_file] {Path(relative_path).as_posix()}\n{body}"

    def _write_file(self, relative_path: str, content: str) -> str:
        target = self._resolve(relative_path)
        normalized_path = Path(relative_path).as_posix()
        if normalized_path not in self._originals:
            self._originals[normalized_path] = target.read_bytes() if target.is_file() else None
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized = content.replace("\r\n", "\n")
        target.write_text(normalized, encoding="utf-8", newline="\n")
        if normalized_path not in self.written_files:
            self.written_files.append(normalized_path)
        return f"[write_file] {normalized_path}\nWrote {len(normalized.encode('utf-8'))} bytes."

    def get_diffs(self) -> list[FileDiff]:
        """Compute unified diffs for all files modified during this local runtime session."""
        diffs: list[FileDiff] = []
        for rel_path, original in sorted(self._originals.items()):
            target = self._resolve(rel_path)
            current = target.read_bytes() if target.is_file() else None
            if original == current:
                continue
            old_text = original.decode("utf-8", errors="replace") if original is not None else ""
            new_text = current.decode("utf-8", errors="replace") if current is not None else ""
            before = "/dev/null" if original is None else f"a/{rel_path}"
            after = "/dev/null" if current is None else f"b/{rel_path}"
            lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=before,
                    tofile=after,
                )
            )
            additions = sum(1 for ln in lines[2:] if ln.startswith("+"))
            deletions = sum(1 for ln in lines[2:] if ln.startswith("-"))
            if original is None:
                change_type = "added"
            elif current is None:
                change_type = "deleted"
            else:
                change_type = "modified"
            diffs.append(
                FileDiff(
                    file_path=rel_path,
                    change_type=change_type,  # type: ignore[arg-type]
                    additions=additions,
                    deletions=deletions,
                    unified_diff="".join(lines),
                    original_content=original,
                    new_content=current,
                )
            )
        return diffs

    def _run_tests(self) -> str:
        self.test_runs += 1
        completed = _run_subprocess(
            [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
            cwd=self.workspace,
            timeout_s=TOOL_TIMEOUT_S,
        )
        output = (completed.stdout + completed.stderr).strip()
        body = output or "no tests collected"
        return f"[run_tests] exit_code={completed.exit_code}\n{body}"

    def _search_code(self, pattern: str) -> str:
        try:
            expression = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"invalid regular expression: {exc}") from exc
        matches: list[str] = []
        for path in sorted(self.workspace.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() not in {".py", ".md", ".txt", ".log", ".json", ".csv"}:
                continue
            try:
                lines = read_text(path).splitlines()
            except UnicodeDecodeError:
                continue
            relative = path.relative_to(self.workspace).as_posix()
            for number, line in enumerate(lines, start=1):
                if expression.search(line):
                    matches.append(f"{relative}:{number}: {line.strip()}")
                    if len(matches) >= 40:
                        break
            if len(matches) >= 40:
                break
        body = "\n".join(matches) if matches else "(no matches)"
        return f"[search_code] {pattern}\n{body}"


# ---------------------------------------------------------------------------
# baseline / optimized context simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextBundle:
    """Compacted messages plus the metrics recorded for one turn."""

    messages: list[dict[str, Any]]
    metrics: ContextMetrics


def _message_tokens(message: Mapping[str, Any]) -> int:
    return estimate_tokens(json.dumps(message, ensure_ascii=False, default=str))


def _messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(_message_tokens(message) for message in messages)


def _split_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Split system/user prefix from atomic assistant/tool interaction units."""
    prefix: list[dict[str, Any]] = []
    units: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] | None = None
    for message in messages:
        if message.get("role") == "assistant":
            current = [message]
            units.append(current)
        elif current is None:
            prefix.append(message)
        else:
            current.append(message)
    return prefix, units


def _working_memory_message(memory: WorkingMemory) -> dict[str, Any]:
    lines = ["WORKING MEMORY (pinned by the optimized context strategy)"]
    lines.append(f"modified_files: {', '.join(memory.modified_files) or '(none)'}")
    lines.append(f"key_symbols: {', '.join(memory.key_symbols) or '(none)'}")
    lines.append(f"last_test_summary: {memory.last_test_summary or '(none)'}")
    lines.append(f"failed_attempts: {', '.join(memory.failed_attempts) or '(none)'}")
    lines.append(f"progress: {memory.summary or '(none)'}")
    return {"role": "system", "content": "\n".join(lines)}


def _fold_tool_message(message: dict[str, Any]) -> dict[str, Any]:
    """Collapse one verbose tool observation into a compact structured summary."""
    content = str(message.get("content", ""))
    marker, _, rest = content.partition("\n")
    if marker.startswith("[read_file]"):
        path = marker.replace("[read_file]", "").strip().split(" | ")[0]
        body = rest
        line_count = len(body.splitlines())
        if path.endswith(".py"):
            symbols = sorted(set(re.findall(r"^(?:def|class)\s+(\w+)", body, re.MULTILINE)))
            detail = f"symbols: {', '.join(symbols[:8]) or '(none)'}"
        else:
            head = next((line.strip() for line in body.splitlines() if line.strip()), "")
            detail = f"head: {head[:180]}"
        folded = f"[read_file] {path} | {line_count} lines | {detail}"
    elif marker.startswith("[run_tests]"):
        tail = " ".join(rest.splitlines()[:4])[:220]
        folded = f"{marker} | {tail}"
    elif marker.startswith("[write_file]"):
        folded = marker
    elif marker.startswith("[search_code]"):
        matches = [line for line in rest.splitlines() if line.strip() and line != "(no matches)"]
        folded = f"{marker} | {len(matches)} matches | {tail_or_empty(matches[:2])}"
    elif marker.startswith("[list_files]"):
        files = [line for line in rest.splitlines() if line.strip()]
        folded = f"[list_files] {len(files)} files"
    else:
        folded = content[:240]
    return {**message, "content": folded}


def tail_or_empty(lines: Sequence[str]) -> str:
    """Join a short preview list for folded search summaries."""
    return " / ".join(lines)


class BaselineContextStrategy:
    """FIFO truncation that keeps complete interaction units and raw outputs."""

    name: StrategyName = "baseline"

    def build(
        self, messages: list[dict[str, Any]], memory: WorkingMemory, token_budget: int
    ) -> ContextBundle:
        prefix, units = _split_messages(messages)
        raw_tokens = _messages_tokens(messages)
        selected: list[list[dict[str, Any]]] = []
        used = _messages_tokens(prefix)
        for unit in reversed(units):
            cost = _messages_tokens(unit)
            if selected and used + cost > token_budget:
                break
            selected.insert(0, unit)
            used += cost
        compacted = list(prefix)
        for unit in selected:
            compacted.extend(unit)
        sent_tokens = _messages_tokens(compacted)
        metrics = ContextMetrics(
            raw_tokens=raw_tokens,
            sent_tokens=sent_tokens,
            saved_tokens=max(0, raw_tokens - sent_tokens),
            folded_count=0,
            summarized_turns=0,
        )
        return ContextBundle(messages=compacted, metrics=metrics)


class OptimizedContextStrategy:
    """Observation folding plus a pinned working-memory board."""

    name: StrategyName = "optimized"

    def build(
        self, messages: list[dict[str, Any]], memory: WorkingMemory, token_budget: int
    ) -> ContextBundle:
        prefix, units = _split_messages(messages)
        raw_tokens = _messages_tokens(messages)
        memory_message = _working_memory_message(memory)
        head = list(prefix[:1]) + [memory_message] + list(prefix[1:])
        folded_count = 0

        def assemble(fold_all: bool) -> list[dict[str, Any]]:
            nonlocal folded_count
            compacted = list(head)
            folded_count = 0
            # Never fold the newest interaction unit so the LLM always sees its latest tool output.
            keep_full = min(1, len(units)) if fold_all else min(2, len(units))
            cutoff = len(units) - keep_full
            for index, unit in enumerate(units):
                for message in unit:
                    if index < cutoff and message.get("role") == "tool":
                        compacted.append(_fold_tool_message(message))
                        folded_count += 1
                    else:
                        compacted.append(message)
            return compacted

        compacted = assemble(fold_all=False)
        if _messages_tokens(compacted) > token_budget:
            compacted = assemble(fold_all=True)
        while len(compacted) > len(head) + 1 and _messages_tokens(compacted) > token_budget:
            # Drop the oldest interaction unit while keeping the newest one intact.
            removal = next(
                (
                    index
                    for index in range(len(head), len(compacted) - 1)
                    if compacted[index].get("role") == "assistant"
                ),
                None,
            )
            if removal is None:
                break
            del compacted[removal : removal + 1]
            if removal < len(compacted) and compacted[removal].get("role") == "tool":
                while removal < len(compacted) and compacted[removal].get("role") == "tool":
                    del compacted[removal]
        sent_tokens = _messages_tokens(compacted)
        metrics = ContextMetrics(
            raw_tokens=raw_tokens,
            sent_tokens=sent_tokens,
            saved_tokens=max(0, raw_tokens - sent_tokens),
            folded_count=folded_count,
            summarized_turns=0,
        )
        return ContextBundle(messages=compacted, metrics=metrics)


def build_context_strategy(
    strategy: StrategyName,
) -> BaselineContextStrategy | OptimizedContextStrategy:
    """Return the simulated strategy used by the offline local runtime."""
    if strategy == "baseline":
        return BaselineContextStrategy()
    if strategy == "optimized":
        return OptimizedContextStrategy()
    raise EvalRunnerError(f"unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Local agent runtime
# ---------------------------------------------------------------------------


class LocalAgentRuntime:
    """Small real agent loop: real tools, real workspace, injectable LLM."""

    def __init__(self, request: EvalTaskRequest, llm: Any) -> None:
        self.request = request
        self.llm = llm
        self.workspace = request.workspace
        self._symbol_pattern = re.compile(r"^(?:def|class)\s+(\w+)", re.MULTILINE)

    def run(self) -> EvalTaskOutcome:
        """Drive the loop and return usage and turn counts (never grades)."""
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self.request.prompt},
        ]
        memory = WorkingMemory()
        strategy = build_context_strategy(self.request.strategy)
        executor = LocalToolExecutor(self.workspace)
        outcome = EvalTaskOutcome()
        final_answer = ""
        try:
            for turn in range(1, self.request.max_turns + 1):
                compact_t0 = time.perf_counter()
                bundle = strategy.build(messages, memory, self.request.token_budget)
                compact_ms = (time.perf_counter() - compact_t0) * 1000.0
                if bundle.metrics.saved_tokens > 0 or bundle.metrics.folded_count > 0:
                    outcome.steps.append(
                        StepRecord(
                            run_id="pending",
                            turn=turn,
                            step_type="context_compact",
                            thought="Compacted context observations and pinned working memory.",
                            latency_ms=round(compact_ms, 2),
                            context_raw_tokens=bundle.metrics.raw_tokens,
                            context_sent_tokens=bundle.metrics.sent_tokens,
                            context_saved_tokens=bundle.metrics.saved_tokens,
                            context_folded_count=bundle.metrics.folded_count,
                            context_summarized_turns=bundle.metrics.summarized_turns,
                        )
                    )
                llm_t0 = time.perf_counter()
                response = self.llm.chat(bundle.messages, executor.schemas())
                llm_ms = (time.perf_counter() - llm_t0) * 1000.0
                outcome.turns = turn
                outcome.prompt_tokens += response.usage.prompt_tokens
                outcome.completion_tokens += response.usage.completion_tokens
                outcome.total_tokens += response.usage.total_tokens
                outcome.cost_usd += response.usage.estimated_cost_usd
                if not response.tool_calls:
                    final_answer = response.content
                    outcome.steps.append(
                        StepRecord(
                            run_id="pending",
                            turn=turn,
                            step_type="final",
                            thought=response.content[:300],
                            result_preview=response.content[:300],
                            result_full=response.content,
                            latency_ms=round(llm_ms, 2),
                            prompt_tokens=response.usage.prompt_tokens,
                            completion_tokens=response.usage.completion_tokens,
                            cost_usd=response.usage.estimated_cost_usd,
                            context_raw_tokens=bundle.metrics.raw_tokens,
                            context_sent_tokens=bundle.metrics.sent_tokens,
                            context_saved_tokens=bundle.metrics.saved_tokens,
                            context_folded_count=bundle.metrics.folded_count,
                        )
                    )
                    break
                outcome.steps.append(
                    StepRecord(
                        run_id="pending",
                        turn=turn,
                        step_type="llm_call",
                        thought=(response.content or "")[:300],
                        latency_ms=round(llm_ms, 2),
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        cost_usd=response.usage.estimated_cost_usd,
                        context_raw_tokens=bundle.metrics.raw_tokens,
                        context_sent_tokens=bundle.metrics.sent_tokens,
                        context_saved_tokens=bundle.metrics.saved_tokens,
                        context_folded_count=bundle.metrics.folded_count,
                    )
                )
                messages.append(_assistant_message(response))
                for call in response.tool_calls:
                    tool_t0 = time.perf_counter()
                    result = executor.call(call.name, call.arguments)
                    tool_ms = (time.perf_counter() - tool_t0) * 1000.0
                    outcome.steps.append(
                        StepRecord(
                            run_id="pending",
                            turn=turn,
                            step_type="tool_call",
                            tool_name=call.name,
                            tool_source="builtin",
                            arguments_json=dict(call.arguments),
                            result_preview=result.content[:300],
                            result_full=result.content,
                            ok=result.ok,
                            error_msg=result.error,
                            latency_ms=round(tool_ms, 2),
                        )
                    )
                    messages.append(_tool_message(call.id, call.name, result))
                    self._update_memory(memory, call.name, dict(call.arguments), result)
            else:
                final_answer = "Turn budget exhausted before a final answer was produced."
        except Exception as exc:  # noqa: BLE001 - a failed task must still be graded
            outcome.error_summary = f"{type(exc).__name__}: {exc}"
        outcome.diffs = executor.get_diffs()
        outcome.final_answer = final_answer
        outcome.duration_ms = (time.perf_counter() - started) * 1000.0
        return outcome

    def _system_prompt(self) -> str:
        case = self.request.case
        return (
            "You are solving one self-contained offline benchmark task. Work only inside "
            "the provided workspace. Read the relevant files, apply the smallest correct "
            "fix, and run tests when they are available.\n"
            f"Task {case.task_id}: {case.title}\n"
            f"Mode: {OFFLINE_SIMULATION_NOTE if self.request.mode == 'mock' else 'Live LLM'}"
        )

    def _update_memory(
        self, memory: WorkingMemory, tool_name: str, arguments: dict[str, Any], result: ToolResult
    ) -> None:
        if not result.ok:
            memory.failed_attempts.append(f"{tool_name} failed: {result.error}")
            memory.failed_attempts = memory.failed_attempts[-5:]
            return
        path = str(arguments.get("path", ""))
        if tool_name == "read_file" and path:
            if path.endswith(".py"):
                symbols = self._symbol_pattern.findall(result.content)
                for symbol in symbols:
                    if symbol not in memory.key_symbols:
                        memory.key_symbols.append(symbol)
                memory.key_symbols = memory.key_symbols[-16:]
            memory.summary = f"read: {path}"
        elif tool_name == "write_file" and path and path not in memory.modified_files:
            memory.modified_files.append(path)
        elif tool_name == "run_tests":
            memory.last_test_summary = result.content.splitlines()[-1][:300]
            if "failed" in result.content.lower() or "error" in result.content.lower():
                memory.failed_attempts.append("test run reported failures")
                memory.failed_attempts = memory.failed_attempts[-5:]


def _assistant_message(response: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                },
            }
            for call in response.tool_calls
        ]
    return message


def _tool_message(call_id: str, name: str, result: ToolResult) -> dict[str, Any]:
    content = result.content if result.ok else f"[tool_error] {result.error or 'failed'}"
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


# ---------------------------------------------------------------------------
# Live mode adapter
# ---------------------------------------------------------------------------


def _build_live_llm(model: str) -> Any:
    """Lazily construct Pkg 2's OpenAI-compatible client when available."""
    try:
        from mini_agent.llm.openai_compat import OpenAICompatLLM
    except ImportError as exc:
        raise EvalRunnerError(
            "live mode needs Pkg 2's mini_agent.llm.openai_compat.OpenAICompatLLM; "
            "inject runner_factory while that package is still being developed"
        ) from exc
    from mini_agent.config import Settings

    settings = Settings(model=model)
    if settings.api_key is None:
        raise EvalRunnerError(
            "live mode requires DEEPSEEK_API_KEY, LLM_API_KEY or OPENAI_API_KEY; "
            "use --mode mock for a zero-cost offline run"
        )
    try:
        return OpenAICompatLLM(settings=settings)
    except TypeError:
        try:
            return OpenAICompatLLM()
        except Exception as exc:  # noqa: BLE001 - surface a clear integration error
            raise EvalRunnerError(
                f"could not construct OpenAICompatLLM for live mode: {exc}; inject runner_factory"
            ) from exc


def default_runner(request: EvalTaskRequest) -> EvalTaskOutcome:
    """Built-in runner used for mock mode and lightweight live runs."""
    if request.mode == "mock":
        llm = make_mock_llm(request.case)
    elif request.mode == "live":
        llm = _build_live_llm(request.model)
    else:
        raise EvalRunnerError(f"unknown evaluation mode: {request.mode}")
    return LocalAgentRuntime(request, llm).run()


# ---------------------------------------------------------------------------
# Grading helpers
# ---------------------------------------------------------------------------


def copy_workspace(task: TaskCase | BenchmarkTask, destination: Path) -> Path:
    """Copy a fixture's buggy workspace into an isolated directory."""
    benchmark = task.benchmark if isinstance(task, TaskCase) else task
    destination = Path(destination)
    shutil.copytree(benchmark.workspace_dir, destination)
    return destination


def grade_workspace(
    task: TaskCase | BenchmarkTask,
    workspace: Path,
    *,
    hidden_tests: Path | None = None,
    timeout_s: int = PYTEST_TIMEOUT_S,
) -> GradeOutcome:
    """Install the hidden tests into ``workspace`` and run them with pytest."""
    benchmark = task.benchmark if isinstance(task, TaskCase) else task
    hidden = Path(hidden_tests) if hidden_tests is not None else benchmark.hidden_tests
    started = time.perf_counter()
    try:
        test_names = _install_hidden_tests(hidden, Path(workspace), benchmark.task_id)
        completed = _run_subprocess(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--no-header",
                "-p",
                "no:cacheprovider",
                *test_names,
            ],
            cwd=Path(workspace),
            timeout_s=timeout_s,
        )
    except (OSError, EvalRunnerError) as exc:
        return GradeOutcome(
            passed=False,
            tests_passed=0,
            tests_total=0,
            exit_code=None,
            output=f"grading setup failed: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )
    output = (completed.stdout + completed.stderr).strip()
    counts = parse_pytest_counts(output)
    tests_passed = counts["passed"] + counts["xpassed"]
    tests_total = sum(counts.values())
    passed = (
        completed.exit_code == 0
        and not completed.timed_out
        and tests_total > 0
        and tests_passed == tests_total
        and counts["failed"] == 0
        and counts["errors"] == 0
    )
    return GradeOutcome(
        passed=passed,
        tests_passed=tests_passed,
        tests_total=tests_total,
        exit_code=completed.exit_code,
        output=output,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


def parse_pytest_counts(output: str) -> dict[str, int]:
    """Parse pytest's quiet summary line into passed/failed/error counts."""
    patterns = {
        "passed": r"(\d+)\s+passed",
        "failed": r"(\d+)\s+failed",
        "errors": r"(\d+)\s+errors?",
        "skipped": r"(\d+)\s+skipped",
        "xfailed": r"(\d+)\s+xfailed",
        "xpassed": r"(\d+)\s+xpassed",
    }
    counts: dict[str, int] = {}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, output)
        counts[key] = int(matches[-1]) if matches else 0
    return counts


@dataclass(frozen=True)
class CompletedProcess:
    """Small subprocess result with explicit timeout reporting."""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


def _run_subprocess(argv: Sequence[str], *, cwd: Path, timeout_s: int) -> CompletedProcess:
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
    )
    try:
        completed = subprocess.run(
            list(argv),
            cwd=Path(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _decode_timeout_stream(exc.stdout)
        stderr = _decode_timeout_stream(exc.stderr)
        return CompletedProcess(exit_code=None, stdout=stdout, stderr=stderr, timed_out=True)
    return CompletedProcess(
        exit_code=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def _decode_timeout_stream(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _install_hidden_tests(hidden: Path, workspace: Path, task_id: str) -> list[str]:
    hidden = hidden.resolve()
    if hidden.is_file():
        destination = workspace / f"test_eval_hidden_{task_id}.py"
        shutil.copyfile(hidden, destination)
        return [destination.name]
    if not hidden.is_dir():
        raise EvalRunnerError(f"hidden tests path does not exist: {hidden}")
    names: list[str] = []
    for path in sorted(hidden.rglob("*.py")):
        relative = path.relative_to(hidden).as_posix().replace("/", "_")
        name = f"test_eval_hidden_{task_id}_{relative}"
        shutil.copyfile(path, workspace / name)
        names.append(name)
    if not names:
        raise EvalRunnerError(f"no Python hidden tests under {hidden}")
    return names


# ---------------------------------------------------------------------------
# Unified diff application (gold patch validation)
# ---------------------------------------------------------------------------

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_gold_patch(workspace: Path, patch_path: Path) -> int:
    """Apply a unified diff to ``workspace`` and return the changed file count."""
    patch_text = read_text(Path(patch_path))
    return apply_unified_diff(Path(workspace), patch_text)


def apply_unified_diff(workspace: Path, patch_text: str) -> int:
    """Apply a git-style unified diff using context-checked hunks."""
    workspace = Path(workspace).resolve()
    lines = patch_text.splitlines()
    index = 0
    changed = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith("--- "):
            index += 1
            continue
        old_name = line[4:].strip()
        index += 1
        if index >= len(lines) or not lines[index].startswith("+++ "):
            raise EvalRunnerError("malformed unified diff: missing +++ header")
        new_name = lines[index][4:].strip()
        index += 1
        hunks: list[tuple[int, int, list[str]]] = []
        while index < len(lines) and lines[index].startswith("@@"):
            match = _HUNK_HEADER.match(lines[index])
            if match is None:
                raise EvalRunnerError(f"malformed hunk header: {lines[index]!r}")
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            index += 1
            body: list[str] = []
            old_left, new_left = old_count, new_count
            while old_left > 0 or new_left > 0:
                if index >= len(lines):
                    raise EvalRunnerError("truncated unified diff hunk")
                hunk_line = lines[index]
                index += 1
                if hunk_line.startswith("\\"):
                    continue
                tag = hunk_line[:1]
                if tag == " ":
                    old_left -= 1
                    new_left -= 1
                elif tag == "-":
                    old_left -= 1
                elif tag == "+":
                    new_left -= 1
                else:
                    raise EvalRunnerError(f"unexpected hunk line: {hunk_line!r}")
                body.append(hunk_line)
            hunks.append((old_start, old_count, body))
        _apply_file_hunks(workspace, old_name, new_name, hunks)
        changed += 1
    if changed == 0:
        raise EvalRunnerError("unified diff changed no files")
    return changed


def _apply_file_hunks(
    workspace: Path,
    old_name: str,
    new_name: str,
    hunks: Sequence[tuple[int, int, list[str]]],
) -> None:
    old_path = _patch_target(workspace, old_name)
    new_path = _patch_target(workspace, new_name)
    if new_path is None:
        if old_path is not None and old_path.is_file():
            old_path.unlink()
        return
    if old_path is None:
        old_lines: list[str] = []
    elif old_path.is_file():
        old_lines = read_text(old_path).splitlines(keepends=True)
    else:
        raise EvalRunnerError(f"patch target is missing: {old_path}")
    output: list[str] = []
    cursor = 0
    for old_start, old_count, body in hunks:
        start = old_start - 1 if old_count > 0 else old_start
        if start < cursor or start > len(old_lines):
            raise EvalRunnerError(f"hunk offset is out of range for {old_path}")
        output.extend(old_lines[cursor:start])
        cursor = start
        for hunk_line in body:
            tag, text = hunk_line[:1], hunk_line[1:]
            if tag in {" ", "-"}:
                if cursor >= len(old_lines) or _strip_eol(old_lines[cursor]) != text:
                    raise EvalRunnerError(f"context mismatch while patching {old_path}")
                if tag == " ":
                    output.append(old_lines[cursor])
                cursor += 1
            else:
                output.append(text + "\n")
    output.extend(old_lines[cursor:])
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_text("".join(output), encoding="utf-8", newline="\n")


def _patch_target(workspace: Path, name: str) -> Path | None:
    if name == "/dev/null":
        return None
    cleaned = name
    if cleaned.startswith(("a/", "b/")):
        cleaned = cleaned[2:]
    target = (workspace / cleaned).resolve()
    if target != workspace and workspace not in target.parents:
        raise EvalRunnerError(f"patch escapes workspace: {name}")
    return target


def _strip_eol(line: str) -> str:
    return line.rstrip("\n").rstrip("\r")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class _RunState:
    eval_run: EvalRunRecord
    results: list[EvalTaskResult] = field(default_factory=list)


class EvalRunner:
    """Run one strategy or a baseline/optimized A/B comparison.

    ``runner_factory`` receives an :class:`EvalTaskRequest` and returns an
    :class:`EvalTaskOutcome`.  It is the integration point for Pkg 2's
    ``AgentRunner``; when omitted the built-in local runtime is used.
    """

    def __init__(
        self,
        config: EvalConfig | None = None,
        *,
        tasks: Sequence[TaskCase] | None = None,
        reports_dir: Path | str = DEFAULT_REPORTS_DIR,
        artifacts_dir: Path | str | None = None,
        trace_store: Any = None,
        runner_factory: RunnerFactory | None = None,
        model: str | None = None,
    ) -> None:
        self.config = config if config is not None else EvalConfig()
        self.cases = list(tasks) if tasks is not None else default_tasks()
        self.reports_dir = Path(reports_dir)
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir else self.reports_dir / "eval_runs"
        )
        self.trace_store = trace_store
        self.runner_factory = runner_factory
        self.model = model or self.config.model
        self._temp_root = self.artifacts_dir / ".tmp"
        self._checkpoint_lock = threading.Lock()

    # -- public API --------------------------------------------------------

    def run(self) -> EvalRunDetail:
        """Evaluate the configured strategy and return the persisted detail."""
        if self.config.mode == "live" and self.runner_factory is None:
            # Fail fast instead of silently recording 30 identical setup errors.
            _build_live_llm(self.model)
        selected = self._selected_tasks()
        eval_run_id = self.config.resume_eval_run_id or str(uuid.uuid4())
        previous = self._load_resume(eval_run_id)
        if previous is not None:
            eval_run = previous.eval_run.model_copy(
                update={
                    "mode": self.config.mode,
                    "model": self.model,
                    "strategy": self.config.strategy,
                }
            )
            results = list(previous.results)
        else:
            eval_run = EvalRunRecord(
                eval_run_id=eval_run_id,
                name=f"{self.config.mode}-{self.config.strategy}",
                mode=self.config.mode,
                model=self.model,
                strategy=self.config.strategy,
            )
            results = []
        recorded = {result.task_id for result in results}
        pending = [case for case in selected if case.task_id not in recorded]
        self._run_tasks(pending, eval_run, results)
        results = self._sort_results(results)
        self._finalize(eval_run, results)
        self._save_checkpoint(eval_run, results)
        if self.trace_store is not None:
            self.trace_store.save_eval_run(eval_run, results)
        return EvalRunDetail(eval_run=eval_run, results=results)

    def run_comparison(
        self, reporter: Any = None, *, generate_report: bool = True
    ) -> EvalComparison:
        """Run baseline then optimized and optionally write MD/HTML reports."""
        baseline = EvalRunner(
            EvalConfig(
                mode=self.config.mode,
                model=self.model,
                strategy="baseline",
                task_ids=list(self.config.task_ids),
                concurrency=self.config.concurrency,
                resume_eval_run_id=self.config.resume_eval_run_id,
            ),
            tasks=self.cases,
            reports_dir=self.reports_dir,
            artifacts_dir=self.artifacts_dir,
            trace_store=self.trace_store,
            runner_factory=self.runner_factory,
            model=self.model,
        ).run()
        candidate = EvalRunner(
            EvalConfig(
                mode=self.config.mode,
                model=self.model,
                strategy="optimized",
                task_ids=list(self.config.task_ids),
                concurrency=self.config.concurrency,
            ),
            tasks=self.cases,
            reports_dir=self.reports_dir,
            artifacts_dir=self.artifacts_dir,
            trace_store=self.trace_store,
            runner_factory=self.runner_factory,
            model=self.model,
        ).run()
        comparison = EvalComparison(baseline=baseline, candidate=candidate)
        if generate_report:
            if reporter is None:
                from mini_agent.eval.reporter import EvalReporter

                reporter = EvalReporter(self.reports_dir)
            reporter.generate(comparison)
            if self.trace_store is not None:
                self.trace_store.save_eval_run(
                    comparison.candidate.eval_run, comparison.candidate.results
                )
        return comparison

    def _selected_tasks(self) -> list[TaskCase]:
        try:
            return select_tasks(self.config.task_ids, self.cases)
        except TaskFixtureError as exc:
            raise EvalRunnerError(str(exc)) from exc

    # -- task execution ----------------------------------------------------

    def _run_tasks(
        self,
        cases: Sequence[TaskCase],
        eval_run: EvalRunRecord,
        results: list[EvalTaskResult],
    ) -> None:
        if not cases:
            return
        if self.config.concurrency <= 1 or len(cases) == 1:
            for case in cases:
                results.append(self._evaluate_task(case, eval_run.eval_run_id))
                self._save_checkpoint(eval_run, self._sort_results(results))
            return
        with ThreadPoolExecutor(max_workers=self.config.concurrency) as executor:
            futures = {
                executor.submit(self._evaluate_task, case, eval_run.eval_run_id): case
                for case in cases
            }
            for future in as_completed(futures):
                results.append(future.result())
                self._save_checkpoint(eval_run, self._sort_results(results))

    def _evaluate_task(self, case: TaskCase, eval_run_id: str) -> EvalTaskResult:
        started = time.perf_counter()
        self._temp_root.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=f"{SUITE_TEMP_PREFIX}{case.task_id}_", dir=self._temp_root
            )
        )
        workspace = temp_dir / "workspace"
        outcome = EvalTaskOutcome()
        grade: GradeOutcome | None = None
        error_summary: str | None = None
        try:
            copy_workspace(case, workspace)
            request = EvalTaskRequest(
                case=case,
                workspace=workspace,
                strategy=self.config.strategy,
                mode=self.config.mode,
                model=self.model,
            )
            factory = self.runner_factory or default_runner
            outcome = factory(request)
            grade = grade_workspace(case, workspace)
        except Exception as exc:  # noqa: BLE001 - record and grade whatever exists
            error_summary = f"{type(exc).__name__}: {exc}"
            if workspace.is_dir():
                try:
                    grade = grade_workspace(case, workspace)
                except Exception as grading_exc:  # noqa: BLE001
                    error_summary += f"; grading failed: {grading_exc}"
        finally:
            _remove_tree(temp_dir)
        duration_ms = (time.perf_counter() - started) * 1000.0
        if grade is None:
            grade = GradeOutcome(
                passed=False,
                tests_passed=0,
                tests_total=0,
                exit_code=None,
                output="",
                duration_ms=0.0,
            )
        if grade.tests_total == 0 and error_summary is None:
            tail = grade.output.splitlines()[-1] if grade.output else "no tests collected"
            error_summary = tail[:500]
        run_id = outcome.run_id
        if (
            run_id is None
            and self.trace_store is not None
            and hasattr(self.trace_store, "create_run")
        ):
            finished_at = datetime.now(UTC)
            record = RunRecord(
                task=f"[{case.task_id}] {case.title}",
                workspace=case.workspace_dir,
                strategy=self.config.strategy,
                model=self.model,
                sandbox_mode=f"eval-{self.config.mode}",
                status="completed" if grade.passed else "failed",
                started_at=finished_at,
                finished_at=finished_at,
                duration_ms=duration_ms,
                total_turns=outcome.turns,
                prompt_tokens=outcome.prompt_tokens,
                completion_tokens=outcome.completion_tokens,
                total_tokens=outcome.total_tokens,
                estimated_cost_usd=outcome.cost_usd,
                final_answer=outcome.final_answer or error_summary or "",
                eval_run_id=eval_run_id,
                eval_task_id=case.task_id,
            )
            run_id = self.trace_store.create_run(record)
            if hasattr(self.trace_store, "append_step"):
                for step in outcome.steps:
                    self.trace_store.append_step(step.model_copy(update={"run_id": run_id}))
            if outcome.diffs and hasattr(self.trace_store, "save_diffs"):
                self.trace_store.save_diffs(
                    run_id,
                    [diff.model_copy(update={"run_id": run_id}) for diff in outcome.diffs],
                )
        return EvalTaskResult(
            eval_run_id=eval_run_id,
            task_id=case.task_id,
            category=case.category,
            difficulty=case.difficulty,
            run_id=run_id,
            passed=grade.passed,
            tests_passed=grade.tests_passed,
            tests_total=grade.tests_total,
            turns=outcome.turns,
            total_tokens=outcome.total_tokens,
            cost_usd=outcome.cost_usd,
            duration_ms=duration_ms,
            error_summary=error_summary or outcome.error_summary,
        )

    # -- persistence -------------------------------------------------------

    def _checkpoint_path(self, eval_run_id: str) -> Path:
        return self.artifacts_dir / eval_run_id / "checkpoint.json"

    def _load_resume(self, eval_run_id: str) -> EvalRunDetail | None:
        checkpoint = self._checkpoint_path(eval_run_id)
        if checkpoint.is_file():
            try:
                payload = json.loads(read_text(checkpoint))
                return EvalRunDetail(
                    eval_run=EvalRunRecord.model_validate(payload["eval_run"]),
                    results=[
                        EvalTaskResult.model_validate(item) for item in payload.get("results", [])
                    ],
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise EvalRunnerError(f"invalid checkpoint {checkpoint}: {exc}") from exc
        if self.trace_store is not None:
            try:
                return self.trace_store.get_eval_detail(eval_run_id)
            except KeyError:
                return None
        return None

    def _save_checkpoint(self, eval_run: EvalRunRecord, results: Sequence[EvalTaskResult]) -> None:
        path = self._checkpoint_path(eval_run.eval_run_id)
        with self._checkpoint_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "eval_run": json.loads(eval_run.model_dump_json()),
                "results": [json.loads(result.model_dump_json()) for result in results],
            }
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
                newline="\n",
            )
            os.replace(temporary, path)

    def _finalize(self, eval_run: EvalRunRecord, results: Sequence[EvalTaskResult]) -> None:
        eval_run.task_count = len(results)
        eval_run.passed_count = sum(1 for result in results if result.passed)
        eval_run.pass_rate = (
            eval_run.passed_count / eval_run.task_count if eval_run.task_count else 0.0
        )
        if results:
            eval_run.avg_tokens = sum(result.total_tokens for result in results) / len(results)
            eval_run.avg_cost_usd = sum(result.cost_usd for result in results) / len(results)
            durations = [result.duration_ms for result in results]
            eval_run.avg_latency_ms = sum(durations) / len(durations)
            eval_run.p50_latency_ms = percentile(durations, 50)
            eval_run.p95_latency_ms = percentile(durations, 95)
        else:
            eval_run.avg_tokens = 0.0
            eval_run.avg_cost_usd = 0.0
            eval_run.avg_latency_ms = 0.0
            eval_run.p50_latency_ms = 0.0
            eval_run.p95_latency_ms = 0.0
        eval_run.finished_at = datetime.now(UTC)

    def _sort_results(self, results: Sequence[EvalTaskResult]) -> list[EvalTaskResult]:
        order = {case.task_id: index for index, case in enumerate(self.cases)}
        return sorted(results, key=lambda result: order.get(result.task_id, len(order)))


def percentile(values: Sequence[float], percent: float) -> float:
    """Linear-interpolated percentile used for p50/p95 latency metrics."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (percent / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _remove_tree(path: Path) -> None:
    if not path.exists():
        return

    def _force_writable(function: Callable[..., Any], target: str, *_args: Any) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            function(target)
        except OSError:
            pass

    rmtree_kw: dict[str, Any] = (
        {"onexc": _force_writable}
        if sys.version_info >= (3, 12)
        else {"onerror": _force_writable}
    )
    for _attempt in range(3):
        try:
            shutil.rmtree(path, **rmtree_kw)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.05)
    shutil.rmtree(path, ignore_errors=True)


__all__ = [
    "BaselineContextStrategy",
    "ContextBundle",
    "EvalRunner",
    "EvalRunnerError",
    "EvalTaskOutcome",
    "EvalTaskRequest",
    "GradeOutcome",
    "LocalAgentRuntime",
    "LocalToolExecutor",
    "OptimizedContextStrategy",
    "RunnerFactory",
    "TOOL_SCHEMAS",
    "apply_gold_patch",
    "apply_unified_diff",
    "build_context_strategy",
    "copy_workspace",
    "default_runner",
    "grade_workspace",
    "parse_pytest_counts",
    "percentile",
]
