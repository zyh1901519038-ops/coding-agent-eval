"""Context-aware deterministic LLM used by ``--mode mock`` evaluations.

The mock solver is intentionally not a hard-coded tool transcript.  On every
``chat`` call it inspects the *compacted context it actually received*: which
files it can still see evidence of having read, which clues survived truncation
or observation folding, and whether its edits and test runs are visible.  A
``baseline`` window that silently drops an early observation really does force
the solver to re-read the file (or run out of turns), while an ``optimized``
context that folds observations into one-line summaries keeps the clue and lets
the solver patch on the first attempt.

Everything here is deterministic and offline; reports label this mode as
``Offline Deterministic Simulation`` so mock numbers are never presented as
live model results.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mini_agent.eval.tasks import TaskCase
from mini_agent.llm.base import LLMResponse
from mini_agent.schemas import TokenUsage, ToolCallRecord
from mini_agent.trace.pricing import estimate_cost_usd, estimate_tokens

OFFLINE_SIMULATION_NOTE = "Offline Deterministic Simulation"
OFFLINE_SIMULATION_DETAIL = (
    "Mock LLM driving the real local agent loop, tool executor and hidden tests; "
    "context loss and re-reads are simulated deterministically from the context "
    "actually sent to chat(). No API calls are made."
)

_READ_MARKER = re.compile(r"^\[read_file\]\s+(\S+)", re.MULTILINE)
_WRITE_MARKER = re.compile(r"^\[write_file\]\s+(\S+)", re.MULTILINE)


@dataclass(frozen=True)
class SimulationPlan:
    """Deterministic exploration and repair script derived from one fixture."""

    task_id: str
    prompt: str
    probe_files: tuple[str, ...]
    clue_files: tuple[str, ...]
    clue_tokens: tuple[str, ...]
    solution_files: Mapping[str, str]
    run_tests: bool = False
    max_turns: int = 12
    token_budget: int = 6000

    @classmethod
    def from_task(cls, task: TaskCase) -> SimulationPlan:
        """Build the plan from a loaded fixture."""
        return cls(
            task_id=task.task_id,
            prompt=task.prompt,
            probe_files=task.probe_files,
            clue_files=task.clue_files,
            clue_tokens=task.clue_tokens,
            solution_files=dict(task.solution_files),
            run_tests=task.run_tests,
            max_turns=task.max_turns,
            token_budget=task.token_budget,
        )


class EvalMockLLM:
    """Offline ``LLMClient`` whose next action depends on the visible context.

    The client is stateless with respect to the workspace: it only returns tool
    calls, which the local runtime executes.  Its only internal state is a call
    counter and a bounded re-read counter so the simulation cannot spin forever
    inside a single task.
    """

    def __init__(self, plan: SimulationPlan, *, model: str = "mock") -> None:
        self.plan = plan
        self.model = model
        self._call_index = 0
        self._rereads = 0

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        """Return the next deterministic assistant turn for the current context."""
        context = context_text(messages)
        available = _available_tools(tools)
        missing_probes = [
            path for path in self.plan.probe_files if path not in visible_reads(context)
        ]
        if missing_probes:
            return self._tool_call(
                context,
                "read_file",
                {"path": missing_probes[0]},
                f"Reading {missing_probes[0]} to locate the defect.",
                available,
            )

        missing_clues = [token for token in self.plan.clue_tokens if token not in context]
        if missing_clues:
            if self._rereads >= max(2, len(self.plan.clue_files) * 2):
                return self._final(
                    context,
                    "The earlier observations were dropped from the working set, so the "
                    "required context could not be reconstructed within the turn budget.",
                )
            clue_file = self.plan.clue_files[self._rereads % len(self.plan.clue_files)]
            self._rereads += 1
            return self._tool_call(
                context,
                "read_file",
                {"path": clue_file},
                f"Re-reading {clue_file}; the clue was lost from the compacted context.",
                available,
            )

        written = visible_writes(context)
        pending = [path for path in self.plan.solution_files if path not in written]
        if pending:
            calls = [
                self._make_call(
                    "write_file",
                    {"path": path, "content": self.plan.solution_files[path]},
                )
                for path in pending
            ]
            return LLMResponse(
                content=f"Applying the reference fix to {', '.join(pending)}.",
                tool_calls=calls,
                usage=self._usage(context, "Applying the reference fix.", calls),
            )

        if self.plan.run_tests and "[run_tests]" not in context:
            return self._tool_call(
                context,
                "run_tests",
                {},
                "Running the workspace test command to verify the repair.",
                available,
            )

        return self._final(
            context,
            f"Repair for {self.plan.task_id} applied and verified with the available tools.",
        )

    def _tool_call(
        self,
        context: str,
        name: str,
        arguments: dict[str, Any],
        content: str,
        available: set[str],
    ) -> LLMResponse:
        if available and name not in available:
            return self._final(context, f"Tool {name!r} is not available in this run.")
        call = self._make_call(name, arguments)
        return LLMResponse(
            content=content,
            tool_calls=[call],
            usage=self._usage(context, content, [call]),
        )

    def _final(self, context: str, content: str) -> LLMResponse:
        return LLMResponse(content=content, usage=self._usage(context, content, []))

    def _make_call(self, name: str, arguments: dict[str, Any]) -> ToolCallRecord:
        self._call_index += 1
        return ToolCallRecord(
            id=f"call-{self.plan.task_id}-{self._call_index:03d}",
            name=name,
            arguments=arguments,
        )

    def _usage(
        self, context: str, content: str, calls: list[ToolCallRecord]
    ) -> TokenUsage:
        prompt_tokens = estimate_tokens(context)
        completion_tokens = estimate_tokens(content) + sum(
            estimate_tokens(json.dumps(call.arguments, ensure_ascii=False)) for call in calls
        )
        try:
            cost = estimate_cost_usd(self.model, prompt_tokens, completion_tokens)
        except KeyError:
            cost = 0.0
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost,
        )


def make_mock_llm(task: TaskCase) -> EvalMockLLM:
    """Create a fresh context-aware mock client for one benchmark fixture."""
    return EvalMockLLM(SimulationPlan.from_task(task))


def context_text(messages: list[dict[str, Any]]) -> str:
    """Flatten the compacted messages exactly as the solver sees them."""
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict):
                    parts.append(str(function.get("name", "")))
                    parts.append(str(function.get("arguments", "")))
    return "\n".join(parts)


def visible_reads(context: str) -> set[str]:
    """Return files whose read result is still visible in the compacted context."""
    return set(_READ_MARKER.findall(context))


def visible_writes(context: str) -> set[str]:
    """Return files whose write result is still visible in the compacted context."""
    return set(_WRITE_MARKER.findall(context))


def _available_tools(tools: list[dict[str, Any]] | None) -> set[str]:
    if not tools:
        return set()
    names: set[str] = set()
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            names.add(function["name"])
    return names


__all__ = [
    "EvalMockLLM",
    "OFFLINE_SIMULATION_DETAIL",
    "OFFLINE_SIMULATION_NOTE",
    "SimulationPlan",
    "context_text",
    "make_mock_llm",
    "visible_reads",
    "visible_writes",
]
