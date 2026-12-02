"""Scripted offline LLM client for unit tests and local demos."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from typing import Any

from mini_agent.llm.base import LLMResponse
from mini_agent.schemas import TokenUsage, ToolCallRecord
from mini_agent.trace.pricing import estimate_cost_usd, estimate_tokens

ScriptHandler = Callable[
    [list[dict[str, Any]], list[dict[str, Any]] | None],
    LLMResponse | dict[str, Any],
]
ScriptStep = LLMResponse | dict[str, Any] | ScriptHandler


def _estimate_messages_prompt_tokens(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> int:
    total = 0
    for msg in messages:
        total += 4
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif content is not None:
            total += estimate_tokens(json.dumps(content, ensure_ascii=False, sort_keys=True))
        if msg.get("tool_calls"):
            total += estimate_tokens(
                json.dumps(msg["tool_calls"], ensure_ascii=False, sort_keys=True)
            )
    if tools:
        total += estimate_tokens(json.dumps(tools, ensure_ascii=False, sort_keys=True))
    return total


def _estimate_response_completion_tokens(content: str, tool_calls: list[ToolCallRecord]) -> int:
    total = estimate_tokens(content)
    for tc in tool_calls:
        total += estimate_tokens(tc.name)
        total += estimate_tokens(json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True))
    return total


def _safe_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    try:
        return estimate_cost_usd(model, prompt_tokens, completion_tokens)
    except KeyError:
        return 0.0


class ScriptedMockLLM:
    """Deterministic scripted LLM implementing LLMClient for tests and offline demos."""

    def __init__(
        self,
        script: Sequence[ScriptStep],
        *,
        model: str = "mock",
        default_final: str = "（mock 脚本已执行完毕）",
    ) -> None:
        self._script: list[ScriptStep] = list(script)
        self.model = model
        self.default_final = default_final
        self.calls_made: int = 0
        self.seen_messages: list[list[dict[str, Any]]] = []
        self.seen_tools: list[list[dict[str, Any]] | None] = []

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        self.seen_messages.append(copy.deepcopy(messages))
        self.seen_tools.append(copy.deepcopy(tools))

        idx = self.calls_made
        self.calls_made += 1

        if idx >= len(self._script):
            return self._finalize_usage(
                LLMResponse(content=self.default_final, tool_calls=[]),
                messages,
                tools,
            )

        step = self._script[idx]
        if callable(step):
            step = step(messages, tools)

        if isinstance(step, LLMResponse):
            if step.usage == TokenUsage():
                return self._finalize_usage(step, messages, tools)
            return step

        if isinstance(step, dict):
            return self._from_dict(step, messages, tools, idx + 1)

        raise TypeError(f"Unsupported mock script step type: {type(step).__name__}")

    def _from_dict(
        self,
        step: dict[str, Any],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_num: int,
    ) -> LLMResponse:
        if "final" in step:
            content = str(step["final"])
            tool_calls: list[ToolCallRecord] = []
        else:
            content = str(step.get("content", step.get("think", "")))
            tool_calls = []
            if "tool_calls" in step:
                for offset, raw in enumerate(step["tool_calls"], start=1):
                    if isinstance(raw, ToolCallRecord):
                        tool_calls.append(raw)
                    else:
                        tool_calls.append(
                            ToolCallRecord(
                                id=str(raw.get("id") or f"call_{call_num}_{offset}"),
                                name=str(raw["name"]),
                                arguments=dict(raw.get("arguments", raw.get("args", {}))),
                            )
                        )
            elif "tool" in step:
                tool_calls.append(
                    ToolCallRecord(
                        id=str(step.get("id") or f"call_{call_num}"),
                        name=str(step["tool"]),
                        arguments=dict(step.get("arguments", step.get("args", {}))),
                    )
                )

        if "usage" in step:
            raw_usage = step["usage"]
            usage = (
                raw_usage
                if isinstance(raw_usage, TokenUsage)
                else TokenUsage.model_validate(raw_usage)
            )
            return LLMResponse(content=content, tool_calls=tool_calls, usage=usage)

        return self._finalize_usage(
            LLMResponse(content=content, tool_calls=tool_calls),
            messages,
            tools,
        )

    def _finalize_usage(
        self,
        response: LLMResponse,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        prompt_tokens = _estimate_messages_prompt_tokens(messages, tools)
        completion_tokens = _estimate_response_completion_tokens(
            response.content, response.tool_calls
        )
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=0,
            estimated_cost_usd=_safe_cost(self.model, prompt_tokens, completion_tokens),
        )
        return response.model_copy(update={"usage": usage})
