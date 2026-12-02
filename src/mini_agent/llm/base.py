"""Synchronous interface shared by live, scripted and evaluation LLM clients."""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from mini_agent.schemas import TokenUsage, ToolCallRecord


class LLMError(RuntimeError):
    """The model request failed or its response could not be decoded."""


class LLMResponse(BaseModel):
    """Normalized assistant text, ordered tool requests and usage for one call."""

    model_config = ConfigDict(extra="forbid")

    content: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)


@runtime_checkable
class LLMClient(Protocol):
    """Synchronous OpenAI-compatible chat boundary."""

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        """Return one assistant turn, or raise LLMError on terminal request failure."""
        ...
