"""Interface for context construction under a token budget."""

from typing import Any, Protocol, runtime_checkable

from mini_agent.schemas import ContextMetrics, StrategyName, WorkingMemory


@runtime_checkable
class ContextStrategy(Protocol):
    """Context builder preserving each assistant tool call with all of its replies."""

    name: StrategyName

    def build(
        self, messages: list[dict[str, Any]], memory: WorkingMemory, token_budget: int
    ) -> tuple[list[dict[str, Any]], ContextMetrics]:
        """Return messages to send and compaction metrics, preserving the supplied history."""
        ...
