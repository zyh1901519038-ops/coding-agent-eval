"""Common tool discovery and invocation interface for built-ins and MCP tools."""

from typing import Any, Protocol, runtime_checkable

from mini_agent.schemas import ToolResult, ToolSpec


class ToolError(RuntimeError):
    """A tool rejected a request. Its message can be returned to the model."""


@runtime_checkable
class ToolProvider(Protocol):
    """Registry boundary used by the runner and evaluation clients."""

    def list_specs(self) -> list[ToolSpec]:
        """List available tools with their source and read-only metadata."""
        ...

    def openai_schemas(self) -> list[dict[str, Any]]:
        """Return function schemas suitable for the LLM chat tools parameter."""
        ...

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Dispatch parsed arguments. Unknown names or invalid arguments may raise ToolError."""
        ...
