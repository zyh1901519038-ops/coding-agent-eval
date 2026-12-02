"""Interface for native and container-based command execution."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from mini_agent.schemas import ExecResult, SandboxPolicy

__all__ = ["ExecResult", "SandboxBackend", "SandboxError", "SandboxPolicy"]


class SandboxError(RuntimeError):
    """A policy denial or backend failure prevented command execution."""


@runtime_checkable
class SandboxBackend(Protocol):
    """Workspace-bound executor identified in traces by its backend name."""

    name: str

    def exec(
        self,
        argv: list[str],
        cwd: Path,
        timeout_s: int = 20,
        env_extra: dict[str, str] | None = None,
        allow_network: bool = False,
    ) -> ExecResult:
        """Run an argument vector under policy. Report exits and timeouts in the result."""
        ...
