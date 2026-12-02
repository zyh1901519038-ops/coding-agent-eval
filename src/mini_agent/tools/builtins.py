"""Workspace tools and the synchronous registry shared with MCP providers."""

import contextlib
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, TypeAdapter, validate_call

from mini_agent.sandbox import NativeSandbox, SandboxBackend, SandboxError
from mini_agent.sandbox.native import split_command

from .base import ToolError, ToolResult, ToolSpec
from .diff_manager import DiffManager, workspace_files, workspace_path

Handler = Callable[..., str | ToolResult]


def truncate(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return f"{text[:head]}\n...[已截断 {len(text) - limit} 字符]...\n{text[-(limit - head) :]}"


class ToolRegistry:
    def __init__(
        self,
        workspace_root: Path,
        sandbox: SandboxBackend | None = None,
        diff_manager: DiffManager | None = None,
    ):
        self.root = Path(workspace_root).resolve(strict=True)
        self.sandbox = sandbox if sandbox is not None else NativeSandbox(workspace_root=self.root)
        self.diff_manager = diff_manager or DiffManager(self.root)
        if self.diff_manager.root != self.root:
            raise ValueError("diff manager belongs to a different workspace")
        self._tools: dict[str, tuple[ToolSpec, Handler]] = {}
        self._lock = threading.RLock()
        for handler, read_only in (
            (self.list_files, True),
            (self.read_file, True),
            (self.write_file, False),
            (self.replace_in_file, False),
            (self.search_code, True),
            (self.run_command, False),
            (self.git_diff, True),
            (self.rollback_file, False),
        ):
            # Derive input schema and runtime validation from the same signature.
            schema = TypeAdapter(handler).json_schema()
            schema["additionalProperties"] = False
            spec = ToolSpec(
                name=handler.__name__,
                description=handler.__doc__,
                input_schema=schema,
                read_only=read_only,
            )
            self.register(spec, validate_call(config=ConfigDict(strict=True))(handler))

    def register(self, spec: ToolSpec, handler: Handler) -> None:
        with self._lock:
            if spec.name in self._tools:
                raise ToolError(f"duplicate tool: {spec.name}")
            self._tools[spec.name] = (spec, handler)

    def unregister(self, name: str) -> None:
        with self._lock:
            self._tools.pop(name, None)

    def list_specs(self) -> list[ToolSpec]:
        with self._lock:
            return [spec for spec, _ in self._tools.values()]

    def get_spec(self, name: str) -> ToolSpec | None:
        with self._lock:
            entry = self._tools.get(name)
            return entry[0] if entry is not None else None

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.input_schema,
                },
            }
            for spec in self.list_specs()
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            with self._lock:
                if name not in self._tools:
                    raise ToolError(f"未知工具: {name}")
                spec, handler = self._tools[name]
            if not isinstance(arguments, dict):
                raise ToolError("tool arguments must be an object")
            # MCP tools without a read-only hint may also change the worktree.
            track = not spec.read_only and spec.source.startswith("mcp:")
            with self.diff_manager.track_command() if track else contextlib.nullcontext():
                result = handler(**arguments)
            if isinstance(result, ToolResult):
                return result.model_copy(update={"content": truncate(result.content)})
            return ToolResult(ok=True, content=truncate(result))
        except (ToolError, SandboxError, ValueError, OSError, TypeError, re.error) as exc:
            error = truncate(str(exc))
            return ToolResult(ok=False, content=error, error=error)

    def list_files(self, dir: str = ".") -> str:
        """List workspace files recursively with their sizes."""
        directory = workspace_path(self.root, dir)
        if not directory.is_dir():
            raise ToolError(f"expected a directory: {dir}")
        return (
            "\n".join(
                f"{p.relative_to(self.root).as_posix()}\t{p.stat().st_size}B"
                for p in workspace_files(directory)
            )
            or "(空目录)"
        )

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        """Read numbered lines of a UTF-8 file, from start through end (inclusive)."""
        target = workspace_path(self.root, path)
        if not target.is_file():
            raise ToolError(f"文件不存在或不是普通文件: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            if start != 1 or (end is not None and end < 1):
                raise ToolError("invalid line range")
            return "(空文件，共 0 行)"
        stop = len(lines) if end is None else min(end, len(lines))
        if start < 1 or start > len(lines) or (end is not None and end < start):
            raise ToolError("invalid line range")
        rows = [f"{i:>5}| {lines[i - 1]}" for i in range(start, stop + 1)]
        return f"(共 {len(lines)} 行，显示 {start}-{stop})\n" + "\n".join(rows)

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a UTF-8 workspace file, saving its original bytes."""
        self.diff_manager.write(path, content.encode("utf-8"))
        return f"已写入 {path}"

    def replace_in_file(self, path: str, old: str, new: str) -> str:
        """Replace exactly one literal match in a UTF-8 workspace file."""
        self.diff_manager.replace(path, old, new)
        return f"已修改 {path}（替换 1 处）"

    def search_code(self, pattern: str, glob: str = "*") -> str:
        """Find regex matches in files matching a workspace glob; report path and line."""
        regex = re.compile(pattern)
        if not glob or Path(glob).anchor or ".." in Path(glob).parts:
            raise ToolError("invalid workspace glob")
        patterns = [glob]
        if glob.startswith("**/"):
            patterns.append(glob[3:])
        if "/**/" in glob:
            patterns.append(glob.replace("/**/", "/"))
        hits = []
        for file in workspace_files(self.root):
            rel = file.relative_to(self.root)
            if not any(rel.match(pat) for pat in patterns):
                continue
            try:
                lines = file.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            hits.extend(
                f"{rel.as_posix()}:{i}: {line.strip()[:160]}"
                for i, line in enumerate(lines, 1)
                if regex.search(line)
            )
        return "\n".join(hits) or "(无匹配)"

    def run_command(
        self,
        command: str | list[str] | None = None,
        timeout_s: int = 20,
        cmd: str | None = None,
        argv: list[str] | None = None,
    ) -> ToolResult:
        """Run a sandboxed workspace command as text or an argument vector."""
        provided = [arg for arg in (command, cmd, argv) if arg is not None]
        if len(provided) != 1:
            raise ToolError("provide one command string or argument vector")
        args = split_command(provided[0]) if isinstance(provided[0], str) else provided[0]
        with self.diff_manager.track_command():
            result = self.sandbox.exec(args, cwd=self.root, timeout_s=timeout_s)
        diagnostic = "command timed out" if result.timed_out else f"exit={result.exit_code}"
        output = f"[{diagnostic}]\n{result.stdout}"
        if result.stderr:
            output += "\n[stderr]\n" + result.stderr
        ok = not result.timed_out and result.exit_code == 0
        return ToolResult(ok=ok, content=output, error=None if ok else diagnostic)

    def git_diff(self, path: str | None = None) -> str:
        """Show this run's unified diffs, optionally for one workspace path."""
        name = workspace_path(self.root, path).relative_to(self.root).as_posix() if path else None
        return (
            "\n".join(
                d.unified_diff
                for d in self.diff_manager.get_diffs()
                if name is None or d.file_path == name
            )
            or "(无改动)"
        )

    def rollback_file(self, path: str) -> str:
        """Restore one changed file or remove a file created by this run."""
        self.diff_manager.rollback_file(path)
        return f"已回滚 {path}"
