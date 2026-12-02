"""Synchronous stdio client and run-scoped MCP tool registration."""

import atexit
import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

from mini_agent.sandbox.native import ProcessTree
from mini_agent.tools import ToolRegistry, ToolResult, ToolSpec

from .protocol import MAX_FRAME, VERSION, MCPError, decode_message, encode_message, error_response


class StdioMCPClient:
    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 10,
    ):
        if timeout_s <= 0:
            raise ValueError("MCP timeout must be positive")
        self.argv = [sys.executable if command in {"python", "python3"} else command, *(args or [])]
        self.cwd, self.timeout_s = cwd, timeout_s
        self.env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "SystemRoot",
                "COMSPEC",
                "TEMP",
                "TMP",
                "TMPDIR",
                "HOME",
                "USERPROFILE",
            )
            if k in os.environ
        }
        self.env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1")
        self.env.update(env or {})
        self.tree: ProcessTree | None = None
        self._lock = threading.RLock()
        self._next_id = 0

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    def start(self):
        with self._lock:
            if self.tree:
                return self
            self.tree = ProcessTree(
                self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            atexit.register(self.close)
            try:
                info = self._request(
                    "initialize",
                    {
                        "protocolVersion": VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "mini-agent", "version": "1.0"},
                    },
                )
                capabilities = info.get("capabilities")
                if (
                    info.get("protocolVersion") != VERSION
                    or not isinstance(capabilities, dict)
                    or "tools" not in capabilities
                ):
                    raise MCPError("incompatible MCP version or missing tools capability")
                self._exchange({"jsonrpc": "2.0", "method": "notifications/initialized"})
            except BaseException:
                self.close()
                raise
        return self

    def close(self, *, force: bool = False):
        with self._lock:
            if self.tree:
                tree, self.tree = self.tree, None
                # Closing stdin signals normal shutdown. On timeout a writer may
                # hold the pipe lock, so terminate the process tree first.
                if not force:
                    with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
                        tree.process.stdin.close()
                        tree.process.wait(timeout=min(self.timeout_s, 1))
                tree.close()
                with contextlib.suppress(OSError, ValueError):
                    tree.process.stdin.close()
                with contextlib.suppress(OSError, ValueError):
                    tree.process.stdout.close()
                atexit.unregister(self.close)

    def _exchange(self, message: dict) -> dict | None:
        # One in-flight exchange under _lock. Bound both pipe writes and reads;
        # a wedged server may stop consuming stdin before we finish a frame.
        if self.tree is None:
            raise MCPError("MCP client is closed")
        proc = self.tree.process
        outcome, errors = [], []
        frame = encode_message(message)

        def write(data):
            proc.stdin.write(data)
            proc.stdin.flush()

        def communicate():
            try:
                write(frame)
                if "id" not in message:
                    return
                while True:
                    line = proc.stdout.readline(MAX_FRAME + 1)
                    if not line:
                        raise MCPError("MCP server closed stdout")
                    reply = decode_message(line)
                    if "method" in reply:
                        if "id" in reply:
                            answer = {"jsonrpc": "2.0", "id": reply["id"], "result": {}}
                            if reply["method"] != "ping":
                                answer = error_response(
                                    reply["id"], MCPError("unknown method", -32601)
                                )
                            write(encode_message(answer))
                        continue
                    if reply["id"] != message["id"]:
                        raise MCPError("unexpected response id")
                    outcome.append(reply)
                    return
            except (OSError, ValueError, RuntimeError, MCPError) as exc:
                errors.append(exc)

        worker = threading.Thread(target=communicate, daemon=True)
        worker.start()
        worker.join(self.timeout_s)
        if worker.is_alive():
            if self.tree is not None:
                self.tree.close()
            worker.join(timeout=2)
            self.close(force=True)
            raise MCPError("MCP exchange timed out")
        if errors:
            self.close(force=True)
            raise MCPError(str(errors[0])) from errors[0]
        return outcome[0] if outcome else None

    def _request(self, method: str, params: dict) -> dict:
        with self._lock:
            self._next_id += 1
            reply = self._exchange(
                {
                    "jsonrpc": "2.0",
                    "id": self._next_id,
                    "method": method,
                    "params": params,
                }
            )
            if "error" in reply:
                raise MCPError(reply["error"]["message"], reply["error"]["code"])
            if not isinstance(reply["result"], dict):
                raise MCPError("expected an MCP result object")
            return reply["result"]

    def list_tools(self) -> list[dict]:
        params, tools, cursors = {}, [], set()
        deadline = time.monotonic() + self.timeout_s
        while True:
            if time.monotonic() >= deadline:
                self.close(force=True)
                raise MCPError("tools/list pagination timed out")
            page = self._request("tools/list", params)
            if not isinstance(page.get("tools"), list):
                raise MCPError("invalid tools/list response")
            tools.extend(page["tools"])
            cursor = page.get("nextCursor")
            if cursor is None:
                return tools
            if not isinstance(cursor, str) or cursor in cursors:
                raise MCPError("invalid tools/list cursor")
            cursors.add(cursor)
            params = {"cursor": cursor}

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self._request("tools/call", {"name": name, "arguments": arguments})


def _bridge(client: StdioMCPClient, tool: str, /, **arguments) -> ToolResult:
    result = client.call_tool(tool, arguments)
    content = result.get("content")
    if not isinstance(content, list) or not all(isinstance(item, dict) for item in content):
        raise MCPError("invalid tools/call content")
    text = "\n".join(
        item["text"]
        if item.get("type") == "text" and isinstance(item.get("text"), str)
        else json.dumps(item, ensure_ascii=False)
        for item in content
    )
    failed = result.get("isError", False)
    return ToolResult(ok=not failed, content=text, error=text if failed else None)


class MCPManager:
    """Own trusted server processes and remove their registrations on close."""

    def __init__(self, registry: ToolRegistry, *, timeout_s: float = 10):
        self.registry = registry
        self.timeout_s = timeout_s
        self._servers: dict[str, tuple[StdioMCPClient, list[str]]] = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def add_server(self, name: str, client: StdioMCPClient) -> None:
        if not re.fullmatch(r"[\w-]+", name, re.ASCII) or name in self._servers:
            raise MCPError(f"invalid or duplicate MCP server: {name}")
        names = []
        try:
            client.start()
            for tool in client.list_tools():
                if (
                    not isinstance(tool, dict)
                    or not isinstance(tool.get("name"), str)
                    or not isinstance(tool.get("inputSchema"), dict)
                ):
                    raise MCPError("invalid MCP tool descriptor")
                remote = tool["name"]
                qualified = f"mcp__{name}__{remote}"
                annotations = tool.get("annotations")
                spec = ToolSpec(
                    name=qualified,
                    description=tool.get("description", remote),
                    input_schema=tool["inputSchema"],
                    source=f"mcp:{name}",
                    read_only=isinstance(annotations, dict)
                    and annotations.get("readOnlyHint") is True,
                )

                self.registry.register(spec, partial(_bridge, client, remote))
                names.append(qualified)
        except BaseException:
            for registered in names:
                self.registry.unregister(registered)
            client.close()
            raise
        self._servers[name] = (client, names)

    def add_builtin(self, name: str = "ast") -> None:
        self.add_server(
            name,
            StdioMCPClient(
                sys.executable,
                [
                    "-I",
                    "-m",
                    "mini_agent.mcp.builtin_server",
                    "--workspace",
                    str(self.registry.root),
                ],
                timeout_s=self.timeout_s,
            ),
        )

    def load_config(self, path: Path = Path("mcp_servers.json")) -> None:
        path = Path(path).resolve(strict=True)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("mcpServers"), dict):
            raise MCPError("mcpServers must be an object")
        servers = payload["mcpServers"]
        added = []
        try:
            for name, config in servers.items():
                if not isinstance(config, dict):
                    raise MCPError(f"invalid config for MCP server {name}")
                command = config.get("command")
                args = config.get("args", [])
                env = config.get("env")
                cwd = config.get("cwd", ".")
                if (
                    not isinstance(command, str)
                    or not isinstance(args, list)
                    or not all(isinstance(arg, str) for arg in args)
                    or not isinstance(cwd, str)
                    or (
                        env is not None
                        and (
                            not isinstance(env, dict)
                            or not all(
                                isinstance(k, str) and isinstance(v, str) for k, v in env.items()
                            )
                        )
                    )
                ):
                    raise MCPError(f"invalid command for MCP server {name}")
                self.add_server(
                    name,
                    StdioMCPClient(
                        command,
                        args,
                        cwd=path.parent / cwd,
                        env=env,
                        timeout_s=config.get("timeout_s", self.timeout_s),
                    ),
                )
                added.append(name)
        except BaseException:
            for name in added:
                self._remove(name)
            raise

    def _remove(self, name: str) -> None:
        client, names = self._servers.pop(name)
        for registered in names:
            self.registry.unregister(registered)
        client.close()

    def close(self) -> None:
        for name in list(self._servers):
            self._remove(name)
