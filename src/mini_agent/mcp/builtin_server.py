"""Run with python -m mini_agent.mcp.builtin_server --workspace DIR."""

import argparse
import ast
import json
import re
import sys
import tokenize
from pathlib import Path

from mini_agent.tools.base import ToolError
from mini_agent.tools.diff_manager import workspace_files, workspace_path

from .protocol import MAX_FRAME, VERSION, MCPError, decode_message, encode_message, error_response

DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _parse(path: Path) -> ast.Module:
    with tokenize.open(path) as source:
        return ast.parse(source.read(), filename=str(path))


def ast_outline(root: Path, path: str) -> list[dict]:
    tree = _parse(workspace_path(root, path))
    symbols = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            scope = prefix
            if isinstance(child, DEFINITIONS):
                name = child.name
                scope = f"{prefix}.{name}" if prefix else name
                if isinstance(child, ast.ClassDef):
                    bases = ", ".join(ast.unparse(b) for b in [*child.bases, *child.keywords])
                    signature = f"class {name}" + (f"({bases})" if bases else "")
                    kind = "class"
                else:
                    kind = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    signature = f"{kind} {name}({ast.unparse(child.args)})"
                    if child.returns:
                        signature += " -> " + ast.unparse(child.returns)
                doc = (ast.get_docstring(child) or "").splitlines()
                symbols.append(
                    {
                        "name": name,
                        "qualified_name": scope,
                        "kind": kind,
                        "signature": signature,
                        "start_line": child.lineno,
                        "end_line": child.end_lineno,
                        "doc": doc[0] if doc else "",
                    }
                )
            visit(child, scope)

    visit(tree, "")
    return symbols


def find_references(root: Path, symbol: str) -> list[dict]:
    if not symbol.isidentifier():
        raise ToolError("expected a Python identifier")
    matches = []
    for path in workspace_files(root):
        if path.suffix != ".py":
            continue
        try:
            nodes = list(ast.walk(_parse(path)))
        except (OSError, UnicodeError, SyntaxError):
            continue
        calls = {node.func for node in nodes if isinstance(node, ast.Call)}
        for node in nodes:
            if isinstance(node, DEFINITIONS) and node.name == symbol:
                kind = "definition"
            elif (isinstance(node, ast.Name) and node.id == symbol) or (
                isinstance(node, ast.Attribute) and node.attr == symbol
            ):
                kind = "call" if node in calls else "reference"
            elif isinstance(node, ast.alias) and (
                symbol in (node.name, node.asname) or node.name.endswith(f".{symbol}")
            ):
                kind = "import"
            else:
                continue
            matches.append(
                {
                    "file": path.relative_to(root).as_posix(),
                    "line": node.lineno,
                    "column": node.col_offset,
                    "kind": kind,
                }
            )
    return sorted(matches, key=lambda hit: (hit["file"], hit["line"], hit["column"]))


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SECTION = re.compile(r"^={3,}.*={3,}$")
_HEADING = re.compile(r"^_{2,}\s+(.+?)\s+_{2,}$")
_LOCATION = re.compile(r"^(.+?\.py):(\d+):\s*(.*)$")
_SUMMARY = re.compile(r"^(?:FAILED|ERROR)\s+(.+?)(?:\s+-\s+(.*))?$")


def parse_pytest_output(raw: str) -> list[dict]:
    """Join detailed pytest tracebacks to their concise node-ID summaries."""
    details: list[tuple[dict, list[str]]] = []
    summaries: list[tuple[str, str]] = []
    current: dict | None = None
    current_files: list[str] = []
    for line in _ANSI.sub("", raw).splitlines():
        if _SECTION.match(line):
            current = None
            current_files = []
        elif match := _HEADING.match(line):
            name = re.sub(r"^(?:ERROR at (?:setup|teardown) of |ERROR collecting )", "", match[1])
            current = {"test_name": name, "file": "", "line": None, "exception": "", "message": ""}
            current_files = []
            details.append((current, current_files))
        elif match := _SUMMARY.match(line):
            summaries.append((match[1], match[2] or ""))
        elif current is not None:
            if match := _LOCATION.match(line):
                current["file"], current["line"] = match[1], int(match[2])
                current_files.append(match[1])
                if match[3].isidentifier():
                    current["exception"] = match[3]
            elif line.startswith("E "):
                error = line[1:].strip()
                kind, sep, message = error.partition(":")
                if sep and kind.isidentifier():
                    current.update(exception=kind, message=message.strip())
                elif not current["message"]:
                    current["message"] = error
    results = []
    for nodeid, error in summaries:
        file, _, test = nodeid.partition("::")
        name = test.replace("::", ".") or file
        entry = next(
            (
                item
                for item in details
                if item[0]["test_name"] == name
                and (not item[1] or any(f.replace("\\", "/").endswith(file) for f in item[1]))
            ),
            None,
        )
        if entry is None:
            entry = next((item for item in details if item[0]["test_name"] == name), None)
        if entry is None:
            hit = {"test_name": name, "file": file, "line": None, "exception": "", "message": ""}
        else:
            details.remove(entry)
            hit = entry[0]
        hit["test_name"] = nodeid
        hit["file"] = hit["file"] or file
        kind, sep, message = error.partition(":")
        if sep and kind.isidentifier() and not hit["exception"]:
            hit["exception"] = kind
        hit["message"] = hit["message"] or (message.strip() if sep else error)
        results.append(hit)
    return results + [item[0] for item in details]


TOOLS = {
    "ast_outline": ("path", "List Python definitions, signatures, line ranges and doc summaries."),
    "find_references": ("symbol", "Locate definitions, calls and references to a Python name."),
    "parse_pytest_output": ("raw", "Extract structured failure locations from pytest output."),
}


class Server:
    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self.initialized = self.ready = False

    def handle(self, message: dict) -> dict | None:
        method = message.get("method")
        params = message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and self.initialized:
                self.ready = True
            return None
        if method == "initialize":
            if self.initialized:
                raise MCPError("already initialized")
            if not isinstance(params.get("protocolVersion"), str):
                raise MCPError("missing protocolVersion", -32602)
            self.initialized = True
            result = {
                "protocolVersion": VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mini-agent-ast", "version": "1.0"},
            }
        elif method == "ping":
            result = {}
        elif not self.ready:
            raise MCPError("initialization required", -32002)
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": name,
                        "description": description,
                        "inputSchema": {
                            "type": "object",
                            "properties": {arg: {"type": "string"}},
                            "required": [arg],
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": True},
                    }
                    for name, (arg, description) in TOOLS.items()
                ]
            }
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments", {})
            if not isinstance(name, str) or name not in TOOLS:
                raise MCPError("unknown tool", -32602)
            arg, _ = TOOLS[name]
            if not isinstance(args, dict) or args.keys() != {arg} or not isinstance(args[arg], str):
                raise MCPError(f"expected string argument {arg}", -32602)
            try:
                if name == "ast_outline":
                    data = ast_outline(self.root, args[arg])
                elif name == "find_references":
                    data = find_references(self.root, args[arg])
                else:
                    data = parse_pytest_output(args[arg])
                text = json.dumps(data, ensure_ascii=False)
                result = {"content": [{"type": "text", "text": text}], "isError": False}
            except (OSError, SyntaxError, ValueError, ToolError, RecursionError) as exc:
                result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        else:
            raise MCPError("method not found", -32601)
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def run_server(workspace: Path) -> None:
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    server = Server(workspace)
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    while frame := source.readline(MAX_FRAME + 1):
        request_id = None
        try:
            if len(frame) > MAX_FRAME:
                while frame and not frame.endswith(b"\n"):
                    frame = source.readline(MAX_FRAME)
                raise MCPError("MCP frame too large")
            message = decode_message(frame)
            request_id = message.get("id")
            response = server.handle(message)
            if response is None:
                continue
            output = encode_message(response)
        except MCPError as exc:
            print(f"[mini-agent-ast] protocol error: {exc}", file=sys.stderr, flush=True)
            output = encode_message(error_response(request_id, exc))
        except Exception as exc:
            print(f"[mini-agent-ast] internal error: {exc}", file=sys.stderr, flush=True)
            output = encode_message(error_response(request_id, MCPError("internal error", -32603)))
        sink.write(output)
        sink.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    run_server(parser.parse_args(argv).workspace)


if __name__ == "__main__":
    main()
