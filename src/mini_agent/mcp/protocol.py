"""MCP 2024-11-05 JSON-RPC messages over newline-delimited UTF-8."""

import json
from typing import Any

from mini_agent.tools.base import ToolError

VERSION = "2024-11-05"
MAX_FRAME = 8 * 1024 * 1024


class MCPError(ToolError):
    """Protocol or transport error suitable for returning to the tool caller."""

    def __init__(self, message: str, code: int = -32600):
        super().__init__(message)
        self.code = code


def _validate(message: Any) -> None:
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise MCPError("invalid JSON-RPC envelope")
    if "id" in message and type(message["id"]) not in (int, str):
        if message["id"] is not None or "error" not in message:
            raise MCPError("invalid JSON-RPC id")
    if "method" in message:
        if not isinstance(message["method"], str) or "error" in message or "result" in message:
            raise MCPError("invalid JSON-RPC request")
        if "params" in message and not isinstance(message["params"], dict):
            raise MCPError("MCP params must be an object", -32602)
    else:
        if "id" not in message or ("result" in message) == ("error" in message):
            raise MCPError("invalid JSON-RPC response")
        if "error" in message:
            error = message["error"]
            if (
                not isinstance(error, dict)
                or type(error.get("code")) is not int
                or not isinstance(error.get("message"), str)
            ):
                raise MCPError("invalid JSON-RPC error")


def encode_message(message: dict) -> bytes:
    _validate(message)
    try:
        data = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        frame = data.encode("utf-8") + b"\n"
    except (ValueError, TypeError, RecursionError) as exc:
        raise MCPError("invalid UTF-8 JSON payload", -32603) from exc
    if len(frame) > MAX_FRAME:
        raise MCPError("MCP message exceeds frame limit")
    return frame


def decode_message(frame: bytes) -> dict:
    if len(frame) > MAX_FRAME or b"\n" in frame.removesuffix(b"\n"):
        raise MCPError("invalid MCP frame")

    def invalid(constant):
        raise ValueError(constant)

    try:
        data = json.loads(frame.decode("utf-8"), parse_constant=invalid)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise MCPError("invalid UTF-8 JSON", -32700) from exc
    _validate(data)
    return data


def error_response(request_id, error: MCPError) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": error.code, "message": str(error)},
    }
