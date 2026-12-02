"""Model Context Protocol clients and built-in server."""

from .client import MCPManager, StdioMCPClient
from .protocol import MCPError

__all__ = ["MCPError", "MCPManager", "StdioMCPClient"]
