import json
import subprocess
import sys

import pytest

from mini_agent.mcp import MCPError, MCPManager, StdioMCPClient
from mini_agent.mcp.protocol import VERSION, decode_message, encode_message
from mini_agent.tools import ToolRegistry


def builtin(root):
    return StdioMCPClient(
        sys.executable, ["-I", "-m", "mini_agent.mcp.builtin_server", "--workspace", str(root)]
    )


def test_codec_utf8_ndjson():
    msg = {"jsonrpc": "2.0", "method": "hello", "id": "一", "params": {"s": "首\n尾"}}
    wire = encode_message(msg)
    assert wire.count(b"\n") == 1 and wire.endswith(b"\n")
    assert "一".encode() in wire and decode_message(wire) == msg


@pytest.mark.parametrize(
    "wire",
    [
        b"\xff",
        b"{",
        b"{}",
        b'{"jsonrpc":"1.0"}',
        b'{"jsonrpc":"2.0","method":"test","id":true}',
        b'{"jsonrpc":"2.0","id":1,"result":{},"error":{}}',
        b"{}\n{}\n",
    ],
)
def test_invalid_frames(wire):
    with pytest.raises(MCPError):
        decode_message(wire)


def test_raw_stdio_lifecycle_and_errors(tmp_path):
    messages = [
        b"invalid\n",
        encode_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        encode_message(
            {
                "jsonrpc": "2.0",
                "id": "init",
                "method": "initialize",
                "params": {
                    "protocolVersion": VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1"},
                },
            }
        ),
        encode_message({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        encode_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        encode_message({"jsonrpc": "2.0", "id": 3, "method": "missing"}),
        encode_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "ast_outline", "arguments": {"path": 8}},
            }
        ),
    ]
    proc = subprocess.run(
        builtin(tmp_path).argv,
        input=b"".join(messages),
        capture_output=True,
        timeout=10,
        check=True,
    )
    replies = [decode_message(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == [None, 1, "init", 2, 3, 4]
    assert replies[0]["error"]["code"] == -32700 and replies[1]["error"]["code"] == -32002
    assert replies[2]["result"]["protocolVersion"] == VERSION
    assert len(replies[3]["result"]["tools"]) == 3
    assert replies[4]["error"]["code"] == -32601 and replies[5]["error"]["code"] == -32602
    assert b"protocol error" in proc.stderr


def test_real_utf8_ast_and_references(tmp_path):
    (tmp_path / "示例.py").write_text(
        "class 示例:\n    async def load(self, n: int = 3) -> str:\n"
        "        '''读取记录。'''\n        return str(n)\n",
        encoding="utf-8",
    )
    (tmp_path / "use.py").write_text("async def go(obj):\n    return await obj.load()\n")
    (tmp_path / "broken.py").write_text("def (")
    with builtin(tmp_path) as client:
        proc = client.tree.process
        assert len(client.list_tools()) == 3
        data = client.call_tool("ast_outline", {"path": "示例.py"})
        symbols = json.loads(data["content"][0]["text"])
        method = symbols[1]
        assert method["qualified_name"] == "示例.load"
        assert method["signature"] == "async def load(self, n: int=3) -> str"
        assert (method["start_line"], method["end_line"], method["doc"]) == (2, 4, "读取记录。")
        refs = json.loads(
            client.call_tool("find_references", {"symbol": "load"})["content"][0]["text"]
        )
        assert {(r["file"], r["line"], r["kind"]) for r in refs} == {
            ("示例.py", 2, "definition"),
            ("use.py", 2, "call"),
        }
        assert client.call_tool("ast_outline", {"path": "../outside.py"})["isError"]
        assert client.call_tool("ast_outline", {"path": "broken.py"})["isError"]
    assert proc.poll() is not None


def test_manager_config_bridge_and_pytest_failure(tmp_path):
    test = tmp_path / "test_example.py"
    test.write_text("def test_failure():\n    raise ValueError('bad item')\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", test.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1
    config = tmp_path / "mcp_servers.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "code": {
                        "command": sys.executable,
                        "args": builtin(tmp_path).argv[1:],
                    }
                }
            }
        )
    )
    registry = ToolRegistry(tmp_path)
    with MCPManager(registry) as manager:
        manager.load_config(config)
        remote = [t for t in registry.list_specs() if t.source == "mcp:code"]
        assert len(remote) == 3 and all(t.read_only for t in remote)
        out = registry.call("mcp__code__parse_pytest_output", {"raw": result.stdout})
        assert out.ok
        (failure,) = json.loads(out.content)
        assert failure == {
            "test_name": "test_example.py::test_failure",
            "file": "test_example.py",
            "line": 2,
            "exception": "ValueError",
            "message": "bad item",
        }
        failure = registry.call("mcp__code__ast_outline", {"path": "absent"})
        assert not failure.ok and failure.error
    assert len(registry.list_specs()) == 8


def test_config_load_unwinds_partial_registration(tmp_path):
    config = tmp_path / "mcp_servers.json"
    config.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "ok": {"command": sys.executable, "args": builtin(tmp_path).argv[1:]},
                    "bad": {"command": str(tmp_path / "nonexistent")},
                }
            }
        )
    )
    registry = ToolRegistry(tmp_path)
    with MCPManager(registry) as manager:
        with pytest.raises(OSError):
            manager.load_config(config)
        assert len(registry.list_specs()) == 8
        manager.add_builtin("ok")
        assert len(registry.list_specs()) == 11


def test_timeout_cleans_wedged_server(tmp_path):
    script = tmp_path / "stalled.py"
    script.write_text(
        "import time\nfrom pathlib import Path\nPath('ready').touch()\ntime.sleep(30)"
    )
    client = StdioMCPClient(sys.executable, [str(script)], cwd=tmp_path, timeout_s=1)
    with pytest.raises(MCPError, match="timed out"):
        client.start()
    assert client.tree is None and (tmp_path / "ready").exists()
    client.close()


def test_interop_pagination_notification_and_ping(tmp_path):
    script = tmp_path / "peer.py"
    script.write_text(
        "import json,sys\ndef send(**m): print(json.dumps(dict(jsonrpc='2.0',**m)),flush=True)\n"
        "for line in sys.stdin:\n"
        " m=json.loads(line); method=m.get('method'); i=m.get('id')\n"
        " if method=='initialize':\n"
        "  send(id=i,result={'protocolVersion':'2024-11-05','capabilities':{'tools':{}}})\n"
        " elif method=='tools/list':\n"
        "  if m['params']: send(id=i,result={'tools':[{'name':'second'}]})\n"
        "  else:\n"
        "   send(method='notifications/message',params={}); send(id='p',method='ping')\n"
        "   assert json.loads(sys.stdin.readline())['result']=={}\n"
        "   send(id=i,result={'tools':[{'name':'first'}],'nextCursor':'page2'})\n"
    )
    with StdioMCPClient(sys.executable, [str(script)], cwd=tmp_path) as client:
        assert [t["name"] for t in client.list_tools()] == ["first", "second"]


def test_parse_pytest_multifile_traceback_and_warnings(tmp_path):
    (tmp_path / "app.py").write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text(
        "import warnings\nfrom app import divide\n\n"
        "def test_divide():\n    warnings.warn('deprecated', DeprecationWarning)\n"
        "    divide(1, 0)\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 1
    registry = ToolRegistry(tmp_path)
    with MCPManager(registry) as manager:
        manager.add_builtin("ast")
        out = registry.call("mcp__ast__parse_pytest_output", {"raw": proc.stdout})
        assert out.ok
        (failure,) = json.loads(out.content)
        assert failure == {
            "test_name": "test_app.py::test_divide",
            "file": "app.py",
            "line": 2,
            "exception": "ZeroDivisionError",
            "message": "division by zero",
        }


def test_load_config_rejects_malformed_schema(tmp_path):
    bad = tmp_path / "mcp_servers.json"
    bad.write_text(json.dumps({"mcpServers": {"x": {"command": 123}}}), encoding="utf-8")
    with MCPManager(ToolRegistry(tmp_path)) as manager:
        with pytest.raises(MCPError):
            manager.load_config(bad)
