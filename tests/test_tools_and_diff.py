import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from mini_agent.schemas import ExecResult, FileDiff
from mini_agent.tools import DiffManager, ToolProvider, ToolRegistry


@pytest.fixture
def tools(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"hello\r\nworld\r\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_bytes(b"print(1)\n")
    return ToolRegistry(tmp_path)


def test_discovery_list_read_search(tools):
    assert isinstance(tools, ToolProvider)
    specs = tools.list_specs()
    assert {s.name for s in specs} == {
        "list_files",
        "read_file",
        "write_file",
        "replace_in_file",
        "search_code",
        "run_command",
        "git_diff",
        "rollback_file",
    }
    assert all(s.source == "builtin" for s in specs)
    functions = [entry["function"] for entry in tools.openai_schemas()]
    assert [f["parameters"] for f in functions] == [s.input_schema for s in specs]
    listing = tools.call("list_files", {}).content
    assert "a.txt" in listing and "sub/b.py" in listing
    assert "a.txt" not in tools.call("list_files", {"dir": "sub"}).content
    read = tools.call("read_file", {"path": "a.txt", "start": 2, "end": 2})
    assert read.ok and "world" in read.content and "hello" not in read.content
    hit = tools.call("search_code", {"pattern": r"print\(\d+\)", "glob": "**/*.py"})
    assert hit.ok and "sub/b.py:1:" in hit.content


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("read_file", {"path": "../../etc/passwd"}),
        ("write_file", {"path": "../escape.txt", "content": "x"}),
        ("search_code", {"pattern": "["}),
        ("search_code", {"pattern": ".", "glob": "../*"}),
        ("run_command", {"cmd": "rm -rf a.txt"}),
        ("run_command", {"cmd": "sudo ls"}),
        ("run_command", {"cmd": "ls; rm -rf a.txt"}),
        ("run_command", {"cmd": "cat a.txt | grep x"}),
        ("read_file", {"path": "a.txt", "start": 100}),
        ("read_file", {"wrong": True}),
        ("delete_everything", {}),
    ],
)
def test_tool_errors_are_structured(tools, tool, args):
    result = tools.call(tool, args)
    assert not result.ok and result.error and result.content
    assert (tools.root / "a.txt").read_bytes() == b"hello\r\nworld\r\n"


def test_head_and_tail_truncation(tools):
    (tools.root / "long").write_text("BEGIN" + "x" * 5000 + "END")
    out = tools.call("read_file", {"path": "long"}).content
    assert "BEGIN" in out and "END" in out and "截断" in out and len(out) < 4100


def test_unique_replacement_rollback_and_hash(tools):
    args = {"path": "a.txt", "old": "world", "new": "agent"}
    assert "已修改" in tools.call("replace_in_file", args).content
    original = b"hello\r\nworld\r\n"
    snapshot = tools.diff_manager.snapshot("a.txt")
    assert snapshot.sha256 == hashlib.sha256(original).hexdigest()
    assert not tools.call("replace_in_file", args).ok
    assert tools.call("replace_in_file", {**args, "old": "agent", "new": "v2"}).ok
    (diff,) = tools.diff_manager.get_diffs()
    assert diff.original_content == original and diff.new_content == b"hello\r\nv2\r\n"
    assert diff.change_type == "modified" and (diff.additions, diff.deletions) == (1, 1)
    assert "--- a/a.txt\n+++ b/a.txt\n" in diff.unified_diff
    assert "-world\r\n+v2\r\n" in tools.call("git_diff", {}).content
    assert FileDiff.model_validate(json.loads(diff.model_dump_json())) == diff
    assert tools.call("rollback_file", {"path": "a.txt"}).ok
    assert (tools.root / "a.txt").read_bytes() == original and tools.diff_manager.get_diffs() == []


@pytest.mark.parametrize(("text", "old"), [("x\nx\n", "x"), ("aaa", "aa"), ("aaa", "")])
def test_replacement_requires_one_match(tools, text, old):
    (tools.root / "dup.txt").write_text(text)
    result = tools.call("replace_in_file", {"path": "dup.txt", "old": old, "new": "y"})
    assert not result.ok
    if old:
        assert "不唯一" in result.error
    assert not tools.diff_manager.get_diffs()


def test_rollback_all_binary_deleted_empty_and_new(tools):
    manager = tools.diff_manager
    path = tools.root / "binary"
    path.write_bytes(b"\xff\x00\x80")
    manager.snapshot("binary")
    path.unlink()
    assert tools.call("write_file", {"path": "sub/new", "content": ""}).ok
    assert tools.call("write_file", {"path": "a.txt", "content": "no newline"}).ok
    diffs = {d.file_path: d for d in manager.get_diffs()}
    assert diffs["binary"].change_type == "deleted"
    assert diffs["sub/new"].original_content is None and diffs["sub/new"].new_content == b""
    assert "\\ No newline at end of file" in diffs["a.txt"].unified_diff
    manager.rollback_all()
    manager.rollback_all()
    assert not (tools.root / "sub/new").exists()
    assert path.read_bytes() == b"\xff\x00\x80" and not manager.get_diffs()


def test_command_changes_included_on_nonzero_exit(tools):
    (tools.root / "edit.py").write_text(
        "from pathlib import Path\nPath('a.txt').unlink()\n"
        "Path('created.txt').write_text('new')\nraise SystemExit(2)\n"
    )
    result = tools.call("run_command", {"command": ["python", "edit.py"]})
    assert not result.ok and result.error == "exit=2"
    assert {d.change_type for d in tools.diff_manager.get_diffs()} == {"added", "deleted"}
    tools.diff_manager.rollback_all()
    assert (tools.root / "a.txt").read_bytes() == b"hello\r\nworld\r\n"
    assert not (tools.root / "created.txt").exists()


def test_directory_link_is_excluded_from_reads_search_and_writes(tools, tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-external")
    outside.mkdir()
    (outside / "private.txt").write_bytes(b"private")
    link = tmp_path / "link"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    assert "private" not in tools.call("list_files", {}).content
    assert "private.txt" not in tools.call("search_code", {"pattern": "private"}).content
    assert not tools.call("read_file", {"path": "link/private.txt"}).ok
    assert not tools.call("write_file", {"path": "link/private.txt", "content": "edit"}).ok
    assert (outside / "private.txt").read_bytes() == b"private"


def test_multiline_edit_uses_original_crlf(tools):
    result = tools.call(
        "replace_in_file",
        {
            "path": "a.txt",
            "old": "hello\nworld",
            "new": "first\nsecond",
        },
    )
    assert result.ok and (tools.root / "a.txt").read_bytes() == b"first\r\nsecond\r\n"
    tools.diff_manager.rollback_all()
    assert (tools.root / "a.txt").read_bytes() == b"hello\r\nworld\r\n"


def test_command_uses_injected_backend(tmp_path):
    class Backend:
        name = "fixture"

        def exec(self, argv, cwd, timeout_s=20, **kwargs):
            assert argv == ["pytest", "-q"] and cwd == tmp_path and timeout_s == 4
            return ExecResult(exit_code=0, stdout="passed")

    result = ToolRegistry(tmp_path, Backend()).call(
        "run_command", {"command": "pytest -q", "timeout_s": 4}
    )
    assert result.ok and "passed" in result.content


def test_concurrent_edits_share_first_snapshot(tmp_path):
    manager = DiffManager(tmp_path)
    (tmp_path / "one").write_bytes(b"original")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: manager.write("one", str(i).encode()), range(12)))
    (diff,) = manager.get_diffs()
    assert diff.original_content == b"original"
    manager.rollback_all()
    assert (tmp_path / "one").read_bytes() == b"original"


def test_pytest_cache_does_not_pollute_diffs_and_edge_cases(tools):
    (tools.root / "empty.txt").write_bytes(b"")
    assert "空文件" in tools.call("read_file", {"path": "empty.txt"}).content
    assert not tools.call("read_file", {"path": "sub"}).ok
    assert not tools.call("search_code", {"pattern": "x", "glob": ""}).ok
    found = tools.call("search_code", {"pattern": "print", "glob": "sub/**/*.py"}).content
    assert "sub/b.py:1:" in found
    assert tools.get_spec("read_file") is not None and tools.get_spec("missing") is None
    (tools.root / "test_ok.py").write_text("def test_pass():\n    assert 1 + 1 == 2\n")
    res = tools.call("run_command", {"command": "pytest -q"})
    assert res.ok and "1 passed" in res.content
    assert tools.diff_manager.get_diffs() == []
    assert tools.call("git_diff", {}).content == "(无改动)"
