"""End-to-end integration tests spanning Sandbox, Tools, Diff, MCP, AgentRunner, SQLite, Eval,
FastAPI Web Console, and unified CLI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from mini_agent.cli import main as cli_main
from mini_agent.config import Settings
from mini_agent.context.optimized import OptimizedContextStrategy
from mini_agent.core.loop import AgentRunner
from mini_agent.eval.runner import EvalRunner
from mini_agent.llm.mock import ScriptedMockLLM
from mini_agent.mcp.client import MCPManager, StdioMCPClient
from mini_agent.sandbox.native import NativeSandbox
from mini_agent.schemas import EvalConfig, RunEvent
from mini_agent.tools.builtins import ToolRegistry
from mini_agent.tools.diff_manager import DiffManager
from mini_agent.trace.store import SQLiteTraceStore
from mini_agent.web.app import create_app


def test_full_agent_loop_with_sandbox_tools_mcp_diff_sqlite_and_rollback(tmp_path: Path) -> None:
    """Real NativeSandbox + ToolRegistry + DiffManager + built-in StdioMCPClient + AgentRunner
    + SQLiteTraceStore end-to-end loop, including single-file and full-run rollback via Web API.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    calc_py = workspace / "calc.py"
    original_calc = "def add(a: int, b: int) -> int:\n    return a - b\n"
    calc_py.write_text(original_calc, encoding="utf-8")

    test_calc_py = workspace / "test_calc.py"
    test_calc_py.write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "data" / "e2e.db"
    store = SQLiteTraceStore(db_path)
    sandbox = NativeSandbox(workspace_root=workspace)
    diff_manager = DiffManager(workspace)
    registry = ToolRegistry(
        workspace_root=workspace,
        sandbox=sandbox,
        diff_manager=diff_manager,
    )

    events: list[RunEvent] = []

    with MCPManager(registry) as mcp:
        mcp.add_builtin("ast")
        tool_names = {spec.name for spec in registry.list_specs()}
        assert "mcp__ast__ast_outline" in tool_names
        assert "mcp__ast__find_references" in tool_names
        assert "mcp__ast__parse_pytest_output" in tool_names

        script = [
            {
                "think": "Inspect calc.py AST outline via built-in stdio MCP server.",
                "tool": "mcp__ast__ast_outline",
                "args": {"path": "calc.py"},
            },
            {
                "think": "Fix add() in calc.py and add a helper note file.",
                "tool_calls": [
                    {
                        "name": "replace_in_file",
                        "args": {
                            "path": "calc.py",
                            "old": "    return a - b",
                            "new": "    return a + b",
                        },
                    },
                    {
                        "name": "write_file",
                        "args": {
                            "path": "notes.txt",
                            "content": "Fixed add() bug.\n",
                        },
                    },
                ],
            },
            {
                "think": "Run pytest inside NativeSandbox to verify the fix.",
                "tool": "run_command",
                "args": {"command": "pytest -q"},
            },
            {
                "final": "Fixed add() in calc.py and verified with pytest inside NativeSandbox.",
            },
        ]

        runner = AgentRunner(
            llm=ScriptedMockLLM(script, model="mock"),
            tools=registry,
            context_strategy=OptimizedContextStrategy(),
            trace_store=store,
            on_event=events.append,
            diff_collector=diff_manager.get_diffs,
            model_name="mock",
            sandbox_mode=sandbox.name,
        )
        detail = runner.run(
            task="Fix add() in calc.py and verify tests pass",
            workspace=workspace,
        )

    assert detail.run.status == "completed"
    assert detail.run.total_turns == 4
    expected_calc = "def add(a: int, b: int) -> int:\n    return a + b\n"
    assert calc_py.read_text(encoding="utf-8") == expected_calc
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "Fixed add() bug.\n"

    # Verify SQLite persistence and MCP + builtin steps
    persisted = store.get_run_detail(detail.run.run_id)
    assert persisted.run.status == "completed"
    step_types = {step.step_type for step in persisted.steps}
    assert "mcp_call" in step_types
    assert "tool_call" in step_types
    assert "llm_call" in step_types
    assert "final" in step_types

    mcp_steps = [s for s in persisted.steps if s.step_type == "mcp_call"]
    assert len(mcp_steps) == 1
    assert mcp_steps[0].tool_name == "mcp__ast__ast_outline"
    assert mcp_steps[0].ok is True

    pytest_steps = [s for s in persisted.steps if s.tool_name == "run_command"]
    assert len(pytest_steps) == 1
    assert pytest_steps[0].ok is True
    assert "1 passed" in (pytest_steps[0].result_full or "")

    diff_paths = {d.file_path for d in persisted.diffs}
    assert diff_paths == {"calc.py", "notes.txt"}

    # Verify event stream lifecycle
    event_types = [ev.event_type for ev in events]
    assert event_types[0] == "run_started"
    assert "diff_updated" in event_types
    assert event_types[-1] == "run_finished"

    # Verify single-file rollback and full-run rollback through FastAPI + real DiffManager
    app = create_app(store=store, settings=Settings(db_path=db_path))
    client = TestClient(app)

    single_rb = client.post(
        f"/api/runs/{detail.run.run_id}/rollback",
        json={"file_path": "calc.py"},
    )
    assert single_rb.status_code == 200
    assert single_rb.json()["scope"] == "single_file"
    assert single_rb.json()["rolled_back_files"] == ["calc.py"]
    assert calc_py.read_text(encoding="utf-8") == original_calc
    assert (workspace / "notes.txt").exists()

    full_rb = client.post(f"/api/runs/{detail.run.run_id}/rollback", json={})
    assert full_rb.status_code == 200
    assert full_rb.json()["scope"] == "all"
    assert not (workspace / "notes.txt").exists()
    assert calc_py.read_text(encoding="utf-8") == original_calc

    store.close()


def test_eval_runner_to_sqlite_and_web_api_consistency(tmp_path: Path) -> None:
    """Real EvalRunner (4-task mock subset including long_context) -> SQLiteTraceStore
    -> FastAPI TestClient querying overview, runs, evals, compare, and JSONL export.
    """
    db_path = tmp_path / "data" / "eval_e2e.db"
    reports_dir = tmp_path / "reports"
    store = SQLiteTraceStore(db_path)

    subset = ["T01", "T07", "T19", "T24"]
    runner = EvalRunner(
        EvalConfig(mode="mock", model="mock", task_ids=subset, concurrency=2),
        reports_dir=reports_dir,
        trace_store=store,
        model="mock",
    )
    comparison = runner.run_comparison(generate_report=True)

    b_id = comparison.baseline.eval_run.eval_run_id
    o_id = comparison.candidate.eval_run.eval_run_id
    assert comparison.candidate.eval_run.report_md_path is not None
    assert comparison.candidate.eval_run.report_md_path.is_file()
    assert comparison.candidate.eval_run.report_html_path is not None
    assert comparison.candidate.eval_run.report_html_path.is_file()

    # Every evaluated task must also have a linked RunRecord in SQLite
    all_runs = store.list_runs(limit=100)
    assert len(all_runs) == len(subset) * 2
    assert all(r.run_id for r in comparison.baseline.results)
    assert all(r.run_id for r in comparison.candidate.results)

    app = create_app(
        store=store,
        settings=Settings(db_path=db_path, reports_dir=reports_dir),
    )
    client = TestClient(app)

    # /api/overview
    overview_resp = client.get("/api/overview")
    assert overview_resp.status_code == 200
    overview = overview_resp.json()
    assert overview["total_runs"] == len(subset) * 2
    assert overview["eval_count"] == 2
    assert overview["strategies"]["baseline"]["run_count"] == len(subset)
    assert overview["strategies"]["optimized"]["run_count"] == len(subset)

    # /api/runs
    runs_resp = client.get("/api/runs", params={"limit": 50})
    assert runs_resp.status_code == 200
    runs_payload = runs_resp.json()
    assert runs_payload["total"] == len(subset) * 2

    # /api/evals
    evals_resp = client.get("/api/evals")
    assert evals_resp.status_code == 200
    evals_payload = evals_resp.json()
    assert evals_payload["total"] == 2
    eval_ids = {item["eval_run_id"] for item in evals_payload["evals"]}
    assert eval_ids == {b_id, o_id}

    # /api/evals/compare
    cmp_resp = client.get(
        "/api/evals/compare",
        params={"baseline_id": b_id, "optimized_id": o_id},
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert len(cmp_data["tasks"]) == len(subset)
    assert cmp_data["baseline"]["eval_run"]["eval_run_id"] == b_id
    assert cmp_data["candidate"]["eval_run"]["eval_run_id"] == o_id
    assert cmp_data["summary_deltas"]["token_savings_pct"] > 0

    # /api/runs/{id} must contain persisted steps, diffs, waterfall, and turn_tokens
    sample_run_id = comparison.candidate.results[0].run_id
    assert sample_run_id is not None
    run_detail_resp = client.get(f"/api/runs/{sample_run_id}")
    assert run_detail_resp.status_code == 200
    run_detail = run_detail_resp.json()
    assert len(run_detail["steps"]) >= 3
    assert len(run_detail["diffs"]) >= 1
    assert len(run_detail["metrics"]["waterfall"]) >= 3
    assert len(run_detail["metrics"]["turns"]) >= 1

    # /api/runs/{id}/export
    export_resp = client.get(f"/api/runs/{sample_run_id}/export")
    assert export_resp.status_code == 200
    lines = [ln for ln in export_resp.text.splitlines() if ln.strip()]
    assert len(lines) >= 2
    parsed_events = [RunEvent.model_validate_json(ln) for ln in lines]
    assert parsed_events[0].event_type == "run_started"
    assert parsed_events[-1].event_type == "run_finished"
    assert all(ev.run_id == sample_run_id for ev in parsed_events)

    store.close()


def test_cli_run_with_task_flag_demo_and_mcp_server_roundtrip(
    tmp_path: Path, capsys
) -> None:
    """Verify CLI --task flag, self-contained demo diff output, and mcp-server stdio roundtrip."""
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "hello.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    db_path = tmp_path / "cli_e2e.db"

    rc = cli_main(
        [
            "run",
            "--workspace",
            str(ws),
            "--task",
            "Inspect hello.py",
            "--strategy",
            "optimized",
            "--mode",
            "mock",
            "--db",
            str(db_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run"]["status"] == "completed"
    assert payload["run"]["strategy"] == "optimized"
    assert any(s["tool_name"] == "list_files" and s["ok"] for s in payload["steps"])
    assert any(s["tool_name"] == "read_file" and s["ok"] for s in payload["steps"])

    # Demo without --workspace runs self-contained patch + prints unified diff
    assert cli_main(["demo", "--db", str(db_path)]) == 0
    demo_out = capsys.readouterr().out
    assert "Unified Diff:" in demo_out
    assert "+    return a + b" in demo_out

    # Verify CLI `mcp-server --workspace <dir>` speaks MCP JSON-RPC over stdio
    client = StdioMCPClient(
        sys.executable,
        ["-m", "mini_agent.cli", "mcp-server", "--workspace", str(ws)],
        timeout_s=10.0,
    )
    try:
        client.start()
        tools = client.list_tools()
        assert {t["name"] for t in tools} == {
            "ast_outline",
            "find_references",
            "parse_pytest_output",
        }
        outline = client.call_tool("ast_outline", {"path": "hello.py"})
        assert outline["isError"] is False
        assert "greet" in outline["content"][0]["text"]
    finally:
        client.close()


def test_eval_optimized_context_preserves_newest_tool_output_under_tight_budget() -> None:
    """Regression: OptimizedContextStrategy must never fold the newest tool output."""
    from mini_agent.eval.runner import OptimizedContextStrategy as EvalOptimizedStrategy
    from mini_agent.schemas import WorkingMemory

    strategy = EvalOptimizedStrategy()
    old_body = "[read_file] old.py\n" + "x = 1\n" * 200
    latest_body = "[read_file] router.py\ndef route_match():\n    return 'EXACT_LATEST_BODY'\n"
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "fix router.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": old_body},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "read_file",
            "content": latest_body,
        },
    ]
    bundle = strategy.build(messages, WorkingMemory(), token_budget=180)
    tool_contents = [m["content"] for m in bundle.messages if m.get("role") == "tool"]
    assert any("EXACT_LATEST_BODY" in content for content in tool_contents)

