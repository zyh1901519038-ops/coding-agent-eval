"""Unit tests for LLM clients, prompts, and AgentRunner core loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from mini_agent.config import Settings
from mini_agent.context import (
    BaselineContextStrategy,
    OptimizedContextStrategy,
    validate_atomic_pairing,
)
from mini_agent.core import AgentRunner, get_system_prompt, truncate_tool_output
from mini_agent.llm import LLMClient, LLMError, LLMResponse, OpenAICompatLLM, ScriptedMockLLM
from mini_agent.schemas import FileDiff, RunEvent, ToolCallRecord, ToolResult, ToolSpec
from mini_agent.tools import ToolError, ToolProvider
from mini_agent.trace import SQLiteTraceStore, estimate_cost_usd


class StubToolProvider:
    """In-memory ToolProvider stub decoupling Pkg 2 tests from Pkg 1 concrete tools."""

    def __init__(self, files: dict[str, str] | None = None) -> None:
        self.files: dict[str, str] = dict(files or {})
        self.history: list[tuple[str, dict[str, Any]]] = []
        self._specs = [
            ToolSpec(
                name="list_files",
                description="List workspace files",
                input_schema={"type": "object", "properties": {}},
                source="builtin",
                read_only=True,
            ),
            ToolSpec(
                name="read_file",
                description="Read a file",
                input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
                source="builtin",
                read_only=True,
            ),
            ToolSpec(
                name="replace_in_file",
                description="Replace unique text in a file",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old": {"type": "string"},
                        "new": {"type": "string"},
                    },
                },
                source="builtin",
                read_only=False,
            ),
            ToolSpec(
                name="run_command",
                description="Execute safe command",
                input_schema={"type": "object", "properties": {"cmd": {"type": "string"}}},
                source="builtin",
                read_only=True,
            ),
            ToolSpec(
                name="mcp__code__ast_outline",
                description="Inspect AST symbols via MCP",
                input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
                source="mcp:code",
                read_only=True,
            ),
            ToolSpec(
                name="boom_tool",
                description="Raises unexpected RuntimeError",
                input_schema={"type": "object", "properties": {}},
                source="builtin",
                read_only=True,
            ),
        ]

    def list_specs(self) -> list[ToolSpec]:
        return list(self._specs)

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
            for spec in self._specs
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.history.append((name, dict(arguments)))
        if name == "list_files":
            return ToolResult(ok=True, content="\n".join(sorted(self.files)))
        if name == "read_file":
            path = str(arguments["path"])
            if path not in self.files:
                raise ToolError(f"File not found: {path}")
            return ToolResult(ok=True, content=self.files[path])
        if name == "replace_in_file":
            path = str(arguments["path"])
            old = str(arguments["old"])
            new = str(arguments["new"])
            if path not in self.files:
                raise ToolError(f"File not found: {path}")
            body = self.files[path]
            count = body.count(old)
            if count != 1:
                raise ToolError(f"Expected unique match for {old!r}, found {count}")
            self.files[path] = body.replace(old, new, 1)
            return ToolResult(ok=True, content=f"Replaced in {path}")
        if name == "run_command":
            cmd = str(arguments.get("cmd", ""))
            if "rm -rf" in cmd:
                raise ToolError("Command rejected by sandbox policy")
            if "pytest" in cmd:
                return ToolResult(ok=True, content="2 passed in 0.05s")
            return ToolResult(ok=True, content=f"ran: {cmd}")
        if name == "mcp__code__ast_outline":
            path = str(arguments["path"])
            return ToolResult(ok=True, content=f"def solve(): # {path}:1-10")
        if name == "boom_tool":
            raise RuntimeError("disk controller exploded")
        raise ToolError(f"Unknown tool: {name}")


# ---------------------------------------------------------------------------
# OpenAICompatLLM & ScriptedMockLLM tests
# ---------------------------------------------------------------------------


def test_llm_clients_satisfy_protocol() -> None:
    mock = ScriptedMockLLM([])
    compat = OpenAICompatLLM(api_key="test-key", base_url="http://localhost:8000/v1", model="mock")
    assert isinstance(mock, LLMClient)
    assert isinstance(compat, LLMClient)
    assert isinstance(StubToolProvider(), ToolProvider)
    compat.close()


def test_openai_compat_parses_tool_calls_usage_cache_and_cost() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Inspecting code",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "app.py"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 250,
                    "prompt_cache_hit_tokens": 400,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAICompatLLM(
        api_key="sk-secret",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        client=client,
    )
    resp = llm.chat(
        [{"role": "user", "content": "check app.py"}],
        tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
    )
    assert len(captured) == 1
    assert str(captured[0].url) == "https://api.deepseek.com/v1/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer sk-secret"
    assert resp.content == "Inspecting code"
    assert resp.tool_calls == [
        ToolCallRecord(id="call_1", name="read_file", arguments={"path": "app.py"})
    ]
    assert resp.usage.prompt_tokens == 1000
    assert resp.usage.completion_tokens == 250
    assert resp.usage.total_tokens == 1250
    assert resp.usage.cached_tokens == 400
    assert resp.usage.estimated_cost_usd == pytest.approx(
        estimate_cost_usd("deepseek-chat", 1000, 250)
    )
    client.close()


def test_openai_compat_retries_with_exponential_backoff_and_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"}, text="rate limited")
        if attempts == 2:
            raise httpx.ReadTimeout("timed out", request=request)
        if attempts == 3:
            return httpx.Response(503, text="upstream unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "recovered"}}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 12},
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAICompatLLM(
        api_key="sk-test",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        max_retries=3,
        backoff_base_s=0.5,
        backoff_max_s=4.0,
        client=client,
        sleep_fn=sleeps.append,
    )
    resp = llm.chat([{"role": "user", "content": "ping"}])
    assert resp.content == "recovered"
    assert resp.usage.cached_tokens == 12
    assert attempts == 4
    # Attempt 0: Retry-After=1.25; Attempt 1: 0.5*2^1=1.0; Attempt 2: 0.5*2^2=2.0
    assert sleeps == [1.25, 1.0, 2.0]
    client.close()


def test_openai_compat_fails_fast_on_400_and_supports_runtime_configure() -> None:
    calls = 0
    urls: list[str] = []
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        models.append(body["model"])
        if calls == 1:
            return httpx.Response(400, text="bad request")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(api_key="k1", base_url="https://first.example/v1", model="deepseek-chat")
    llm = OpenAICompatLLM(settings=settings, max_retries=3, client=client, sleep_fn=lambda _: None)

    with pytest.raises(LLMError, match="HTTP 400"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert calls == 1  # No retry on 400.

    llm.configure(
        api_key="k2",
        base_url="https://second.example/v1/chat/completions",
        model="custom-unlisted-model",
    )
    resp = llm.chat([{"role": "user", "content": "hi again"}])
    assert resp.content == "ok"
    assert resp.usage.estimated_cost_usd == 0.0  # Unlisted model safely falls back to 0.0.
    assert urls[-1] == "https://second.example/v1/chat/completions"
    assert models[-1] == "custom-unlisted-model"
    client.close()


def test_openai_compat_requires_api_key_for_remote_endpoint() -> None:
    llm = OpenAICompatLLM(
        settings=Settings(
            api_key=None,
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
        )
    )
    try:
        with pytest.raises(LLMError, match="Missing API key"):
            llm.chat([{"role": "user", "content": "hello"}])
    finally:
        llm.close()


def test_openai_compat_retry_exhaustion_and_malformed_tool_args() -> None:
    # Exhausted 502 retries raise LLMError.
    sleeps: list[float] = []
    client_502 = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(502, text="bad gateway"))
    )
    llm_502 = OpenAICompatLLM(
        api_key="k",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        max_retries=2,
        backoff_base_s=0.25,
        client=client_502,
        sleep_fn=sleeps.append,
    )
    with pytest.raises(LLMError, match="HTTP 502"):
        llm_502.chat([{"role": "user", "content": "hi"}])
    assert sleeps == [0.25, 0.5]
    client_502.close()

    # Malformed tool_call JSON raises LLMError.
    bad_json_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": "{bad"},
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        )
    )
    llm_bad = OpenAICompatLLM(
        api_key="k",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        client=bad_json_client,
    )
    with pytest.raises(LLMError, match="Malformed tool_call arguments"):
        llm_bad.chat([{"role": "user", "content": "hi"}])
    bad_json_client.close()


def test_scripted_mock_llm_supports_callable_response_and_exhaustion() -> None:
    mock = ScriptedMockLLM(
        [
            LLMResponse(content="direct response"),
            lambda msgs, _tools: {"final": f"saw {len(msgs)} msgs"},
        ],
        default_final="exhausted",
    )
    r1 = mock.chat([{"role": "user", "content": "one"}])
    r2 = mock.chat([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    r3 = mock.chat([{"role": "user", "content": "three"}])
    assert r1.content == "direct response"
    assert r1.usage.prompt_tokens > 0
    assert r2.content == "saw 2 msgs"
    assert r3.content == "exhausted"


# ---------------------------------------------------------------------------
# Prompts & truncation tests
# ---------------------------------------------------------------------------


def test_prompts_differ_between_baseline_and_optimized() -> None:
    base_prompt = get_system_prompt("baseline")
    opt_prompt = get_system_prompt("optimized", extra_instructions="Keep edits minimal.")
    assert base_prompt != opt_prompt
    assert "ast_outline" in opt_prompt
    assert "Working Memory" in opt_prompt
    assert "Keep edits minimal." in opt_prompt


def test_truncate_tool_output_keeps_head_tail_and_marker() -> None:
    text = "HEAD_" + ("a" * 3000) + "_TAIL"
    out = truncate_tool_output(text, limit=120)
    assert "截断" in out
    assert out.startswith("HEAD_")
    assert out.endswith("_TAIL")


# ---------------------------------------------------------------------------
# AgentRunner core loop tests
# ---------------------------------------------------------------------------


def test_agent_runner_executes_tools_handles_errors_records_mcp_and_diffs(tmp_path: Path) -> None:
    tools = StubToolProvider(files={"demo_app.py": "def solve():\n    return 0\n"})
    script = [
        {"think": "Check files", "tool": "list_files", "args": {}},
        {
            "think": "Outline via MCP",
            "tool": "mcp__code__ast_outline",
            "args": {"path": "demo_app.py"},
        },
        {
            "think": "Run multiple tools including failing ones",
            "tool_calls": [
                {"id": "c_ok", "name": "read_file", "arguments": {"path": "demo_app.py"}},
                {"id": "c_err", "name": "run_command", "arguments": {"cmd": "rm -rf demo_app.py"}},
                {"id": "c_boom", "name": "boom_tool", "arguments": {}},
            ],
        },
        {
            "think": "Fix bug",
            "tool": "replace_in_file",
            "args": {"path": "demo_app.py", "old": "return 0", "new": "return 1"},
        },
        {"think": "Run tests", "tool": "run_command", "args": {"cmd": "pytest -q"}},
        {"final": "Fixed solve() to return 1 and verified 2 tests pass."},
    ]
    mock_llm = ScriptedMockLLM(script, model="deepseek-chat")
    events: list[RunEvent] = []

    def diff_collector() -> list[FileDiff]:
        if "return 1" not in tools.files["demo_app.py"]:
            return []
        return [
            FileDiff(
                file_path="demo_app.py",
                change_type="modified",
                additions=1,
                deletions=1,
                unified_diff="@@ -2 +2 @@\n-    return 0\n+    return 1\n",
                original_content=b"def solve():\n    return 0\n",
                new_content=b"def solve():\n    return 1\n",
            )
        ]

    with SQLiteTraceStore(tmp_path / "trace.db") as store:
        runner = AgentRunner(
            llm=mock_llm,
            tools=tools,
            context_strategy=OptimizedContextStrategy(),
            trace_store=store,
            on_event=events.append,
            diff_collector=diff_collector,
            sandbox_mode="native-win32",
        )
        detail = runner.run("Fix solve() in demo_app.py", workspace=tmp_path)

        assert detail.run.status == "completed"
        assert detail.run.total_turns == 6
        assert detail.run.final_answer == "Fixed solve() to return 1 and verified 2 tests pass."
        assert detail.run.total_tokens > 0
        assert detail.run.estimated_cost_usd > 0.0
        assert len(detail.diffs) == 1
        assert detail.diffs[0].run_id == detail.run.run_id
        assert tools.files["demo_app.py"] == "def solve():\n    return 1\n"

        # Verify step types and structured error recording.
        mcp_steps = [s for s in detail.steps if s.step_type == "mcp_call"]
        assert len(mcp_steps) == 1
        assert mcp_steps[0].tool_source == "mcp:code"

        failed_steps = [s for s in detail.steps if not s.ok]
        assert {s.tool_name for s in failed_steps} == {"run_command", "boom_tool"}
        assert all(s.error_msg for s in failed_steps)

        # Verify every LLM call received validly paired atomic messages.
        for sent in mock_llm.seen_messages:
            assert validate_atomic_pairing(sent) is True

        # Verify Working Memory pinboard was injected after failures/edits.
        last_sent = mock_llm.seen_messages[-1]
        assert any(
            m["role"] == "system"
            and "[Working Memory]" in m["content"]
            and "demo_app.py" in m["content"]
            and "2 passed" in m["content"]
            for m in last_sent
        )

        # Verify complete RunEvent lifecycle.
        event_types = [e.event_type for e in events]
        assert event_types[0] == "run_started"
        assert event_types[-1] == "run_finished"
        assert "turn_started" in event_types
        assert "llm_responded" in event_types
        assert "tool_started" in event_types
        assert "tool_finished" in event_types
        assert "diff_updated" in event_types

        # Verify persisted run matches returned detail.
        loaded = store.get_run_detail(detail.run.run_id)
        assert loaded.run == detail.run
        assert len(loaded.steps) == len(detail.steps)
        assert loaded.diffs == detail.diffs


def test_agent_runner_max_turns_and_token_budget_guards() -> None:
    tools = StubToolProvider(files={"a.py": "x = 1\n"})

    # 1. max_turns guard (v0 regression test)
    loop_llm = ScriptedMockLLM([{"tool": "list_files", "args": {}} for _ in range(10)])
    runner = AgentRunner(llm=loop_llm, tools=tools, max_turns=3)
    res_turns = runner.run("Infinite loop test")
    assert res_turns.run.status == "budget_exceeded"
    assert res_turns.run.total_turns == 3

    # 2. max_total_tokens guard
    token_llm = ScriptedMockLLM(
        [
            {
                "tool": "read_file",
                "args": {"path": "a.py"},
                "usage": {"prompt_tokens": 80, "completion_tokens": 30},
            },
            {
                "tool": "list_files",
                "args": {},
                "usage": {"prompt_tokens": 80, "completion_tokens": 30},
            },
            {"final": "should not reach"},
        ]
    )
    runner_tok = AgentRunner(llm=token_llm, tools=tools, max_total_tokens=100)
    res_tok = runner_tok.run("Token budget test")
    assert res_tok.run.status == "budget_exceeded"
    assert res_tok.run.total_turns == 1

    # 3. max_cost_usd guard
    cost_llm = ScriptedMockLLM(
        [
            {
                "tool": "read_file",
                "args": {"path": "a.py"},
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "estimated_cost_usd": 0.05,
                },
            },
            {"final": "too expensive"},
        ]
    )
    runner_cost = AgentRunner(llm=cost_llm, tools=tools, max_cost_usd=0.02)
    res_cost = runner_cost.run("Cost budget test")
    assert res_cost.run.status == "budget_exceeded"
    assert res_cost.run.total_turns == 1


def test_agent_runner_cancellation_and_llm_failure() -> None:
    tools = StubToolProvider(files={"a.py": "x = 1\n"})

    # Cancellation before turn 2
    turns_seen = 0

    def cancel_after_one() -> bool:
        return turns_seen >= 1

    def on_event(ev: RunEvent) -> None:
        nonlocal turns_seen
        if ev.event_type == "turn_started":
            turns_seen += 1

    llm = ScriptedMockLLM([{"tool": "list_files", "args": {}}, {"final": "never"}])
    runner = AgentRunner(llm=llm, tools=tools, on_event=on_event, cancel_check=cancel_after_one)
    cancelled = runner.run("Cancel me")
    assert cancelled.run.status == "cancelled"
    assert cancelled.run.total_turns == 1

    # Terminal LLMError mid-run
    class FailingLLM:
        model = "deepseek-chat"

        def chat(
            self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
        ) -> LLMResponse:
            raise LLMError("service down")

    failed_events: list[RunEvent] = []
    fail_runner = AgentRunner(llm=FailingLLM(), tools=tools, on_event=failed_events.append)
    failed = fail_runner.run("Fail gracefully")
    assert failed.run.status == "failed"
    assert "service down" in failed.run.final_answer
    assert any(s.step_type == "llm_call" and not s.ok for s in failed.steps)
    assert failed_events[-1].event_type == "run_finished"


def test_agent_runner_baseline_vs_optimized_token_savings_end_to_end(tmp_path: Path) -> None:
    files = {
        f"noise_{i}.py": f"# noise {i}\n" + (f"def noise_{i}(v):\n    return v + {i}\n" * 80)
        for i in range(1, 6)
    }
    files["target.py"] = "def target():\n    return 'bug'\n"

    script_template = [
        {"tool": "read_file", "args": {"path": "noise_1.py"}},
        {"tool": "read_file", "args": {"path": "noise_2.py"}},
        {"tool": "read_file", "args": {"path": "noise_3.py"}},
        {"tool": "read_file", "args": {"path": "noise_4.py"}},
        {"tool": "read_file", "args": {"path": "noise_5.py"}},
        {"tool": "read_file", "args": {"path": "target.py"}},
        {
            "tool": "replace_in_file",
            "args": {"path": "target.py", "old": "'bug'", "new": "'fixed'"},
        },
        {"final": "Done."},
    ]

    with SQLiteTraceStore(tmp_path / "compare.db") as store:
        base_runner = AgentRunner(
            llm=ScriptedMockLLM(script_template, model="deepseek-chat"),
            tools=StubToolProvider(files),
            context_strategy=BaselineContextStrategy(),
            trace_store=store,
            token_budget=6000,
        )
        opt_runner = AgentRunner(
            llm=ScriptedMockLLM(script_template, model="deepseek-chat"),
            tools=StubToolProvider(files),
            context_strategy=OptimizedContextStrategy(),
            trace_store=store,
            token_budget=6000,
        )

        base_detail = base_runner.run("Fix target.py", workspace=tmp_path)
        opt_detail = opt_runner.run("Fix target.py", workspace=tmp_path)

        assert base_detail.run.status == "completed"
        assert opt_detail.run.status == "completed"
        assert opt_detail.run.prompt_tokens < base_detail.run.prompt_tokens
        assert any(s.step_type == "context_compact" for s in opt_detail.steps)

        comp = store.get_strategy_comparison()
        assert comp["token_savings_rate"] > 0.25
        assert comp["cost_savings_rate"] > 0.25
