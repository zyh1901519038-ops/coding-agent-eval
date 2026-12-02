"""Offline contract examples for independent Pkg 1–4 implementations."""

import json
from inspect import signature
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from mini_agent import schemas as s
from mini_agent.config import Settings
from mini_agent.context import ContextStrategy
from mini_agent.llm import LLMClient, LLMResponse
from mini_agent.sandbox import SandboxBackend
from mini_agent.tools import ToolProvider
from mini_agent.trace import TraceStoreProtocol, estimate_cost_usd, estimate_tokens


def examples() -> list[BaseModel]:
    run = s.RunRecord(
        run_id="run-1",
        task="修复分页",
        workspace=Path("fixture"),
        strategy="optimized",
        model="mock",
        sandbox_mode="native-win32",
        eval_run_id="ab-1",
        eval_task_id="T01",
    )
    spec = s.ToolSpec(
        name="ast_outline",
        description="List symbols",
        read_only=True,
        source="mcp:code",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    call = s.ToolCallRecord(id="call-1", name=spec.name, arguments={"path": "page.py"})
    result = s.ToolResult(ok=True, content="paginate()")
    usage = s.TokenUsage(prompt_tokens=9, completion_tokens=2, cached_tokens=3)
    event = s.RunEvent(
        run_id=run.run_id,
        turn=1,
        event_type="tool_finished",
        payload={"call_id": call.id, "result": result.model_dump(mode="json")},
    )
    step = s.StepRecord(
        run_id=run.run_id,
        turn=1,
        step_type="mcp_call",
        tool_name=spec.name,
        tool_source=spec.source,
        arguments_json=call.arguments,
        result_full=result.content,
    )
    diff = s.FileDiff(
        run_id=run.run_id,
        file_path="page.py",
        change_type="modified",
        original_content=b"x = 0\r\n",
        new_content=b"x = 1\r\n",
        additions=1,
        deletions=1,
        unified_diff="@@ -1 +1 @@\n-x = 0\n+x = 1\n",
    )
    task = s.BenchmarkTask(
        task_id="T01",
        title="Pagination",
        description=run.task,
        category="algorithm",
        difficulty="easy",
        workspace_dir=Path("buggy"),
        hidden_tests=Path("hidden/tests.py"),
        gold_patch=Path("gold.patch"),
    )
    summary = s.EvalRunRecord(
        eval_run_id="ab-1",
        name="A/B",
        mode="mock",
        model="mock",
        strategy="optimized",
        task_count=1,
        passed_count=1,
        pass_rate=1.0,
        p50_latency_ms=8,
        p95_latency_ms=8,
    )
    grade = s.EvalTaskResult(
        eval_run_id=summary.eval_run_id,
        task_id=task.task_id,
        category=task.category,
        difficulty=task.difficulty,
        run_id=run.run_id,
        passed=True,
        tests_passed=2,
        tests_total=2,
    )
    detail = s.EvalRunDetail(eval_run=summary, results=[grade])
    reference = s.EvalRunRecord(name="Reference", mode="mock", model="mock", strategy="baseline")
    return [
        event,
        usage,
        spec,
        call,
        result,
        s.ExecResult(exit_code=1, stderr="test failed", duration_ms=8.5),
        s.SandboxPolicy(timeout_s=12, memory_limit_mb=256),
        s.WorkingMemory(modified_files=["page.py"], key_symbols=["paginate"]),
        s.ContextMetrics(raw_tokens=30, sent_tokens=9, saved_tokens=21, folded_count=1),
        diff,
        run,
        step,
        s.RunFinishUpdate(status="completed", total_turns=1, final_answer="已修复"),
        s.RunDetail(run=run, steps=[step], diffs=[diff]),
        task,
        s.EvalConfig(task_ids=[task.task_id], resume_eval_run_id=summary.eval_run_id),
        grade,
        summary,
        detail,
        s.EvalComparison(baseline=s.EvalRunDetail(eval_run=reference), candidate=detail),
        LLMResponse(content="查看符号", tool_calls=[call], usage=usage),
    ]


@pytest.mark.parametrize("record", examples(), ids=lambda record: type(record).__name__)
def test_model_round_trip(record: BaseModel) -> None:
    model = type(record)
    assert model.model_validate_json(record.model_dump_json()) == record
    assert model.model_validate(record.model_dump(mode="json")) == record
    assert model.model_json_schema()["type"] == "object"


def test_all_public_schemas_have_examples() -> None:
    public_models = {
        obj
        for name, obj in vars(s).items()
        if not name.startswith("_")
        and isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == s.__name__
    }
    assert {type(example) for example in examples()} == public_models | {LLMResponse}


@pytest.fixture
def clean_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in [
        *Settings.model_fields,
        "DEEPSEEK_API_KEY",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
    ]:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


def test_settings_defaults(clean_settings: None) -> None:
    settings = Settings()
    assert settings.api_key is None
    assert settings.base_url == "https://api.deepseek.com/v1"
    assert settings.model == "deepseek-chat"
    assert settings.db_path == Path("data/mini_agent.db")
    assert settings.reports_dir == Path("reports")
    assert settings.sandbox_policy == s.SandboxPolicy(
        timeout_s=20,
        memory_limit_mb=512,
        allow_network=False,
    )


def test_api_key_fallback(clean_settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    for alias in ("OPENAI_API_KEY", "LLM_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(alias, f"example-{alias}")
        settings = Settings()
        assert settings.api_key.get_secret_value() == f"example-{alias}"
        assert f"example-{alias}" not in settings.model_dump_json()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    assert Settings().api_key.get_secret_value() == "example-LLM_API_KEY"


def test_settings_source_precedence(clean_settings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text(
        "DEEPSEEK_API_KEY=from-file\nLLM_MODEL=file-model\nLLM_BASE_URL=http://localhost/v1\n"
        "DB_PATH=data/测试.db\nSANDBOX_TIMEOUT_S=5\nSANDBOX_MEMORY_LIMIT_MB=256\n",
        encoding="utf-8",
    )
    file_settings = Settings()
    assert file_settings.api_key.get_secret_value() == "from-file"
    assert file_settings.model == "file-model"
    assert file_settings.base_url == "http://localhost/v1"
    assert file_settings.db_path == Path("data/测试.db")
    assert file_settings.sandbox_policy == s.SandboxPolicy(timeout_s=5, memory_limit_mb=256)
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    assert Settings().api_key.get_secret_value() == "from-environment"
    assert Settings().model == "env-model"
    overridden = Settings(api_key="from-cli", model="cli-model")
    assert overridden.api_key.get_secret_value() == "from-cli"
    assert overridden.model == "cli-model"


@pytest.mark.parametrize(("text", "tokens"), [("", 0), ("hello", 2), ("中文", 2), ("中文abcd", 3)])
def test_estimate_tokens(text: str, tokens: int) -> None:
    assert estimate_tokens(text) == tokens


@pytest.mark.parametrize(
    ("model", "expected"), [("deepseek-chat", 1.12), ("gpt-4o-mini", 1.35), ("mock", 0.0)]
)
def test_estimate_cost(model: str, expected: float) -> None:
    assert estimate_cost_usd(model, 1_000_000, 2_000_000) == pytest.approx(expected)
    assert estimate_cost_usd(model, 0, 0) == 0


def test_pricing_rejects_unpriced_models_and_negative_counts() -> None:
    with pytest.raises(KeyError):
        estimate_cost_usd("unlisted", 100, 0)
    with pytest.raises(ValueError):
        estimate_cost_usd("mock", 0, -1)


def test_usage_totals() -> None:
    assert s.TokenUsage(prompt_tokens=2, completion_tokens=4, cached_tokens=1).total_tokens == 6
    with pytest.raises(ValidationError):
        s.TokenUsage(prompt_tokens=2, total_tokens=1)
    with pytest.raises(ValidationError):
        s.TokenUsage(prompt_tokens=2, cached_tokens=3)


def test_diff_distinguishes_absence_empty_and_binary() -> None:
    for kind, old, new in [
        ("added", None, b""),
        ("modified", b"", b"\xff\x00\r\n"),
        ("deleted", b"\xff", None),
    ]:
        diff = s.FileDiff(
            file_path="data.bin",
            change_type=kind,
            unified_diff="",
            original_content=old,
            new_content=new,
        )
        assert s.FileDiff.model_validate_json(diff.model_dump_json()) == diff
    assert json.loads(diff.model_dump_json())["original_content"] == "/w=="


def test_protocol_imports_and_call_shapes() -> None:
    # Bind representative cross-package calls to catch renamed parameters or new required inputs.
    signature(LLMClient.chat).bind(None, messages=[])
    signature(SandboxBackend.exec).bind(None, argv=["pytest"], cwd=Path("."))
    signature(ToolProvider.list_specs).bind(None)
    signature(ToolProvider.openai_schemas).bind(None)
    signature(ToolProvider.call).bind(None, name="read_file", arguments={})
    signature(ContextStrategy.build).bind(
        None, messages=[], memory=s.WorkingMemory(), token_budget=1
    )
    for method, params in {
        "create_run": ["run"],
        "append_step": ["step"],
        "save_diffs": ["run_id", "diffs"],
        "finish_run": ["run_id", "summary"],
        "list_runs": ["limit", "strategy"],
        "get_run_detail": ["run_id"],
        "save_eval_run": ["eval_run", "results"],
        "list_eval_runs": [],
        "get_eval_detail": ["eval_run_id"],
        "export_run_jsonl": ["run_id", "out_path"],
    }.items():
        assert list(signature(getattr(TraceStoreProtocol, method)).parameters) == ["self", *params]
