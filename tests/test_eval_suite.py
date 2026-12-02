"""Hard acceptance tests for the 30-task offline evaluation suite.

The suite proves three things instead of trusting fixture authors:

1. every buggy workspace fails *all* of its hidden tests;
2. applying ``gold.patch`` makes *all* hidden tests pass;
3. the deterministic mock runner produces a measurable baseline/optimized
   difference in long-context tasks and writes self-contained reports.
"""

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from mini_agent.eval import (
    CATEGORY_ORDER,
    EXPECTED_TASK_COUNT,
    EvalMockLLM,
    EvalReporter,
    EvalRunner,
    EvalRunnerError,
    EvalTaskOutcome,
    SimulationPlan,
    TaskFixtureError,
    apply_gold_patch,
    copy_workspace,
    default_tasks,
    grade_workspace,
    load_tasks,
    percentile,
    select_tasks,
)
from mini_agent.eval.mock_solver import visible_reads
from mini_agent.eval.runner import LocalToolExecutor, parse_pytest_counts
from mini_agent.llm import LLMClient
from mini_agent.schemas import EvalConfig, EvalTaskResult

TASKS = load_tasks()
TASKS_BY_ID = {task.task_id: task for task in TASKS}
LONG_TASK_IDS = {"T19", "T20", "T21", "T22", "T23", "T24"}


# ---------------------------------------------------------------------------
# fixture integrity
# ---------------------------------------------------------------------------


def test_suite_has_thirty_tasks_with_balanced_categories() -> None:
    assert len(TASKS) == EXPECTED_TASK_COUNT
    assert [task.task_id for task in TASKS] == [f"T{number:02d}" for number in range(1, 31)]
    for category in CATEGORY_ORDER:
        matching = [task for task in TASKS if task.category == category]
        assert len(matching) == 6, category
    difficulties = {task.difficulty for task in TASKS}
    assert difficulties == {"easy", "medium", "hard"}


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_task_metadata_and_paths_are_complete(task: object) -> None:
    case = task
    assert isinstance(case.prompt, str) and len(case.prompt) > 60
    assert case.files, case.task_id
    assert case.changed_files, case.task_id
    assert case.hidden_tests.exists()
    assert case.gold_patch.is_file() and case.gold_patch.stat().st_size > 0
    for relative in case.files:
        assert (case.workspace_dir / relative).is_file(), relative
    for relative, content in case.solution_files.items():
        assert content != case.read_workspace_file(relative), relative
    assert case.token_budget > 0
    assert case.max_turns > 0
    assert case.probe_files
    assert case.clue_files
    assert case.clue_tokens
    for clue_file in case.clue_files:
        assert clue_file in case.probe_files
        content = case.read_workspace_file(clue_file)
        assert any(token in content for token in case.clue_tokens), clue_file


def test_long_context_fixtures_are_large_enough_to_exercise_compaction() -> None:
    for task_id in LONG_TASK_IDS:
        case = TASKS_BY_ID[task_id]
        total_characters = sum(len(case.read_workspace_file(path)) for path in case.files)
        assert 20_000 <= total_characters <= 35_000, (task_id, total_characters)
        assert len(case.files) >= 12
        assert len(case.probe_files) >= 8
        assert case.token_budget <= 5000


def test_non_long_fixtures_stay_small_and_fast() -> None:
    for task in TASKS:
        if task.task_id in LONG_TASK_IDS:
            continue
        total_characters = sum(len(task.read_workspace_file(path)) for path in task.files)
        assert total_characters < 8000, (task.task_id, total_characters)


def test_select_tasks_and_unknown_ids() -> None:
    selected = select_tasks(["T03", "T01"])
    assert [task.task_id for task in selected] == ["T01", "T03"]
    assert len(select_tasks([])) == EXPECTED_TASK_COUNT
    with pytest.raises(TaskFixtureError):
        select_tasks(["T99"])


# ---------------------------------------------------------------------------
# hard fixture validation: buggy 100% fail, gold 100% pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_initial_workspace_fails_every_hidden_test(task: object, tmp_path: Path) -> None:
    case = task
    workspace = copy_workspace(case, tmp_path / "workspace")
    outcome = grade_workspace(case, workspace)
    assert outcome.tests_total > 0, outcome.output[-1000:]
    assert outcome.tests_passed == 0, outcome.output[-1000:]
    assert outcome.passed is False


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_gold_patch_passes_every_hidden_test(task: object, tmp_path: Path) -> None:
    case = task
    workspace = copy_workspace(case, tmp_path / "workspace")
    changed = apply_gold_patch(workspace, case.gold_patch)
    assert changed >= 1
    outcome = grade_workspace(case, workspace)
    assert outcome.tests_total > 0, outcome.output[-1000:]
    assert outcome.tests_passed == outcome.tests_total, outcome.output[-1000:]
    assert outcome.passed is True


def test_gold_patch_rejects_context_mismatch(tmp_path: Path) -> None:
    case = TASKS_BY_ID["T01"]
    workspace = copy_workspace(case, tmp_path / "workspace")
    target = workspace / "pagination.py"
    target.write_text(
        target.read_text(encoding="utf-8").replace(
            "start = page * page_size", "start = page * page_size + 1"
        ),
        "utf-8",
    )
    with pytest.raises(EvalRunnerError):
        apply_gold_patch(workspace, case.gold_patch)


# ---------------------------------------------------------------------------
# context-aware mock solver
# ---------------------------------------------------------------------------


def _tool_context(task_id: str, include_clues: bool) -> list[dict[str, object]]:
    case = TASKS_BY_ID[task_id]
    messages: list[dict[str, object]] = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": case.prompt},
    ]
    for index, probe in enumerate(case.probe_files):
        body = case.read_workspace_file(probe)
        if not include_clues:
            for token in case.clue_tokens:
                body = body.replace(token, "redacted")
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call-{index}",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": probe}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call-{index}",
                "content": f"[read_file] {probe}\n{body}",
            }
        )
    return messages


def test_mock_solver_implements_llm_client_protocol() -> None:
    llm = EvalMockLLM(SimulationPlan.from_task(TASKS_BY_ID["T01"]))
    assert isinstance(llm, LLMClient)


def test_mock_solver_decides_from_the_context_it_actually_receives() -> None:
    plan = SimulationPlan.from_task(TASKS_BY_ID["T19"])
    tools = LocalToolExecutor(TASKS_BY_ID["T19"].workspace_dir).schemas()

    retaining = EvalMockLLM(plan)
    response = retaining.chat(_tool_context("T19", include_clues=True), tools)
    assert [call.name for call in response.tool_calls] == ["write_file"]
    assert visible_reads(
        "\n".join(str(message.get("content", "")) for message in _tool_context("T19", True))
    ) == set(plan.probe_files)

    losing = EvalMockLLM(plan)
    response = losing.chat(_tool_context("T19", include_clues=False), tools)
    assert [call.name for call in response.tool_calls] == ["read_file"]
    assert response.tool_calls[0].arguments["path"] in plan.clue_files


def test_mock_solver_reports_zero_cost_for_mock_mode() -> None:
    llm = EvalMockLLM(SimulationPlan.from_task(TASKS_BY_ID["T01"]))
    response = llm.chat(_tool_context("T01", include_clues=True), None)
    assert response.usage.estimated_cost_usd == 0.0
    assert response.usage.total_tokens > 0


# ---------------------------------------------------------------------------
# runner, A/B comparison and reports
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def comparison_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, Path]:
    output = tmp_path_factory.mktemp("comparison")
    runner = EvalRunner(
        EvalConfig(
            mode="mock",
            model="mock",
            strategy="baseline",
            task_ids=["T01", "T19", "T22", "T25"],
        ),
        reports_dir=output / "reports",
        artifacts_dir=output / "artifacts",
    )
    return runner.run_comparison(), output


def test_single_strategy_run_records_metrics(tmp_path: Path) -> None:
    runner = EvalRunner(
        EvalConfig(mode="mock", model="mock", strategy="optimized", task_ids=["T01"]),
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
    )
    detail = runner.run()
    assert len(detail.results) == 1
    result = detail.results[0]
    assert result.passed is True
    assert result.tests_passed == result.tests_total > 0
    assert result.total_tokens > 0
    assert result.turns > 0
    run = detail.eval_run
    assert run.task_count == 1
    assert run.passed_count == 1
    assert run.pass_rate == 1.0
    assert run.avg_tokens > 0
    assert run.avg_latency_ms >= 0
    assert run.p50_latency_ms == run.p95_latency_ms
    assert run.finished_at is not None


def test_baseline_vs_optimized_comparison_shows_long_context_gain(
    comparison_bundle: tuple[object, Path],
) -> None:
    comparison, _output = comparison_bundle
    baseline = comparison.baseline
    candidate = comparison.candidate
    baseline_results = {result.task_id: result for result in baseline.results}
    candidate_results = {result.task_id: result for result in candidate.results}

    assert candidate.eval_run.pass_rate > baseline.eval_run.pass_rate
    for task_id in ("T19", "T22"):
        assert baseline_results[task_id].passed is False
        assert candidate_results[task_id].passed is True
        assert candidate_results[task_id].turns <= baseline_results[task_id].turns
    assert candidate.eval_run.avg_tokens < baseline.eval_run.avg_tokens
    assert baseline.eval_run.pass_rate < 1.0
    assert candidate.eval_run.pass_rate == 1.0


def test_reports_are_generated_offline_and_self_contained(
    comparison_bundle: tuple[object, Path],
) -> None:
    comparison, output = comparison_bundle
    candidate_run = comparison.candidate.eval_run
    assert candidate_run.report_md_path is not None
    assert candidate_run.report_html_path is not None
    markdown_path = Path(candidate_run.report_md_path)
    html_path = Path(candidate_run.report_html_path)
    assert markdown_path.is_file()
    assert html_path.is_file()
    assert markdown_path.parent == (output / "reports").resolve()
    assert html_path.parent == (output / "reports").resolve()

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Offline Deterministic Simulation" in markdown
    assert "Pass@1" in markdown
    assert "T19" in markdown
    assert "| algorithm |" in markdown

    html = html_path.read_text(encoding="utf-8")
    assert "Offline Deterministic Simulation" in html
    assert "<style>" in html
    assert "<script>" in html
    assert 'id="task-filter"' in html
    assert "T01" in html and "T19" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "<link" not in html
    assert re.search(r"<script[^>]+src=", html) is None
    assert 'data-category="long_context"' in html


def test_reporter_sets_paths_and_handles_missing_task_rows(
    comparison_bundle: tuple[object, Path],
) -> None:
    comparison, output = comparison_bundle
    partial = comparison.model_copy(deep=True)
    partial.candidate.results = [
        result for result in partial.candidate.results if result.task_id != "T01"
    ]
    reporter = EvalReporter(Path(output) / "second_reports")
    paths = reporter.generate(partial)
    assert paths.markdown_path.is_file()
    assert paths.html_path.is_file()
    markdown = paths.markdown_path.read_text(encoding="utf-8")
    assert "| T01 |" in markdown
    assert "- |" in markdown
    assert partial.candidate.eval_run.report_md_path == paths.markdown_path.resolve()
    assert partial.candidate.eval_run.report_html_path == paths.html_path.resolve()


def test_resume_skips_completed_tasks(tmp_path: Path) -> None:
    calls: list[str] = []

    def factory(request: object) -> EvalTaskOutcome:
        calls.append(request.case.task_id)
        return EvalTaskOutcome(
            turns=1,
            prompt_tokens=5,
            completion_tokens=5,
            total_tokens=10,
            duration_ms=1.0,
            final_answer="noop",
        )

    eval_run_id = "resume-eval-run"
    first = EvalRunner(
        EvalConfig(
            mode="mock",
            model="mock",
            strategy="optimized",
            task_ids=["T01", "T02"],
            resume_eval_run_id=eval_run_id,
        ),
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
        runner_factory=factory,
    ).run()
    assert calls == ["T01", "T02"]
    assert len(first.results) == 2

    second_calls: list[str] = []

    def second_factory(request: object) -> EvalTaskOutcome:
        second_calls.append(request.case.task_id)
        return EvalTaskOutcome(turns=1, total_tokens=10, duration_ms=1.0)

    second = EvalRunner(
        EvalConfig(
            mode="mock",
            model="mock",
            strategy="optimized",
            task_ids=["T01", "T02"],
            resume_eval_run_id=eval_run_id,
        ),
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
        runner_factory=second_factory,
    ).run()
    assert second_calls == []
    assert [result.task_id for result in second.results] == ["T01", "T02"]
    assert second.eval_run.eval_run_id == eval_run_id
    checkpoint = tmp_path / "artifacts" / eval_run_id / "checkpoint.json"
    assert checkpoint.is_file()
    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert [item["task_id"] for item in payload["results"]] == ["T01", "T02"]


def test_live_mode_uses_injected_runner_factory(tmp_path: Path) -> None:
    calls: list[str] = []

    def factory(request: object) -> EvalTaskOutcome:
        calls.append(request.mode)
        return EvalTaskOutcome(turns=2, total_tokens=42, duration_ms=3.0)

    runner = EvalRunner(
        EvalConfig(mode="live", model="mock-live", task_ids=["T02"]),
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
        runner_factory=factory,
    )
    detail = runner.run()
    assert calls == ["live"]
    assert detail.eval_run.mode == "live"
    assert detail.eval_run.model == "mock-live"


@pytest.mark.skipif(
    importlib.util.find_spec("mini_agent.llm.openai_compat") is not None,
    reason="Pkg 2 live client is installed in this integration tree",
)
def test_live_mode_without_pkg2_or_factory_raises_clear_error(tmp_path: Path) -> None:
    runner = EvalRunner(
        EvalConfig(mode="live", task_ids=["T01"]),
        reports_dir=tmp_path / "reports",
        artifacts_dir=tmp_path / "artifacts",
    )
    with pytest.raises(EvalRunnerError, match="runner_factory|Pkg 2"):
        runner.run()


def test_grade_outcome_records_failure_details(tmp_path: Path) -> None:
    case = TASKS_BY_ID["T01"]
    workspace = copy_workspace(case, tmp_path / "workspace")
    outcome = grade_workspace(case, workspace)
    assert outcome.failed_tests == outcome.tests_total
    assert outcome.exit_code != 0


def test_comparison_report_marks_live_mode(tmp_path: Path) -> None:
    task = TASKS_BY_ID["T01"]
    result = EvalTaskResult(
        eval_run_id="live-run",
        task_id=task.task_id,
        category=task.category,
        difficulty=task.difficulty,
        passed=True,
        tests_passed=5,
        tests_total=5,
        total_tokens=100,
        duration_ms=10,
    )
    from mini_agent.schemas import EvalComparison, EvalRunDetail, EvalRunRecord

    baseline_run = EvalRunRecord(
        eval_run_id="live-run",
        name="live",
        mode="live",
        model="deepseek-chat",
        strategy="baseline",
        task_count=1,
        passed_count=1,
        pass_rate=1.0,
    )
    candidate_run = baseline_run.model_copy(update={"strategy": "optimized"})
    comparison = EvalComparison(
        baseline=EvalRunDetail(eval_run=baseline_run, results=[result]),
        candidate=EvalRunDetail(
            eval_run=candidate_run,
            results=[result.model_copy(update={"eval_run_id": "live-run"})],
        ),
    )
    paths = EvalReporter(tmp_path, timestamp=None).generate(comparison)
    markdown = paths.markdown_path.read_text(encoding="utf-8")
    html = paths.html_path.read_text(encoding="utf-8")
    assert "Live LLM" in markdown and "Offline Deterministic" not in markdown
    assert "Live LLM" in html and "http://" not in html and "https://" not in html


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------


def test_percentile_and_pytest_count_parsing() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([7.0], 95) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
    counts = parse_pytest_counts("3 passed, 1 failed, 1 error, 2 skipped in 0.12s")
    assert counts == {
        "passed": 3,
        "failed": 1,
        "errors": 1,
        "skipped": 2,
        "xfailed": 0,
        "xpassed": 0,
    }
    assert sum(parse_pytest_counts("").values()) == 0


def test_local_tool_executor_blocks_path_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").write_text("a", encoding="utf-8")
    executor = LocalToolExecutor(workspace)
    blocked = executor.call("read_file", {"path": "../outside.txt"})
    assert blocked.ok is False
    assert blocked.error
    read = executor.call("read_file", {"path": "a.txt"})
    assert read.ok is True and read.content.startswith("[read_file] a.txt")


def test_default_tasks_is_cached_copy() -> None:
    first = default_tasks()
    second = default_tasks()
    assert first == second
    first.clear()
    assert len(default_tasks()) == EXPECTED_TASK_COUNT


def _ids(tasks: Sequence[object]) -> list[str]:
    return [task.task_id for task in tasks]
