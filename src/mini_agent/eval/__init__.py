"""Offline benchmark fixtures, deterministic evaluation runner and reports."""

from mini_agent.eval.mock_solver import (
    OFFLINE_SIMULATION_DETAIL,
    OFFLINE_SIMULATION_NOTE,
    EvalMockLLM,
    SimulationPlan,
    make_mock_llm,
)
from mini_agent.eval.reporter import EvalReporter, ReportPaths
from mini_agent.eval.runner import (
    EvalRunner,
    EvalRunnerError,
    EvalTaskOutcome,
    EvalTaskRequest,
    GradeOutcome,
    apply_gold_patch,
    apply_unified_diff,
    copy_workspace,
    default_runner,
    grade_workspace,
    percentile,
)
from mini_agent.eval.tasks import (
    CATEGORY_ORDER,
    EXPECTED_TASK_COUNT,
    TaskCase,
    TaskFixtureError,
    default_tasks,
    get_task,
    load_tasks,
    select_tasks,
    tasks_by_category,
)

__all__ = [
    "CATEGORY_ORDER",
    "EXPECTED_TASK_COUNT",
    "OFFLINE_SIMULATION_DETAIL",
    "OFFLINE_SIMULATION_NOTE",
    "EvalMockLLM",
    "EvalReporter",
    "EvalRunner",
    "EvalRunnerError",
    "EvalTaskOutcome",
    "EvalTaskRequest",
    "GradeOutcome",
    "ReportPaths",
    "SimulationPlan",
    "TaskCase",
    "TaskFixtureError",
    "apply_gold_patch",
    "apply_unified_diff",
    "copy_workspace",
    "default_runner",
    "default_tasks",
    "get_task",
    "grade_workspace",
    "load_tasks",
    "make_mock_llm",
    "percentile",
    "select_tasks",
    "tasks_by_category",
]
