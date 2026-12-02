"""Registry for the 30 offline benchmark fixtures shipped with the B1 eval suite.

A fixture directory contains four things and nothing generated at runtime::

    fixtures/T01/
        task.json          # title, prompt, category, difficulty and mock plan
        workspace/         # the buggy files copied into the agent workspace
        hidden/            # grader tests copied only after the agent finishes
        solution/          # corrected files used to build gold.patch
        gold.patch         # unified diff proving the fixture is solvable

``BenchmarkTask`` (frozen in :mod:`mini_agent.schemas`) only carries the paths
needed by storage and the web console.  The richer in-memory :class:`TaskCase`
keeps the prompt, probe order and reference solution used by the offline
deterministic simulation without extending the frozen contract.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from mini_agent.schemas import BenchmarkTask, Category, Difficulty

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EXPECTED_TASK_COUNT = 30
CATEGORY_ORDER: tuple[Category, ...] = (
    "algorithm",
    "parser",
    "multi_file",
    "long_context",
    "testing",
)
TASKS_PER_CATEGORY = 6
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")
DEFAULT_TOKEN_BUDGET = 6000
DEFAULT_MAX_TURNS = 12


class TaskFixtureError(RuntimeError):
    """A benchmark fixture is missing, malformed or internally inconsistent."""


@dataclass(frozen=True)
class TaskCase:
    """One loaded fixture plus the metadata used by the offline mock solver."""

    benchmark: BenchmarkTask
    prompt: str
    files: tuple[str, ...]
    solution_files: Mapping[str, str]
    probe_files: tuple[str, ...]
    clue_files: tuple[str, ...]
    clue_tokens: tuple[str, ...]
    token_budget: int = DEFAULT_TOKEN_BUDGET
    max_turns: int = DEFAULT_MAX_TURNS
    run_tests: bool = False

    @property
    def task_id(self) -> str:
        """Stable identifier, for example ``T01``."""
        return self.benchmark.task_id

    @property
    def title(self) -> str:
        """Human readable fixture title."""
        return self.benchmark.title

    @property
    def category(self) -> Category:
        """One of the five benchmark categories."""
        return self.benchmark.category

    @property
    def difficulty(self) -> Difficulty:
        """Easy, medium or hard."""
        return self.benchmark.difficulty

    @property
    def workspace_dir(self) -> Path:
        """Directory copied to the isolated per-task workspace."""
        return self.benchmark.workspace_dir

    @property
    def hidden_tests(self) -> Path:
        """Grader test file or directory, never copied into the agent workspace."""
        return self.benchmark.hidden_tests

    @property
    def gold_patch(self) -> Path:
        """Unified diff turning the buggy workspace into the reference solution."""
        return self.benchmark.gold_patch

    @property
    def changed_files(self) -> tuple[str, ...]:
        """Workspace-relative paths the reference solution touches."""
        return tuple(self.solution_files)

    def read_workspace_file(self, relative_path: str) -> str:
        """Read one original fixture file with UTF-8 decoding."""
        return read_text(self.workspace_dir / relative_path)

    def benchmark_task(self) -> BenchmarkTask:
        """Return the frozen schema record consumed by storage and the web API."""
        return self.benchmark


def read_text(path: Path) -> str:
    """Read UTF-8 text while normalising CRLF fixtures to LF."""
    try:
        return path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except OSError as exc:  # pragma: no cover - defensive, exercises on missing files
        raise TaskFixtureError(f"cannot read fixture file {path}: {exc}") from exc


def load_tasks(fixtures_dir: Path | str = FIXTURES_DIR) -> list[TaskCase]:
    """Load and validate every fixture, returning them in task-id order.

    The default suite must contain exactly ``T01``..``T30``.  Calling this with
    an explicit directory is supported for tooling, but it still has to contain
    a full consistent suite so evaluation results stay comparable.
    """
    root = Path(fixtures_dir).resolve()
    if not root.is_dir():
        raise TaskFixtureError(f"fixture directory does not exist: {root}")
    task_dirs = sorted(
        path for path in root.iterdir() if path.is_dir() and (path / "task.json").is_file()
    )
    if not task_dirs:
        raise TaskFixtureError(f"no task fixtures found under {root}")
    cases = [_load_task(path) for path in task_dirs]
    ids = [case.task_id for case in cases]
    duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if duplicates:
        raise TaskFixtureError(f"duplicate task ids: {', '.join(duplicates)}")
    expected_ids = {f"T{number:02d}" for number in range(1, EXPECTED_TASK_COUNT + 1)}
    missing = sorted(expected_ids - set(ids))
    unexpected = sorted(set(ids) - expected_ids)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected {', '.join(unexpected)}")
        raise TaskFixtureError("fixture suite is incomplete: " + "; ".join(details))
    return cases


@lru_cache(maxsize=1)
def _cached_tasks(root: str) -> tuple[TaskCase, ...]:
    return tuple(load_tasks(root))


def default_tasks() -> list[TaskCase]:
    """Return a cached copy of the bundled 30-task suite."""
    return list(_cached_tasks(str(FIXTURES_DIR)))


def get_task(task_id: str, tasks: Sequence[TaskCase] | None = None) -> TaskCase:
    """Look up one task by id, raising :class:`TaskFixtureError` when unknown."""
    for case in tasks if tasks is not None else default_tasks():
        if case.task_id == task_id:
            return case
    raise TaskFixtureError(f"unknown task id: {task_id}")


def select_tasks(
    task_ids: Sequence[str], tasks: Sequence[TaskCase] | None = None
) -> list[TaskCase]:
    """Filter the suite by ids while preserving the canonical suite order.

    An empty ``task_ids`` selects every task.  Unknown ids raise immediately so
    CLI typos never silently turn into a shorter evaluation.
    """
    available = list(tasks) if tasks is not None else default_tasks()
    if not task_ids:
        return available
    requested = set(task_ids)
    known = {case.task_id for case in available}
    unknown = sorted(requested - known)
    if unknown:
        raise TaskFixtureError(f"unknown task ids: {', '.join(unknown)}")
    return [case for case in available if case.task_id in requested]


def tasks_by_category(tasks: Sequence[TaskCase] | None = None) -> dict[Category, list[TaskCase]]:
    """Group tasks by category in the canonical report order."""
    grouped: dict[Category, list[TaskCase]] = {category: [] for category in CATEGORY_ORDER}
    for case in tasks if tasks is not None else default_tasks():
        grouped[case.category].append(case)
    return grouped


def _load_task(task_dir: Path) -> TaskCase:
    meta_path = task_dir / "task.json"
    try:
        meta = json.loads(read_text(meta_path))
    except json.JSONDecodeError as exc:
        raise TaskFixtureError(f"invalid JSON in {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise TaskFixtureError(f"{meta_path} must contain a JSON object")

    task_id = _required_str(meta, "task_id", task_dir)
    if task_dir.name != task_id:
        raise TaskFixtureError(f"{task_dir} must be named after its task id {task_id}")
    title = _required_str(meta, "title", task_dir)
    prompt = _required_str(meta, "prompt", task_dir)
    category = _required_str(meta, "category", task_dir)
    difficulty = _required_str(meta, "difficulty", task_dir)
    if category not in CATEGORY_ORDER:
        raise TaskFixtureError(f"{task_id}: unsupported category {category!r}")
    if difficulty not in DIFFICULTIES:
        raise TaskFixtureError(f"{task_id}: unsupported difficulty {difficulty!r}")

    workspace = (task_dir / "workspace").resolve()
    if not workspace.is_dir():
        raise TaskFixtureError(f"{task_id}: missing workspace directory")
    files = tuple(
        sorted(
            path.relative_to(workspace).as_posix()
            for path in workspace.rglob("*")
            if path.is_file()
        )
    )
    if not files:
        raise TaskFixtureError(f"{task_id}: workspace is empty")

    solution_dir = (task_dir / "solution").resolve()
    solution_files = {
        path.relative_to(solution_dir).as_posix(): read_text(path)
        for path in sorted(solution_dir.rglob("*"))
        if path.is_file()
    } if solution_dir.is_dir() else {}
    if not solution_files:
        raise TaskFixtureError(f"{task_id}: solution directory is empty")
    unknown_solution = sorted(set(solution_files) - set(files))
    if unknown_solution:
        raise TaskFixtureError(
            f"{task_id}: solution adds files without a workspace template: {unknown_solution}"
        )
    for relative_path, content in solution_files.items():
        if content == read_text(workspace / relative_path):
            raise TaskFixtureError(f"{task_id}: solution for {relative_path} is unchanged")

    hidden = (task_dir / "hidden").resolve()
    if not hidden.is_dir() or not any(
        path.is_file() and path.suffix == ".py" for path in hidden.rglob("*")
    ):
        raise TaskFixtureError(f"{task_id}: hidden tests are missing")
    gold_patch = (task_dir / "gold.patch").resolve()
    if not gold_patch.is_file() or not read_text(gold_patch).strip():
        raise TaskFixtureError(f"{task_id}: gold.patch is missing or empty")

    probe_files = _str_tuple(meta, "probe_files", task_dir)
    clue_files = _str_tuple(meta, "clue_files", task_dir)
    clue_tokens = _str_tuple(meta, "clue_tokens", task_dir)
    unknown_probes = sorted(set(probe_files) - set(files))
    if unknown_probes:
        raise TaskFixtureError(f"{task_id}: probe files not in workspace: {unknown_probes}")
    if not clue_files or not clue_tokens:
        raise TaskFixtureError(f"{task_id}: clue_files and clue_tokens must not be empty")
    unknown_clues = sorted(set(clue_files) - set(probe_files))
    if unknown_clues:
        raise TaskFixtureError(f"{task_id}: clue files must also be probe files: {unknown_clues}")
    clue_text = "\n".join(read_text(workspace / path) for path in clue_files)
    missing_tokens = [token for token in clue_tokens if token not in clue_text]
    if missing_tokens:
        raise TaskFixtureError(
            f"{task_id}: clue tokens {missing_tokens} do not occur in {clue_files}"
        )

    benchmark = BenchmarkTask(
        task_id=task_id,
        title=title,
        description=prompt,
        category=category,
        difficulty=difficulty,
        workspace_dir=workspace,
        hidden_tests=hidden,
        gold_patch=gold_patch,
    )
    return TaskCase(
        benchmark=benchmark,
        prompt=prompt,
        files=files,
        solution_files=solution_files,
        probe_files=probe_files,
        clue_files=clue_files,
        clue_tokens=clue_tokens,
        token_budget=_positive_int(meta, "token_budget", DEFAULT_TOKEN_BUDGET, task_dir),
        max_turns=_positive_int(meta, "max_turns", DEFAULT_MAX_TURNS, task_dir),
        run_tests=bool(meta.get("run_tests", False)),
    )


def _required_str(meta: Mapping[str, object], key: str, task_dir: Path) -> str:
    value = meta.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TaskFixtureError(f"{task_dir.name}: {key} must be a non-empty string")
    return value


def _str_tuple(meta: Mapping[str, object], key: str, task_dir: Path) -> tuple[str, ...]:
    value = meta.get(key)
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise TaskFixtureError(f"{task_dir.name}: {key} must be a non-empty string list")
    return tuple(value)


def _positive_int(meta: Mapping[str, object], key: str, default: int, task_dir: Path) -> int:
    value = meta.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise TaskFixtureError(f"{task_dir.name}: {key} must be a positive integer")
    return value


__all__ = [
    "CATEGORY_ORDER",
    "DIFFICULTIES",
    "EXPECTED_TASK_COUNT",
    "FIXTURES_DIR",
    "TASKS_PER_CATEGORY",
    "TaskCase",
    "TaskFixtureError",
    "default_tasks",
    "get_task",
    "load_tasks",
    "read_text",
    "select_tasks",
    "tasks_by_category",
]
