"""Shared B1 records exchanged by the runner, storage, evaluators and web API.

IDs are opaque strings. New records get UUIDs and UTC timestamps. Durations are
milliseconds, rates are fractions in [0, 1], and costs are denominated in USD.
"""

from base64 import b64decode, b64encode
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeFloat,
    NonNegativeInt,
    PlainSerializer,
    PositiveInt,
    WithJsonSchema,
    model_validator,
)

StrategyName = Literal["baseline", "optimized"]
EvalMode = Literal["mock", "live"]
Difficulty = Literal["easy", "medium", "hard"]
Category = Literal["algorithm", "parser", "multi_file", "long_context", "testing"]
TerminalStatus = Literal["completed", "failed", "budget_exceeded", "cancelled"]
EventType = Literal[
    "run_started",
    "turn_started",
    "context_compacted",
    "llm_responded",
    "tool_started",
    "tool_finished",
    "diff_updated",
    "run_finished",
]
StepType = Literal["llm_call", "tool_call", "mcp_call", "context_compact", "final"]
JsonObject = dict[str, JsonValue]


def _new_id() -> str:
    return str(uuid4())


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RunEvent(_Record):
    """One event for SSE and JSONL. Turn zero denotes a run-level event."""

    event_id: str = Field(default_factory=_new_id)
    run_id: str
    turn: NonNegativeInt
    event_type: EventType
    timestamp: AwareDatetime = Field(default_factory=_utc_now)
    payload: JsonObject = Field(default_factory=dict)


class TokenUsage(_Record):
    """Usage for a call or aggregate. Cached input is included in prompt tokens."""

    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    total_tokens: NonNegativeInt = 0
    cached_tokens: NonNegativeInt = 0
    estimated_cost_usd: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        total = self.prompt_tokens + self.completion_tokens
        if "total_tokens" not in self.model_fields_set:
            self.total_tokens = total
        if self.total_tokens != total:
            raise ValueError("total_tokens must equal prompt_tokens plus completion_tokens")
        if self.cached_tokens > self.prompt_tokens:
            raise ValueError("cached_tokens cannot exceed prompt_tokens")
        return self


class ToolSpec(_Record):
    """Callable tool schema. Source is 'builtin' or 'mcp:<server>'."""

    name: str
    description: str
    input_schema: JsonObject
    source: str = "builtin"
    read_only: bool = False


class ToolResult(_Record):
    """Tool output for the conversation and trace, with an optional diagnostic."""

    ok: bool
    content: str
    error: str | None = None


class ToolCallRecord(_Record):
    """Normalized LLM function request. The reply echoes id as tool_call_id."""

    id: str
    name: str
    arguments: JsonObject = Field(default_factory=dict)


class ExecResult(_Record):
    """Captured subprocess output. A timeout can occur before an exit code is available."""

    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: NonNegativeFloat = 0.0


class SandboxPolicy(_Record):
    """Resource and network limits for a workspace-bound sandbox."""

    timeout_s: PositiveInt = 20
    memory_limit_mb: PositiveInt = 512
    allow_network: bool = False


class WorkingMemory(_Record):
    """Facts pinned across turns, including test feedback and unsuccessful attempts."""

    modified_files: list[str] = Field(default_factory=list)
    last_test_summary: str = ""
    key_symbols: list[str] = Field(default_factory=list)
    failed_attempts: list[str] = Field(default_factory=list)
    summary: str = ""


class ContextMetrics(_Record):
    """Per-turn input estimates and counts of observations folded and turns summarized."""

    raw_tokens: NonNegativeInt = 0
    sent_tokens: NonNegativeInt = 0
    saved_tokens: NonNegativeInt = 0
    folded_count: NonNegativeInt = 0
    summarized_turns: NonNegativeInt = 0


def _decode_snapshot(value: object) -> object:
    if isinstance(value, str):
        return b64decode(value, validate=True)
    return value


_Snapshot = Annotated[
    bytes,
    BeforeValidator(_decode_snapshot),
    PlainSerializer(lambda value: b64encode(value).decode("ascii"), str, when_used="json"),
    WithJsonSchema({"type": "string", "contentEncoding": "base64"}),
]


class FileDiff(_Record):
    """Workspace-relative path and unified diff. Snapshots are bytes (base64 in JSON).

    None denotes an absent file. Empty bytes denote a present, empty file.
    The diff manager can leave run_id unset until the store attaches the diff.
    """

    diff_id: str = Field(default_factory=_new_id)
    run_id: str | None = None
    file_path: str
    change_type: Literal["added", "modified", "deleted"]
    additions: NonNegativeInt = 0
    deletions: NonNegativeInt = 0
    unified_diff: str
    original_content: _Snapshot | None
    new_content: _Snapshot | None

    @model_validator(mode="after")
    def _check_snapshots(self) -> Self:
        if (self.original_content is None) != (self.change_type == "added"):
            raise ValueError("original_content is absent exactly when a file is added")
        if (self.new_content is None) != (self.change_type == "deleted"):
            raise ValueError("new_content is absent exactly when a file is deleted")
        return self


class _RunTotals(TokenUsage):
    duration_ms: NonNegativeFloat = 0.0
    total_turns: NonNegativeInt = 0
    final_answer: str = ""


class RunRecord(_RunTotals):
    """Run header and cumulative usage, optionally linked to one benchmark task."""

    run_id: str = Field(default_factory=_new_id)
    task: str
    workspace: Path
    strategy: StrategyName
    model: str
    sandbox_mode: str
    status: Literal["running"] | TerminalStatus = "running"
    started_at: AwareDatetime = Field(default_factory=_utc_now)
    finished_at: AwareDatetime | None = None
    eval_run_id: str | None = None
    eval_task_id: str | None = None


class StepRecord(_Record):
    """One trace row. arguments_json is a JSON object in Python and on the wire."""

    step_id: str = Field(default_factory=_new_id)
    run_id: str
    turn: NonNegativeInt
    step_type: StepType
    thought: str | None = None
    tool_name: str | None = None
    tool_source: str | None = None
    arguments_json: JsonObject = Field(default_factory=dict)
    result_preview: str | None = None
    result_full: str | None = None
    ok: bool = True
    error_msg: str | None = None
    latency_ms: NonNegativeFloat = 0.0
    prompt_tokens: NonNegativeInt = 0
    completion_tokens: NonNegativeInt = 0
    context_raw_tokens: NonNegativeInt = 0
    context_sent_tokens: NonNegativeInt = 0
    context_saved_tokens: NonNegativeInt = 0
    context_folded_count: NonNegativeInt = 0
    context_summarized_turns: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0
    created_at: AwareDatetime = Field(default_factory=_utc_now)


class RunFinishUpdate(_RunTotals):
    """Final values written to a run header when it reaches a terminal status."""

    status: TerminalStatus
    finished_at: AwareDatetime = Field(default_factory=_utc_now)


class RunDetail(_Record):
    """Header, chronological trace steps and per-file changes for a single run."""

    run: RunRecord
    steps: list[StepRecord] = Field(default_factory=list)
    diffs: list[FileDiff] = Field(default_factory=list)


class BenchmarkTask(_Record):
    """One fixture. Only workspace_dir is copied into the agent's workspace.

    Paths are absolute or relative to the task manifest. hidden_tests points to
    the grader and gold_patch points to a reference patch outside the workspace.
    """

    task_id: str
    title: str
    description: str
    category: Category
    difficulty: Difficulty
    workspace_dir: Path
    hidden_tests: Path
    gold_patch: Path


class EvalConfig(_Record):
    """Settings for one evaluation. An empty task_ids list selects the whole suite."""

    mode: EvalMode = "mock"
    model: str = "deepseek-chat"
    strategy: StrategyName = "baseline"
    task_ids: list[str] = Field(default_factory=list)
    concurrency: PositiveInt = 1
    resume_eval_run_id: str | None = None


class EvalTaskResult(_Record):
    """One grading outcome. run_id can be absent if setup failed before launch."""

    id: str = Field(default_factory=_new_id)
    eval_run_id: str
    task_id: str
    category: Category
    difficulty: Difficulty
    run_id: str | None = None
    passed: bool
    tests_passed: NonNegativeInt = 0
    tests_total: NonNegativeInt = 0
    turns: NonNegativeInt = 0
    total_tokens: NonNegativeInt = 0
    cost_usd: NonNegativeFloat = 0.0
    duration_ms: NonNegativeFloat = 0.0
    error_summary: str | None = None


class EvalRunRecord(_Record):
    """Evaluation summary, including Pass@1 as a fraction and latency percentiles."""

    eval_run_id: str = Field(default_factory=_new_id)
    name: str
    mode: EvalMode
    model: str
    strategy: StrategyName
    task_count: NonNegativeInt = 0
    passed_count: NonNegativeInt = 0
    pass_rate: Annotated[float, Field(ge=0, le=1)] = 0.0
    avg_tokens: NonNegativeFloat = 0.0
    avg_cost_usd: NonNegativeFloat = 0.0
    avg_latency_ms: NonNegativeFloat = 0.0
    p50_latency_ms: NonNegativeFloat = 0.0
    p95_latency_ms: NonNegativeFloat = 0.0
    started_at: AwareDatetime = Field(default_factory=_utc_now)
    finished_at: AwareDatetime | None = None
    report_md_path: Path | None = None
    report_html_path: Path | None = None


class EvalRunDetail(_Record):
    """Evaluation header and individual outcomes, joinable to traces by run_id."""

    eval_run: EvalRunRecord
    results: list[EvalTaskResult] = Field(default_factory=list)


class EvalComparison(_Record):
    """Ordered pair for reporting. Match results by task_id across the two runs.

    The baseline is the reference run chosen by the caller. Either run may use
    either context strategy, so historical runs can also be compared.
    """

    baseline: EvalRunDetail
    candidate: EvalRunDetail
