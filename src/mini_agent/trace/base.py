"""Storage contract for producers and consumers of B1 traces and evaluations."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from mini_agent.schemas import (
    EvalRunDetail,
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunDetail,
    RunFinishUpdate,
    RunRecord,
    StepRecord,
)


class TraceNotFoundError(KeyError):
    """The requested run or evaluation ID is unknown."""


@runtime_checkable
class TraceStoreProtocol(Protocol):
    """Synchronous storage API. Detail lookups and exports use TraceNotFoundError."""

    def create_run(self, run: RunRecord) -> str:
        """Persist the initial header and return its run_id."""
        ...

    def append_step(self, step: StepRecord) -> None:
        """Append a trace step to its run."""
        ...

    def save_diffs(self, run_id: str, diffs: list[FileDiff]) -> None:
        """Replace the run's diff snapshot with the supplied collection."""
        ...

    def finish_run(self, run_id: str, summary: RunFinishUpdate) -> None:
        """Update the run header with its terminal outcome and totals."""
        ...

    def list_runs(self, limit: int = 50, strategy: str | None = None) -> list[RunRecord]:
        """Return the newest matching headers first, up to the requested limit."""
        ...

    def get_run_detail(self, run_id: str) -> RunDetail:
        """Load the run header, ordered steps and file diffs."""
        ...

    def save_eval_run(self, eval_run: EvalRunRecord, results: list[EvalTaskResult]) -> str:
        """Upsert the header and supplied outcomes by task ID for resumable evaluation."""
        ...

    def list_eval_runs(self) -> list[EvalRunRecord]:
        """List evaluation headers, newest first."""
        ...

    def get_eval_detail(self, eval_run_id: str) -> EvalRunDetail:
        """Load an evaluation header and its task outcomes."""
        ...

    def export_run_jsonl(self, run_id: str, out_path: Path) -> Path:
        """Write UTF-8 JSONL in event order, one RunEvent per line, and return its path."""
        ...
