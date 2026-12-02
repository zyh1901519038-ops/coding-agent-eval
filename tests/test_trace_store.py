"""Unit and concurrency tests for SQLiteTraceStore."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mini_agent.schemas import (
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunEvent,
    RunFinishUpdate,
    RunRecord,
    StepRecord,
)
from mini_agent.trace import SQLiteTraceStore, TraceNotFoundError, TraceStoreProtocol


def test_store_protocol_wal_and_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "trace.db"
    with SQLiteTraceStore(db_path) as store:
        assert isinstance(store, TraceStoreProtocol)
        assert db_path.exists()

        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert {"runs", "steps", "run_diffs", "eval_runs", "eval_results"} <= tables
        finally:
            conn.close()


def test_run_steps_diffs_round_trip_and_binary_snapshots(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    with SQLiteTraceStore(db_path) as store:
        run = RunRecord(
            run_id="run-rt-1",
            task="修复分页并验证",
            workspace=Path("workspace/demo"),
            strategy="optimized",
            model="deepseek-chat",
            sandbox_mode="native-win32",
            eval_run_id="eval-1",
            eval_task_id="T01",
        )
        assert store.create_run(run) == "run-rt-1"

        step_compact = StepRecord(
            run_id="run-rt-1",
            turn=1,
            step_type="context_compact",
            result_preview="saved=120",
            context_raw_tokens=500,
            context_sent_tokens=380,
            context_saved_tokens=120,
            context_folded_count=2,
            context_summarized_turns=1,
        )
        step_llm = StepRecord(
            run_id="run-rt-1",
            turn=1,
            step_type="llm_call",
            thought="先查看文件结构",
            latency_ms=125.5,
            prompt_tokens=380,
            completion_tokens=40,
            context_raw_tokens=500,
            context_sent_tokens=380,
            context_saved_tokens=120,
            context_folded_count=2,
            context_summarized_turns=1,
            cost_usd=0.000123,
        )
        step_tool = StepRecord(
            run_id="run-rt-1",
            turn=1,
            step_type="mcp_call",
            tool_name="ast_outline",
            tool_source="mcp:code",
            arguments_json={"path": "page.py", "depth": 2},
            result_preview="def paginate()",
            result_full="def paginate(items, page): ...",
            ok=True,
            latency_ms=18.2,
        )
        for s in (step_compact, step_llm, step_tool):
            store.append_step(s)

        # Save initial diff then replace with binary/empty/None variants.
        store.save_diffs(
            "run-rt-1",
            [
                FileDiff(
                    file_path="stale.py",
                    change_type="added",
                    unified_diff="+stale\n",
                    original_content=None,
                    new_content=b"stale\n",
                )
            ],
        )
        diffs = [
            FileDiff(
                file_path="empty.txt",
                change_type="added",
                additions=0,
                deletions=0,
                unified_diff="",
                original_content=None,
                new_content=b"",
            ),
            FileDiff(
                file_path="bin.dat",
                change_type="modified",
                additions=1,
                deletions=1,
                unified_diff="binary diff",
                original_content=b"",
                new_content=b"\xff\x00\r\n",
            ),
            FileDiff(
                file_path="gone.bin",
                change_type="deleted",
                additions=0,
                deletions=1,
                unified_diff="deleted",
                original_content=b"\x01\x02",
                new_content=None,
            ),
        ]
        store.save_diffs("run-rt-1", diffs)

        finish = RunFinishUpdate(
            status="completed",
            duration_ms=420.5,
            total_turns=2,
            prompt_tokens=380,
            completion_tokens=40,
            cached_tokens=100,
            estimated_cost_usd=0.000123,
            final_answer="已完成修复。",
        )
        store.finish_run("run-rt-1", finish)

        detail = store.get_run_detail("run-rt-1")
        assert detail.run.status == "completed"
        assert detail.run.total_tokens == 420
        assert detail.run.cached_tokens == 100
        assert detail.run.final_answer == "已完成修复。"
        assert [s.step_type for s in detail.steps] == ["context_compact", "llm_call", "mcp_call"]
        assert detail.steps[2].arguments_json == {"path": "page.py", "depth": 2}
        assert len(detail.diffs) == 3
        assert detail.diffs[0].run_id == "run-rt-1"
        assert detail.diffs[0].original_content is None
        assert detail.diffs[0].new_content == b""
        assert detail.diffs[1].original_content == b""
        assert detail.diffs[1].new_content == b"\xff\x00\r\n"
        assert detail.diffs[2].original_content == b"\x01\x02"
        assert detail.diffs[2].new_content is None


def test_list_runs_ordering_strategy_filter_and_not_found(tmp_path: Path) -> None:
    base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    with SQLiteTraceStore(tmp_path / "list.db") as store:
        for idx, strat in enumerate(["baseline", "optimized", "baseline", "optimized"]):
            store.create_run(
                RunRecord(
                    run_id=f"r-{idx}",
                    task=f"task-{idx}",
                    workspace=Path("."),
                    strategy=strat,
                    model="mock",
                    sandbox_mode="native",
                    started_at=base_time + timedelta(seconds=idx),
                )
            )

        all_runs = store.list_runs(limit=10)
        assert [r.run_id for r in all_runs] == ["r-3", "r-2", "r-1", "r-0"]
        assert [r.run_id for r in store.list_runs(limit=2)] == ["r-3", "r-2"]
        assert [r.run_id for r in store.list_runs(strategy="baseline")] == ["r-2", "r-0"]
        assert store.list_runs(limit=0) == []

        with pytest.raises(TraceNotFoundError):
            store.get_run_detail("does-not-exist")
        with pytest.raises(TraceNotFoundError):
            store.finish_run("does-not-exist", RunFinishUpdate(status="failed"))
        with pytest.raises(TraceNotFoundError):
            store.save_diffs("does-not-exist", [])
        with pytest.raises(TraceNotFoundError):
            store.append_step(StepRecord(run_id="does-not-exist", turn=1, step_type="final"))
        with pytest.raises(TraceNotFoundError):
            store.export_run_jsonl("does-not-exist", tmp_path / "missing.jsonl")
        with pytest.raises(TraceNotFoundError):
            store.get_eval_detail("missing-eval")


def test_resumable_eval_run_upsert_preserves_existing_results(tmp_path: Path) -> None:
    t0 = datetime(2026, 2, 1, 8, 0, 0, tzinfo=UTC)
    with SQLiteTraceStore(tmp_path / "eval.db") as store:
        header_v1 = EvalRunRecord(
            eval_run_id="eval-resume-1",
            name="Nightly A/B",
            mode="mock",
            model="mock",
            strategy="optimized",
            task_count=2,
            passed_count=1,
            pass_rate=0.5,
            started_at=t0,
        )
        r1 = EvalTaskResult(
            eval_run_id="eval-resume-1",
            task_id="T01",
            category="algorithm",
            difficulty="easy",
            passed=True,
            tests_passed=3,
            tests_total=3,
            turns=2,
            total_tokens=400,
        )
        r2_fail = EvalTaskResult(
            eval_run_id="eval-resume-1",
            task_id="T02",
            category="parser",
            difficulty="medium",
            passed=False,
            tests_passed=1,
            tests_total=4,
            turns=5,
            total_tokens=900,
            error_summary="timeout",
        )
        assert store.save_eval_run(header_v1, [r1, r2_fail]) == "eval-resume-1"

        # Resume the same eval_run_id: retry T02 and add T03 without touching T01.
        header_v2 = header_v1.model_copy(
            update={
                "task_count": 3,
                "passed_count": 3,
                "pass_rate": 1.0,
                "finished_at": t0 + timedelta(seconds=30),
                "report_md_path": Path("reports/eval.md"),
                "report_html_path": Path("reports/eval.html"),
            }
        )
        r2_pass = r2_fail.model_copy(
            update={"passed": True, "tests_passed": 4, "error_summary": None}
        )
        r3_pass = EvalTaskResult(
            eval_run_id="eval-resume-1",
            task_id="T03",
            category="long_context",
            difficulty="hard",
            passed=True,
            tests_passed=5,
            tests_total=5,
            turns=4,
            total_tokens=1100,
        )
        store.save_eval_run(header_v2, [r2_pass, r3_pass])

        # Also add a newer eval run to verify list ordering.
        newer = EvalRunRecord(
            eval_run_id="eval-resume-2",
            name="Baseline",
            mode="mock",
            model="mock",
            strategy="baseline",
            started_at=t0 + timedelta(minutes=5),
        )
        store.save_eval_run(newer, [])

        listed = store.list_eval_runs()
        assert [e.eval_run_id for e in listed] == ["eval-resume-2", "eval-resume-1"]

        detail = store.get_eval_detail("eval-resume-1")
        assert detail.eval_run.passed_count == 3
        assert detail.eval_run.pass_rate == 1.0
        assert detail.eval_run.report_md_path == Path("reports/eval.md")
        assert [r.task_id for r in detail.results] == ["T01", "T02", "T03"]
        assert all(r.passed for r in detail.results)


def test_export_run_jsonl_emits_valid_ordered_run_events(tmp_path: Path) -> None:
    with SQLiteTraceStore(tmp_path / "export.db") as store:
        run = RunRecord(
            run_id="run-export-1",
            task="导出中文轨迹测试",
            workspace=Path("ws"),
            strategy="optimized",
            model="deepseek-chat",
            sandbox_mode="native",
        )
        store.create_run(run)
        store.append_step(
            StepRecord(
                run_id=run.run_id,
                turn=1,
                step_type="context_compact",
                context_raw_tokens=400,
                context_sent_tokens=200,
                context_saved_tokens=200,
                context_folded_count=1,
            )
        )
        store.append_step(
            StepRecord(
                run_id=run.run_id,
                turn=1,
                step_type="llm_call",
                thought="查看代码",
                prompt_tokens=200,
                completion_tokens=30,
            )
        )
        store.append_step(
            StepRecord(
                run_id=run.run_id,
                turn=1,
                step_type="tool_call",
                tool_name="read_file",
                tool_source="builtin",
                arguments_json={"path": "a.py"},
                result_preview="print(1)",
                result_full="print(1)\n",
            )
        )
        store.save_diffs(
            run.run_id,
            [
                FileDiff(
                    file_path="a.py",
                    change_type="modified",
                    additions=1,
                    deletions=1,
                    unified_diff="@@ -1 +1 @@\n-1\n+2\n",
                    original_content=b"1\n",
                    new_content=b"2\n",
                )
            ],
        )
        store.finish_run(
            run.run_id,
            RunFinishUpdate(
                status="completed",
                total_turns=1,
                prompt_tokens=200,
                completion_tokens=30,
                final_answer="完成",
            ),
        )

        out_file = tmp_path / "exports" / "run.jsonl"
        returned_path = store.export_run_jsonl(run.run_id, out_file)
        assert returned_path == out_file

        lines = out_file.read_text(encoding="utf-8").splitlines()
        events = [RunEvent.model_validate_json(line) for line in lines]
        assert [e.event_type for e in events] == [
            "run_started",
            "turn_started",
            "context_compacted",
            "llm_responded",
            "tool_finished",
            "diff_updated",
            "run_finished",
        ]
        assert events[0].payload["task"] == "导出中文轨迹测试"
        assert events[-1].payload["final_answer"] == "完成"


def test_aggregate_stats_percentiles_and_strategy_comparison(tmp_path: Path) -> None:
    with SQLiteTraceStore(tmp_path / "stats.db") as store:
        specs = [
            ("b1", "baseline", "completed", 100.0, 2000, 200, 0.0020, 2000, 2000, 0),
            ("b2", "baseline", "failed", 300.0, 2400, 200, 0.0024, 2400, 2400, 0),
            ("o1", "optimized", "completed", 120.0, 1000, 200, 0.0010, 2000, 1000, 1000),
            ("o2", "optimized", "completed", 200.0, 1200, 200, 0.0012, 2400, 1200, 1200),
        ]
        for rid, strat, status, dur, pt, ct, cost, raw_c, sent_c, saved_c in specs:
            store.create_run(
                RunRecord(
                    run_id=rid,
                    task="task",
                    workspace=Path("."),
                    strategy=strat,
                    model="deepseek-chat",
                    sandbox_mode="native",
                )
            )
            store.append_step(
                StepRecord(
                    run_id=rid,
                    turn=1,
                    step_type="llm_call",
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    context_raw_tokens=raw_c,
                    context_sent_tokens=sent_c,
                    context_saved_tokens=saved_c,
                    cost_usd=cost,
                )
            )
            store.append_step(
                StepRecord(
                    run_id=rid,
                    turn=1,
                    step_type="tool_call",
                    tool_name="read_file",
                    tool_source="builtin",
                    ok=(status == "completed"),
                    latency_ms=10.0,
                )
            )
            store.finish_run(
                rid,
                RunFinishUpdate(
                    status=status,
                    duration_ms=dur,
                    total_turns=1,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    estimated_cost_usd=cost,
                ),
            )

        stats = store.get_aggregate_stats()
        assert stats["total_runs"] == 4
        assert stats["completed_runs"] == 3
        assert stats["failed_runs"] == 1
        assert stats["success_rate"] == pytest.approx(0.75)
        assert stats["avg_duration_ms"] == pytest.approx(180.0)
        # Sorted durations: [100, 120, 200, 300]; p50=160.0, p95=285.0
        assert stats["p50_duration_ms"] == pytest.approx(160.0)
        assert stats["p95_duration_ms"] == pytest.approx(285.0)
        assert stats["total_tokens"] == 2200 + 2600 + 1200 + 1400
        assert stats["total_cost_usd"] == pytest.approx(0.0066)

        comp = stats["strategy_comparison"]
        assert comp["baseline"]["success_rate"] == pytest.approx(0.5)
        assert comp["optimized"]["success_rate"] == pytest.approx(1.0)
        assert comp["success_rate_delta"] == pytest.approx(0.5)
        assert comp["token_savings_rate"] > 0.4
        assert comp["cost_savings_rate"] == pytest.approx(0.5)

        tool_stats = stats["tool_stats"]
        assert len(tool_stats) == 1
        assert tool_stats[0]["tool_name"] == "read_file"
        assert tool_stats[0]["call_count"] == 4
        assert tool_stats[0]["success_rate"] == pytest.approx(0.75)


def test_sqlite_wal_concurrent_readers_and_writers(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    writer_store = SQLiteTraceStore(db_path)
    reader_store = SQLiteTraceStore(db_path)

    runs_per_writer = 6
    steps_per_run = 8
    num_writers = 4

    def write_worker(worker_id: int) -> list[str]:
        created_ids: list[str] = []
        for idx in range(runs_per_writer):
            rid = f"w{worker_id}-r{idx}"
            writer_store.create_run(
                RunRecord(
                    run_id=rid,
                    task=f"concurrent task {rid}",
                    workspace=Path("."),
                    strategy="optimized" if idx % 2 == 0 else "baseline",
                    model="mock",
                    sandbox_mode="native",
                )
            )
            for s in range(steps_per_run):
                writer_store.append_step(
                    StepRecord(
                        run_id=rid,
                        turn=(s // 2) + 1,
                        step_type="llm_call" if s % 2 == 0 else "tool_call",
                        tool_name=None if s % 2 == 0 else "read_file",
                        tool_source=None if s % 2 == 0 else "builtin",
                        prompt_tokens=100 if s % 2 == 0 else 0,
                        completion_tokens=20 if s % 2 == 0 else 0,
                    )
                )
            writer_store.finish_run(
                rid,
                RunFinishUpdate(
                    status="completed",
                    duration_ms=25.0,
                    total_turns=steps_per_run // 2,
                    prompt_tokens=400,
                    completion_tokens=80,
                ),
            )
            created_ids.append(rid)
        return created_ids

    def read_worker(iterations: int) -> int:
        seen_total = 0
        for _ in range(iterations):
            runs = reader_store.list_runs(limit=10)
            seen_total += len(runs)
            _ = reader_store.get_aggregate_stats()
            if runs:
                _ = reader_store.get_run_detail(runs[0].run_id)
        return seen_total

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            write_futures = [pool.submit(write_worker, wid) for wid in range(num_writers)]
            read_futures = [pool.submit(read_worker, 25) for _ in range(4)]

            all_ids = [rid for fut in write_futures for rid in fut.result()]
            for fut in read_futures:
                fut.result()

        assert len(all_ids) == num_writers * runs_per_writer
        all_listed = reader_store.list_runs(limit=100)
        assert len(all_listed) == num_writers * runs_per_writer
        for rid in all_ids:
            detail = reader_store.get_run_detail(rid)
            assert detail.run.status == "completed"
            assert len(detail.steps) == steps_per_run
    finally:
        writer_store.close()
        reader_store.close()


def test_memory_store_empty_stats_and_thread_safety() -> None:
    with SQLiteTraceStore(":memory:") as store:
        empty = store.get_aggregate_stats()
        assert empty["total_runs"] == 0
        assert empty["success_rate"] == 0.0
        assert empty["p95_duration_ms"] == 0.0
        assert empty["tool_stats"] == []

        def worker(i: int) -> None:
            rid = f"mem-{i}"
            store.create_run(
                RunRecord(
                    run_id=rid,
                    task="mem task",
                    workspace=Path("."),
                    strategy="baseline",
                    model="mock",
                    sandbox_mode="native",
                )
            )
            store.finish_run(rid, RunFinishUpdate(status="completed", duration_ms=10.0))
            _ = store.list_runs(limit=5)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(8)))

        stats = store.get_aggregate_stats()
        assert stats["total_runs"] == 8
        assert stats["success_rate"] == 1.0

