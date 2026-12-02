"""Comprehensive tests for Pkg 4: FastAPI Web API, SSE, Rollback security, SPA, CLI, and CI."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mini_agent import __version__
from mini_agent.cli import main as cli_main
from mini_agent.config import Settings
from mini_agent.schemas import (
    EvalComparison,
    EvalRunRecord,
    EvalTaskResult,
    FileDiff,
    RunDetail,
    RunEvent,
    RunRecord,
    StepRecord,
)
from mini_agent.trace import TraceNotFoundError, TraceStoreProtocol
from mini_agent.web import InMemoryTraceStore, create_app
from mini_agent.web.app import STATIC_DIR


def _clean_settings(tmp_path: Path) -> Settings:
    return Settings(
        api_key=None,
        db_path=tmp_path / "test.db",
        reports_dir=tmp_path / "reports",
    )


def _seed_store(workspace: Path) -> tuple[InMemoryTraceStore, dict[str, str]]:
    store = InMemoryTraceStore()
    now = datetime.now(UTC)

    # Create sample workspace files for rollback tests
    (workspace / "calc.py").write_bytes(b"def add(a, b):\n    return a + b + 1\n")
    (workspace / "added.py").write_bytes(b"# newly created file\n")
    # deleted.py is intentionally absent on disk (simulating deletion during run)

    run_base = RunRecord(
        run_id="run-baseline-1",
        task="Fix off-by-one in calc.py",
        workspace=workspace,
        strategy="baseline",
        model="mock",
        sandbox_mode="native-win32",
        status="failed",
        started_at=now - timedelta(minutes=5),
        finished_at=now - timedelta(minutes=4),
        duration_ms=420.0,
        total_turns=3,
        prompt_tokens=2000,
        completion_tokens=400,
        total_tokens=2400,
        estimated_cost_usd=0.002,
        final_answer="Could not finish within budget.",
        eval_run_id="eval-base-1",
        eval_task_id="T01",
    )
    store.create_run(run_base)
    store.append_step(
        StepRecord(
            run_id=run_base.run_id,
            turn=1,
            step_type="llm_call",
            thought="Reading calc.py",
            latency_ms=180.0,
            prompt_tokens=2000,
            completion_tokens=400,
            context_raw_tokens=2000,
            context_sent_tokens=2000,
            context_saved_tokens=0,
        )
    )
    store.append_step(
        StepRecord(
            run_id=run_base.run_id,
            turn=1,
            step_type="tool_call",
            tool_name="run_command",
            tool_source="builtin",
            arguments_json={"command": "pytest"},
            result_preview="1 failed",
            ok=False,
            error_msg="AssertionError",
            latency_ms=240.0,
        )
    )

    run_opt = RunRecord(
        run_id="run-optimized-1",
        task='Fix off-by-one <script>alert("xss")</script>',
        workspace=workspace,
        strategy="optimized",
        model="mock",
        sandbox_mode="native-win32",
        status="completed",
        started_at=now - timedelta(minutes=2),
        finished_at=now - timedelta(minutes=1),
        duration_ms=180.0,
        total_turns=2,
        prompt_tokens=900,
        completion_tokens=300,
        total_tokens=1200,
        cached_tokens=250,
        estimated_cost_usd=0.001,
        final_answer="Fixed calc.py and tests pass <img src=x onerror=alert(1)>",
        eval_run_id="eval-opt-1",
        eval_task_id="T01",
    )
    store.create_run(run_opt)
    store.append_step(
        StepRecord(
            run_id=run_opt.run_id,
            turn=1,
            step_type="context_compact",
            thought="Folded old observations",
            latency_ms=10.0,
            context_raw_tokens=1800,
            context_sent_tokens=900,
            context_saved_tokens=900,
            context_folded_count=2,
            context_summarized_turns=1,
        )
    )
    store.append_step(
        StepRecord(
            run_id=run_opt.run_id,
            turn=1,
            step_type="mcp_call",
            tool_name="ast_outline",
            tool_source="mcp:code",
            arguments_json={"path": "calc.py"},
            result_preview="def add(a, b)",
            ok=True,
            latency_ms=30.0,
        )
    )
    store.append_step(
        StepRecord(
            run_id=run_opt.run_id,
            turn=2,
            step_type="llm_call",
            thought="Applying fix",
            latency_ms=90.0,
            prompt_tokens=900,
            completion_tokens=300,
        )
    )
    store.append_step(
        StepRecord(
            run_id=run_opt.run_id,
            turn=2,
            step_type="tool_call",
            tool_name="run_command",
            tool_source="builtin",
            arguments_json={"command": "pytest -q"},
            result_preview="2 passed",
            ok=True,
            latency_ms=50.0,
        )
    )
    store.save_diffs(
        run_opt.run_id,
        [
            FileDiff(
                run_id=run_opt.run_id,
                file_path="calc.py",
                change_type="modified",
                additions=1,
                deletions=1,
                unified_diff=(
                    "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n"
                    " def add(a, b):\n-    return a + b\n+    return a + b + 1\n"
                ),
                original_content=b"def add(a, b):\n    return a + b\n",
                new_content=b"def add(a, b):\n    return a + b + 1\n",
            ),
            FileDiff(
                run_id=run_opt.run_id,
                file_path="added.py",
                change_type="added",
                additions=1,
                deletions=0,
                unified_diff=(
                    "--- /dev/null\n+++ b/added.py\n@@ -0,0 +1 @@\n+# newly created file\n"
                ),
                original_content=None,
                new_content=b"# newly created file\n",
            ),
            FileDiff(
                run_id=run_opt.run_id,
                file_path="deleted.py",
                change_type="deleted",
                additions=0,
                deletions=1,
                unified_diff="--- a/deleted.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-OLD = True\n",
                original_content=b"OLD = True\n",
                new_content=None,
            ),
        ],
    )

    # Seed eval baseline & optimized
    eval_base = EvalRunRecord(
        eval_run_id="eval-base-1",
        name="Mock Baseline",
        mode="mock",
        model="mock",
        strategy="baseline",
        task_count=2,
        passed_count=1,
        pass_rate=0.5,
        avg_tokens=2400.0,
        avg_cost_usd=0.0,
        avg_latency_ms=350.0,
        p50_latency_ms=350.0,
        p95_latency_ms=420.0,
        started_at=now - timedelta(minutes=10),
        finished_at=now - timedelta(minutes=9),
    )
    store.save_eval_run(
        eval_base,
        [
            EvalTaskResult(
                eval_run_id="eval-base-1",
                task_id="T01",
                category="algorithm",
                difficulty="easy",
                run_id=run_base.run_id,
                passed=True,
                tests_passed=3,
                tests_total=3,
                turns=2,
                total_tokens=1600,
                duration_ms=280.0,
            ),
            EvalTaskResult(
                eval_run_id="eval-base-1",
                task_id="T19",
                category="long_context",
                difficulty="hard",
                run_id=run_base.run_id,
                passed=False,
                tests_passed=1,
                tests_total=4,
                turns=5,
                total_tokens=3200,
                duration_ms=420.0,
                error_summary="Context truncated",
            ),
        ],
    )

    eval_opt = EvalRunRecord(
        eval_run_id="eval-opt-1",
        name="Mock Optimized",
        mode="mock",
        model="mock",
        strategy="optimized",
        task_count=2,
        passed_count=2,
        pass_rate=1.0,
        avg_tokens=1200.0,
        avg_cost_usd=0.0,
        avg_latency_ms=170.0,
        p50_latency_ms=170.0,
        p95_latency_ms=180.0,
        started_at=now - timedelta(minutes=8),
        finished_at=now - timedelta(minutes=7),
    )
    store.save_eval_run(
        eval_opt,
        [
            EvalTaskResult(
                eval_run_id="eval-opt-1",
                task_id="T01",
                category="algorithm",
                difficulty="easy",
                run_id=run_opt.run_id,
                passed=True,
                tests_passed=3,
                tests_total=3,
                turns=2,
                total_tokens=1000,
                duration_ms=160.0,
            ),
            EvalTaskResult(
                eval_run_id="eval-opt-1",
                task_id="T19",
                category="long_context",
                difficulty="hard",
                run_id=run_opt.run_id,
                passed=True,
                tests_passed=4,
                tests_total=4,
                turns=3,
                total_tokens=1400,
                duration_ms=180.0,
            ),
        ],
    )

    return store, {
        "run_base": run_base.run_id,
        "run_opt": run_opt.run_id,
        "eval_base": eval_base.eval_run_id,
        "eval_opt": eval_opt.eval_run_id,
    }


def _parse_sse_events(raw_text: str) -> list[tuple[str, RunEvent]]:
    events: list[tuple[str, RunEvent]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.lstrip().startswith(":"):
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            parsed = RunEvent.model_validate_json("\n".join(data_lines))
            events.append((event_name, parsed))
    return events


def test_in_memory_store_implements_protocol_and_resumable_eval(tmp_path: Path) -> None:
    store = InMemoryTraceStore()
    assert isinstance(store, TraceStoreProtocol)

    with pytest.raises(TraceNotFoundError):
        store.get_run_detail("missing")
    with pytest.raises(TraceNotFoundError):
        store.get_eval_detail("missing")

    # Resumable eval upsert by task_id
    eval_rec = EvalRunRecord(
        eval_run_id="ev-1",
        name="ResumeTest",
        mode="mock",
        model="mock",
        strategy="optimized",
        task_count=1,
        passed_count=0,
        pass_rate=0.0,
    )
    store.save_eval_run(
        eval_rec,
        [
            EvalTaskResult(
                eval_run_id="ev-1",
                task_id="T01",
                category="algorithm",
                difficulty="easy",
                passed=False,
            )
        ],
    )
    store.save_eval_run(
        eval_rec.model_copy(update={"passed_count": 1, "pass_rate": 1.0}),
        [
            EvalTaskResult(
                eval_run_id="ev-1",
                task_id="T01",
                category="algorithm",
                difficulty="easy",
                passed=True,
            )
        ],
    )
    detail = store.get_eval_detail("ev-1")
    assert len(detail.results) == 1
    assert detail.results[0].passed is True


def test_static_spa_routes_security_headers_and_zero_cdn_zero_xss(tmp_path: Path) -> None:
    store, _ = _seed_store(tmp_path)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]
    assert index_resp.headers["x-content-type-options"] == "nosniff"
    assert index_resp.headers["x-frame-options"] == "DENY"
    csp = index_resp.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "mini-agent" in index_resp.text

    for asset, expected_ct in [
        ("/static/styles.css", "text/css"),
        ("/static/app.js", "javascript"),
        ("/static/diff_view.js", "javascript"),
        ("/static/charts.js", "javascript"),
    ]:
        resp = client.get(asset)
        assert resp.status_code == 200, asset
        assert expected_ct in resp.headers["content-type"], (asset, resp.headers["content-type"])
        assert len(resp.text) > 100

    # Enforce zero external CDN URLs and zero unsafe HTML sinks across all SPA files
    for path in sorted(STATIC_DIR.iterdir()):
        content = path.read_text(encoding="utf-8")
        urls = [
            u
            for u in re.findall(r"https?://[^\s\"'<>]+", content)
            if u != "http://www.w3.org/2000/svg"
        ]
        assert urls == [], f"External URL(s) in {path.name}: {urls}"
        if path.suffix == ".js":
            assert "innerHTML" not in content, f"Unsafe innerHTML in {path.name}"
            assert "outerHTML" not in content, f"Unsafe outerHTML in {path.name}"
            assert "document.write" not in content, f"Unsafe document.write in {path.name}"
            assert "insertAdjacentHTML" not in content, f"Unsafe insertAdjacentHTML in {path.name}"


def test_health_overview_runs_list_and_run_detail_metrics(tmp_path: Path) -> None:
    store, ids = _seed_store(tmp_path)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["version"] == __version__
    assert h_data["store_backend"] == "InMemoryTraceStore"

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    ov = overview.json()
    assert ov["total_runs"] == 2
    assert ov["completed_runs"] == 1
    assert ov["failed_runs"] == 1
    assert ov["success_rate"] == pytest.approx(0.5)
    assert ov["total_tokens"] == 3600
    assert ov["token_savings_pct"] == pytest.approx(50.0)
    assert ov["strategies"]["baseline"]["avg_tokens"] == pytest.approx(2400.0)
    assert ov["strategies"]["optimized"]["avg_tokens"] == pytest.approx(1200.0)
    assert ov["eval_count"] == 2
    assert len(ov["tool_stats"]) == 2

    # Filtering on /api/runs
    all_runs = client.get("/api/runs").json()
    assert all_runs["total"] == 2
    assert all_runs["runs"][0]["run_id"] == ids["run_opt"]

    opt_only = client.get(
        "/api/runs", params={"strategy": "optimized", "status": "completed"}
    ).json()
    assert opt_only["total"] == 1
    assert opt_only["runs"][0]["run_id"] == ids["run_opt"]

    search_hit = client.get("/api/runs", params={"q": "xss"}).json()
    assert search_hit["total"] == 1

    # Run detail + computed metrics + raw XSS text preserved as JSON (not rendered HTML)
    detail_resp = client.get(f"/api/runs/{ids['run_opt']}")
    assert detail_resp.status_code == 200
    assert "application/json" in detail_resp.headers["content-type"]
    detail_json = detail_resp.json()
    RunDetail.model_validate(
        {k: detail_json[k] for k in ("run", "steps", "diffs")}
    )
    metrics = detail_json["metrics"]
    assert metrics["total_steps"] == 4
    assert metrics["llm_latency_ms"] == pytest.approx(90.0)
    assert metrics["tool_latency_ms"] == pytest.approx(50.0)
    assert metrics["mcp_latency_ms"] == pytest.approx(30.0)
    assert metrics["context_saved_tokens"] == 900
    assert metrics["context_savings_pct"] == pytest.approx(50.0)
    assert len(metrics["waterfall"]) == 4
    assert len(metrics["turns"]) == 2

    assert client.get("/api/runs/does-not-exist").status_code == 404


def test_post_run_and_sse_event_stream_and_historical_stream(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("print('hello')\n", encoding="utf-8")
    store, ids = _seed_store(tmp_path)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)

    # Validation checks
    assert (
        client.post("/api/runs", json={"task": "   ", "workspace": str(tmp_path)}).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs", json={"task": "Fix bug", "workspace": str(tmp_path / "missing_dir")}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/runs",
            json={"task": "Fix bug", "workspace": str(tmp_path), "mode": "live"},
        ).status_code
        == 400
    )

    # Trigger live mock run and consume SSE stream
    create_resp = client.post(
        "/api/runs",
        json={
            "task": "Inspect app.py and check code quality",
            "workspace": str(tmp_path),
            "strategy": "optimized",
            "mode": "mock",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    run_id = created["run_id"]
    assert created["stream_url"] == f"/api/runs/{run_id}/stream"

    with client.stream("GET", created["stream_url"]) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        raw_sse = "".join(stream_resp.iter_text())

    events = _parse_sse_events(raw_sse)
    event_types = [ev.event_type for _, ev in events]
    assert event_types[0] == "run_started"
    assert "context_compacted" in event_types
    assert "tool_started" in event_types
    assert "tool_finished" in event_types
    assert event_types[-1] == "run_finished"
    assert all(ev.run_id == run_id for _, ev in events)

    # Historical run SSE replay also streams cleanly without hanging
    hist_resp = client.get(f"/api/runs/{ids['run_opt']}/stream")
    assert hist_resp.status_code == 200
    hist_events = _parse_sse_events(hist_resp.text)
    assert hist_events[0][1].event_type == "run_started"
    assert hist_events[-1][1].event_type == "run_finished"

    assert client.get("/api/runs/unknown-run/stream").status_code == 404


def test_rollback_single_file_full_run_and_path_traversal_blocked(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("DO_NOT_TOUCH", encoding="utf-8")

    store, ids = _seed_store(workspace)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)
    run_id = ids["run_opt"]

    # Path traversal & unsafe path attacks must ALL be rejected with 400
    attack_paths = [
        "../outside_secret.txt",
        "../../etc/passwd",
        "..\\..\\Windows\\win.ini",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "sub/../../outside_secret.txt",
        "calc.py\x00.txt",
        "calc.py:stream",
        "   ",
    ]
    for bad_path in attack_paths:
        resp = client.post(f"/api/runs/{run_id}/rollback", json={"file_path": bad_path})
        assert resp.status_code == 400, f"Expected 400 for {bad_path!r}, got {resp.status_code}"
    assert outside_secret.read_text(encoding="utf-8") == "DO_NOT_TOUCH"

    # Unknown file in workspace that wasn't modified by the run -> 404
    not_in_diff = client.post(f"/api/runs/{run_id}/rollback", json={"file_path": "other.py"})
    assert not_in_diff.status_code == 404

    # Single-file rollback restores calc.py only
    single = client.post(f"/api/runs/{run_id}/rollback", json={"file_path": "calc.py"})
    assert single.status_code == 200
    assert single.json()["scope"] == "single_file"
    assert single.json()["rolled_back_files"] == ["calc.py"]
    assert (workspace / "calc.py").read_bytes() == b"def add(a, b):\n    return a + b\n"
    assert (workspace / "added.py").exists()
    assert not (workspace / "deleted.py").exists()

    # Full-run rollback deletes added.py and restores deleted.py
    full = client.post(f"/api/runs/{run_id}/rollback", json={})
    assert full.status_code == 200
    assert full.json()["scope"] == "all"
    assert not (workspace / "added.py").exists()
    assert (workspace / "deleted.py").read_bytes() == b"OLD = True\n"

    # Poisoned FileDiff in store attempting traversal must also be blocked with 400
    poisoned_run = RunRecord(
        run_id="run-poisoned",
        task="Malicious diff record",
        workspace=workspace,
        strategy="baseline",
        model="mock",
        sandbox_mode="native-win32",
        status="completed",
    )
    store.create_run(poisoned_run)
    store.save_diffs(
        poisoned_run.run_id,
        [
            FileDiff(
                run_id=poisoned_run.run_id,
                file_path="../outside_secret.txt",
                change_type="added",
                unified_diff="",
                original_content=None,
                new_content=b"pwned",
            )
        ],
    )
    poisoned_resp = client.post(f"/api/runs/{poisoned_run.run_id}/rollback")
    assert poisoned_resp.status_code == 400
    assert outside_secret.read_text(encoding="utf-8") == "DO_NOT_TOUCH"


def test_export_run_jsonl_and_header_sanitization(tmp_path: Path) -> None:
    store, ids = _seed_store(tmp_path)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)

    resp = client.get(f"/api/runs/{ids['run_opt']}/export")
    assert resp.status_code == 200
    assert "application/x-ndjson" in resp.headers["content-type"]
    assert f'filename="run_{ids["run_opt"]}.jsonl"' in resp.headers["content-disposition"]

    lines = [line for line in resp.text.splitlines() if line.strip()]
    assert len(lines) >= 5
    parsed_events = [RunEvent.model_validate_json(line) for line in lines]
    assert parsed_events[0].event_type == "run_started"
    assert parsed_events[-1].event_type == "run_finished"

    assert client.get("/api/runs/missing-id/export").status_code == 404

    # Filename sanitization prevents header injection in Content-Disposition
    weird_run = RunRecord(
        run_id='evil"; filename="pwn.exe',
        task="Header safety check",
        workspace=tmp_path,
        strategy="baseline",
        model="mock",
        sandbox_mode="native-mock",
        status="completed",
    )
    store.create_run(weird_run)
    weird_resp = client.get(f"/api/runs/{weird_run.run_id}/export")
    assert weird_resp.status_code == 200
    disp = weird_resp.headers["content-disposition"]
    assert "\r" not in disp and "\n" not in disp
    assert disp.count('"') == 2
    assert 'pwn.exe"' not in disp or disp.startswith('attachment; filename="run_evil_')


def test_eval_routes_compare_and_trigger_mock_ab(tmp_path: Path) -> None:
    store, ids = _seed_store(tmp_path)
    app = create_app(store=store, settings=_clean_settings(tmp_path))
    client = TestClient(app)

    # List & filter evals
    evals_resp = client.get("/api/evals")
    assert evals_resp.status_code == 200
    assert evals_resp.json()["total"] == 2
    assert client.get("/api/evals", params={"strategy": "optimized"}).json()["total"] == 1

    # Eval detail
    det = client.get(f"/api/evals/{ids['eval_opt']}")
    assert det.status_code == 200
    assert det.json()["eval_run"]["pass_rate"] == pytest.approx(1.0)
    assert len(det.json()["categories"]) == 5
    assert client.get("/api/evals/nonexistent").status_code == 404

    # Compare endpoint
    cmp_resp = client.get(
        "/api/evals/compare",
        params={"baseline_id": ids["eval_base"], "optimized_id": ids["eval_opt"]},
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    EvalComparison.model_validate(
        {"baseline": cmp_data["baseline"], "candidate": cmp_data["candidate"]}
    )
    assert cmp_data["summary_deltas"]["pass_rate_delta_pp"] == pytest.approx(50.0)
    assert cmp_data["summary_deltas"]["token_savings_pct"] == pytest.approx(50.0)
    assert len(cmp_data["categories"]) == 5
    by_task = {row["task_id"]: row for row in cmp_data["tasks"]}
    assert by_task["T01"]["status_change"] == "both_passed"
    assert by_task["T19"]["status_change"] == "improved"

    # Missing optimized_id -> 422
    assert (
        client.get("/api/evals/compare", params={"baseline_id": ids["eval_base"]}).status_code
        == 422
    )

    # Trigger live eval without API key -> 400
    assert client.post("/api/evals/run", json={"mode": "live"}).status_code == 400

    # Trigger sync mock A/B eval (wait=True)
    sync_job = client.post(
        "/api/evals/run",
        json={"mode": "mock", "compare": True, "task_ids": ["T01", "T19"], "wait": True},
    )
    assert sync_job.status_code == 202
    s_data = sync_job.json()
    assert s_data["status"] == "completed"
    assert s_data["baseline_eval_run_id"]
    assert s_data["optimized_eval_run_id"]

    # Newly created eval pair is immediately comparable
    new_cmp = client.get(
        "/api/evals/compare",
        params={
            "baseline_id": s_data["baseline_eval_run_id"],
            "optimized_id": s_data["optimized_eval_run_id"],
        },
    )
    assert new_cmp.status_code == 200
    assert len(new_cmp.json()["tasks"]) == 2

    # Trigger async mock eval and poll job status
    async_resp = client.post(
        "/api/evals/run",
        json={"mode": "mock", "compare": False, "strategy": "optimized", "task_ids": ["T01"]},
    )
    assert async_resp.status_code == 202
    job_id = async_resp.json()["job_id"]
    deadline = time.monotonic() + 5.0
    final_status = None
    while time.monotonic() < deadline:
        poll = client.get(f"/api/evals/jobs/{job_id}")
        assert poll.status_code == 200
        final_status = poll.json()["status"]
        if final_status in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert final_status == "completed"
    assert client.get("/api/evals/jobs").json()["total"] >= 2
    assert client.get("/api/evals/jobs/unknown-job").status_code == 404


def test_cli_help_version_and_subcommands_without_import_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # --version
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    # Top-level --help and every subcommand --help
    for argv in [
        ["--help"],
        ["run", "--help"],
        ["demo", "--help"],
        ["eval", "--help"],
        ["serve", "--help"],
        ["mcp-server", "--help"],
        ["export", "--help"],
    ]:
        with pytest.raises(SystemExit) as exc:
            cli_main(argv)
        assert exc.value.code == 0, argv
        out = capsys.readouterr().out
        assert "usage:" in out.lower()

    # No args prints help and exits 0
    assert cli_main([]) == 0
    assert "mini-agent" in capsys.readouterr().out

    # Offline mock run with --json
    (tmp_path / "sample.py").write_text("x = 1\n", encoding="utf-8")
    rc = cli_main(
        [
            "run",
            "Check sample.py",
            "--workspace",
            str(tmp_path),
            "--mode",
            "mock",
            "--strategy",
            "optimized",
            "--json",
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["run"]["status"] == "completed"
    assert parsed["run"]["strategy"] == "optimized"

    # Offline demo
    assert cli_main(["demo", "--workspace", str(tmp_path)]) == 0
    assert "Demo run completed" in capsys.readouterr().out

    # Offline eval
    assert cli_main(["eval", "--mode", "mock", "--compare", "--tasks", "T01,T19"]) == 0
    eval_out = capsys.readouterr().out
    assert "baseline" in eval_out and "optimized" in eval_out

    # Export unknown run_id returns exit code 1 gracefully
    assert cli_main(["export", "does-not-exist"]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    # Export valid run_id writes JSONL file when store has the run
    export_store, export_ids = _seed_store(tmp_path)
    monkeypatch.setattr("mini_agent.web.app.load_default_store", lambda _s: export_store)
    out_jsonl = tmp_path / "exported_trace.jsonl"
    assert cli_main(["export", export_ids["run_opt"], "-o", str(out_jsonl)]) == 0
    assert out_jsonl.exists()
    exported_lines = [
        ln for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(exported_lines) >= 4
    assert all(
        RunEvent.model_validate_json(ln).run_id == export_ids["run_opt"]
        for ln in exported_lines
    )

    # Serve command invokes uvicorn.run and schedules browser open when --open is given
    called: dict[str, Any] = {}
    opened: list[str] = []

    class _FakeTimer:
        def __init__(self, interval: float, fn: Any) -> None:
            self.daemon = False
            self._fn = fn

        def start(self) -> None:
            self._fn()

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: called.update({"app": app, **kw}))
    monkeypatch.setattr("mini_agent.cli.threading.Timer", _FakeTimer)
    monkeypatch.setattr("mini_agent.cli.webbrowser.open", lambda url: opened.append(url))

    assert cli_main(["serve", "--host", "0.0.0.0", "--port", "8765", "--open"]) == 0
    assert called["host"] == "0.0.0.0"
    assert called["port"] == 8765
    assert opened == ["http://127.0.0.1:8765"]


def test_ci_workflow_dual_platform_matrix() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ci_file = repo_root / ".github" / "workflows" / "ci.yml"
    legacy_file = repo_root / ".github" / "workflows" / "tests.yml"

    assert ci_file.exists()
    assert not legacy_file.exists()

    text = ci_file.read_text(encoding="utf-8")
    assert "ubuntu-latest" in text
    assert "windows-latest" in text
    assert re.search(r"3\.11", text)
    assert re.search(r"3\.12", text)
    assert "astral-sh/setup-uv" in text
    assert "uv sync --dev" in text
    assert "uv run ruff check ." in text
    assert "uv run pytest -v" in text
