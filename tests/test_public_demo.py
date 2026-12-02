"""Public console seeding and offline execution safety checks."""

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mini_agent.web import public_demo
from mini_agent.web.app import create_app


@pytest.fixture
def demo_env(tmp_path, monkeypatch):
    db = tmp_path / "working.db"
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "true")
    monkeypatch.setenv("MINI_AGENT_DB_PATH", str(db))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-placeholder")
    return db


def test_seed_and_health(demo_env):
    seed_hash = hashlib.sha256(public_demo.SEED_DB.read_bytes()).digest()
    assert not demo_env.exists()
    with TestClient(create_app()) as client:
        assert demo_env.is_file()
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["public_demo_mode"] is True
        assert health.json()["has_api_key"] is False
        home = client.get("/")
        assert "Public Demo Mode" in home.text
        assert "https://huggingface.co" in home.headers["content-security-policy"]

        runs = client.get("/api/runs").json()["runs"]
        assert runs and all(
            Path(run["workspace"]).as_posix().startswith("/demo/workspaces/") for run in runs
        )
        evals = client.get("/api/evals?mode=live").json()["evals"]
        pair = {ev["strategy"]: ev["eval_run_id"] for ev in evals if ev["task_count"] == 10}
        comparison = client.get(
            "/api/evals/compare",
            params={"baseline_id": pair["baseline"], "optimized_id": pair["optimized"]},
        )
        assert len(comparison.json()["tasks"]) == 10
        details = [
            client.get(f"/api/runs/{run['run_id']}").json()
            for run in runs
        ]
        historical = next(item for item in details if item["diffs"])
        assert historical["metrics"]["waterfall"]
        assert historical["rollback_available"] is False
        old_id = historical["run"]["run_id"]
        assert client.post(f"/api/runs/{old_id}/rollback").status_code == 403
    assert hashlib.sha256(public_demo.SEED_DB.read_bytes()).digest() == seed_hash


@pytest.mark.parametrize("workspace", ["..", "/etc", r"C:\Windows", "demo/subdir", "~", "\x00"])
def test_public_run_rejects_workspace(demo_env, workspace):
    with TestClient(create_app()) as client:
        response = client.post("/api/runs", json={"task": "Demo task", "workspace": workspace})
        assert response.status_code == 400


def test_public_demo_disables_live_with_configured_key(demo_env):
    with TestClient(create_app()) as client:
        assert client.post("/api/runs", json={"task": "Demo", "mode": "live"}).status_code == 400
        assert client.post("/api/evals/run", json={"mode": "live"}).status_code == 400


def test_offline_sse_diff_rollback_and_persistence(demo_env):
    app = create_app()
    with TestClient(app) as client:
        created = client.post("/api/runs", json={"task": "Fix addition", "model": "remote"})
        assert created.status_code == 201
        reply = created.json()
        assert reply["run"]["model"] == "mock"
        run_path = f"/api/runs/{reply['run_id']}"
        with client.stream("GET", reply["stream_url"]) as stream:
            assert stream.status_code == 200
            assert stream.headers["content-type"].startswith("text/event-stream")
            events = list(stream.iter_lines())
        assert "event: run_started" in events
        assert "event: tool_finished" in events
        assert "event: run_finished" in events

        detail = client.get(run_path).json()
        assert detail["run"]["status"] == "completed"
        assert detail["rollback_available"] is True
        assert [diff["file_path"] for diff in detail["diffs"]] == [public_demo.SAMPLE_FILE]
        assert Path(detail["run"]["workspace"]).as_posix() == f"/demo/workspaces/{reply['run_id']}"
        ctx = app.state.web_ctx
        stored_run = ctx.store.get_run_detail(reply["run_id"]).run
        workspace = ctx.public_demo.rollback_workspace(stored_run)
        assert workspace is not None
        sample = workspace / public_demo.SAMPLE_FILE
        assert sample.read_text(encoding="utf-8") == public_demo.SAMPLE_FIXED
        rollback_url = f"{run_path}/rollback"
        for path in ("../outside", "/etc/passwd", r"C:\Windows\win.ini"):
            assert client.post(rollback_url, json={"file_path": path}).status_code == 400
        rolled_back = client.post(rollback_url, json={"file_path": public_demo.SAMPLE_FILE})
        assert rolled_back.json()["restored_count"] == 1
        assert sample.read_text(encoding="utf-8") == public_demo.SAMPLE_ORIGINAL

    assert not workspace.exists()
    with TestClient(create_app()) as restarted:
        assert restarted.get(run_path).json()["rollback_available"] is False


def test_rate_limit_shared_by_eval_and_runs(demo_env, monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "1")
    now = 100.0
    monkeypatch.setattr(public_demo, "monotonic", lambda: now)
    app = create_app()
    payload = {"wait": True, "task_ids": ["T01"]}
    other = TestClient(app, client=("192.0.2.2", 1234))
    with TestClient(app, client=("192.0.2.1", 1234)) as client:
        for _ in range(10):
            response = client.post("/api/evals/run", json=payload)
            assert response.status_code == 202
            assert response.json()["status"] == "completed"
        now += 59
        limited = client.post(
            "/api/runs", json={"task": "Demo"}, headers={"X-Forwarded-For": "192.0.2.3"}
        )
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "60"
        assert other.post("/api/evals/run", json=payload).status_code == 202
        now += 1
        assert client.post("/api/evals/run", json=payload).status_code == 202
