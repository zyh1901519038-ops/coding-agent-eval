"""Storage and isolation for the public web console."""

import os
import shutil
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir
from threading import Lock
from time import monotonic
from uuid import UUID

from fastapi import HTTPException, Request

from mini_agent.config import Settings
from mini_agent.schemas import RunRecord

SEED_DB = Path(__file__).resolve().parents[3] / "demo_data" / "mini_agent_demo.db"
SANDBOX_MODE = "public-demo-mock"
SAMPLE_FILE = "demo_calc.py"
SAMPLE_ORIGINAL = "def add(left, right):\n    return left - right\n"
SAMPLE_FIXED = "def add(left, right):\n    return left + right\n"


def prepare_demo_settings(settings: Settings) -> Settings:
    db_path = settings.db_path
    if "db_path" not in settings.model_fields_set:
        db_path = Path(gettempdir()) / "mini_agent.db"
    db_path = db_path.resolve()
    if db_path == SEED_DB.resolve():
        raise ValueError("The demo seed cannot be used as the working database")
    if not db_path.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Publish the complete copy atomically. A concurrent startup may win.
        with NamedTemporaryFile(dir=db_path.parent, delete=False) as staged:
            staged_path = Path(staged.name)
        try:
            shutil.copyfile(SEED_DB, staged_path)
            try:
                os.link(staged_path, db_path)
            except FileExistsError:
                pass
        finally:
            staged_path.unlink()
    return settings.model_copy(update={"db_path": db_path})


class PublicDemo:
    def __init__(self) -> None:
        self._directory = TemporaryDirectory(prefix="mini_agent_public_")
        self._root = Path(self._directory.name).resolve()
        self._requests: deque[tuple[float, str]] = deque()
        self._ip_counts: Counter[str] = Counter()
        self._lock = Lock()
        self._workers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="public-demo")

    def close(self) -> None:
        self._workers.shutdown()
        self._directory.cleanup()

    def submit(self, run: Callable[[], None]) -> None:
        self._workers.submit(run)

    def limit(self, request: Request) -> None:
        # Uvicorn resolves forwarded addresses only for configured trusted proxies.
        ip = request.client.host if request.client else "unknown"
        with self._lock:
            now = monotonic()
            while self._requests and self._requests[0][0] <= now - 60:
                _, expired_ip = self._requests.popleft()
                self._ip_counts[expired_ip] -= 1
                if not self._ip_counts[expired_ip]:
                    del self._ip_counts[expired_ip]
            if self._ip_counts[ip] >= 10 or len(self._requests) >= 120:
                raise HTTPException(
                    status_code=429,
                    detail="Public demo run limit reached. Try again in a minute.",
                    headers={"Retry-After": "60"},
                )
            self._requests.append((now, ip))
            self._ip_counts[ip] += 1

    def create_workspace(self, run: RunRecord) -> Path:
        workspace = self._root / run.run_id
        workspace.mkdir()
        (workspace / SAMPLE_FILE).write_text(SAMPLE_ORIGINAL, encoding="utf-8")
        return workspace

    def rollback_workspace(self, run: RunRecord) -> Path | None:
        if run.sandbox_mode != SANDBOX_MODE or run.status == "running":
            return None
        try:
            workspace = self._root / str(UUID(run.run_id))
        except ValueError:
            return None
        if workspace.resolve() == workspace and workspace.is_dir():
            return workspace
        return None
