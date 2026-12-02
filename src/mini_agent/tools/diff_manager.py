"""Per-run byte snapshots, unified diffs and reversible file edits."""

import contextlib
import difflib
import hashlib
import os
import re
import stat
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from mini_agent.schemas import FileDiff

from .base import ToolError

IGNORED = frozenset(
    {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)


def _redirect(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def workspace_path(root: Path, relative: str) -> Path:
    if "\x00" in relative:
        raise ToolError(f"路径越界或无效: {relative!r}")
    path = Path(relative)
    if (
        path.anchor
        or ".." in path.parts
        or (
            os.name == "nt"
            and any(
                ":" in part or Path(part).is_reserved() or part.endswith((".", " "))
                for part in path.parts
            )
        )
    ):
        raise ToolError(f"路径越界或无效: {relative}")
    target = root.joinpath(path)
    # Reject redirections, including a tracked path redirected between edit and rollback.
    parent = root
    for part in path.parts:
        parent /= part
        try:
            if _redirect(parent):
                raise ToolError(f"linked workspace path: {relative}")
        except FileNotFoundError:
            break
    if not target.resolve().is_relative_to(root):
        raise ToolError(f"路径越界: {relative}")
    return target


def workspace_files(root: Path, *, ignored=IGNORED) -> Iterator[Path]:
    def raise_error(error):
        raise error

    for directory, dirs, names in os.walk(root, onerror=raise_error):
        base = Path(directory)
        dirs[:] = sorted(d for d in dirs if d not in ignored and not _redirect(base / d))
        for name in sorted(names):
            path = base / name
            if not _redirect(path) and path.is_file():
                yield path


@dataclass
class Snapshot:
    content: bytes | None
    mode: int | None
    sha256: str | None = field(init=False)
    diff_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self):
        self.sha256 = hashlib.sha256(self.content).hexdigest() if self.content is not None else None


def _read(path: Path) -> bytes | None:
    try:
        if not path.is_file() and path.exists():
            raise ToolError(f"expected a regular file: {path.name}")
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _publish(path: Path, content: bytes, mode: int | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            if mode is not None:
                staging.chmod(mode)
            staging.replace(path)
        finally:
            handle.close()
            staging.unlink(missing_ok=True)


def _make_diff(name: str, snapshot: Snapshot, new: bytes | None) -> FileDiff:
    old = snapshot.content
    before = "/dev/null" if old is None else f"a/{name}"
    after = "/dev/null" if new is None else f"b/{name}"
    additions = deletions = 0
    try:
        old_text = (old or b"").decode("utf-8")
        new_text = (new or b"").decode("utf-8")
    except UnicodeDecodeError:
        patch = f"Binary files {before} and {after} differ\n"
    else:
        if "\x00" in old_text or "\x00" in new_text:
            patch = f"Binary files {before} and {after} differ\n"
        else:
            lines = difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                before,
                after,
            )
            output = []
            for index, line in enumerate(lines):
                if index >= 2:
                    additions += line.startswith("+")
                    deletions += line.startswith("-")
                output.append(line)
                if not line.endswith("\n"):
                    output.append("\n\\ No newline at end of file\n")
            patch = "".join(output) or f"--- {before}\n+++ {after}\n"
    return FileDiff(
        diff_id=snapshot.diff_id,
        file_path=name,
        original_content=old,
        new_content=new,
        change_type="added" if old is None else "deleted" if new is None else "modified",
        additions=additions,
        deletions=deletions,
        unified_diff=patch,
    )


class DiffManager:
    def __init__(self, workspace_root: Path):
        self.root = Path(workspace_root).resolve(strict=True)
        self._originals: dict[str, Snapshot] = {}
        self._lock = threading.RLock()

    def snapshot(self, rel_path: str) -> Snapshot:
        with self._lock:
            path = workspace_path(self.root, rel_path)
            key = path.relative_to(self.root).as_posix()
            if key not in self._originals:
                data = _read(path)
                self._originals[key] = Snapshot(
                    data, path.stat().st_mode if data is not None else None
                )
            return self._originals[key]

    def write(self, rel_path: str, content: bytes) -> None:
        with self._lock:
            path = workspace_path(self.root, rel_path)
            self.snapshot(rel_path)
            mode = path.stat().st_mode if path.exists() else None
            _publish(path, content, mode)

    def replace(self, rel_path: str, old: str, new: str) -> None:
        with self._lock:
            if not old:
                raise ToolError("old must be nonempty")
            path = workspace_path(self.root, rel_path)
            if not path.is_file():
                raise ToolError(f"文件不存在: {rel_path}")
            data = path.read_bytes().decode("utf-8")
            literal = re.escape(old)
            if "\r" not in old:
                literal = literal.replace(re.escape("\n"), r"\r?\n")
            pattern = re.compile(literal)
            match = pattern.search(data)
            if not match:
                raise ToolError("未找到要替换的文本")
            if pattern.search(data, match.start() + 1):
                raise ToolError("匹配不唯一")
            if "\r\n" in match[0] or ("\r\n" in data and "\n" not in data.replace("\r\n", "")):
                new = new.replace("\r\n", "\n").replace("\n", "\r\n")
            self.write(
                rel_path, (data[: match.start()] + new + data[match.end() :]).encode("utf-8")
            )

    @contextlib.contextmanager
    def track_command(self):
        """External commands can edit, create or delete arbitrary workspace files."""
        # Spool the pre-command bytes to disk. An unchanged checkout (including
        # its virtual environment) must not consume its full size in agent RAM.
        with self._lock, tempfile.TemporaryFile() as backup:
            before = {}
            backup_name = str(backup.name)
            for path in workspace_files(self.root):
                name = path.relative_to(self.root).as_posix()
                if name in self._originals or str(path) == backup_name:
                    continue
                offset = backup.tell()
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    mode = os.fstat(source.fileno()).st_mode
                    while block := source.read(1024 * 1024):
                        backup.write(block)
                        digest.update(block)
                before[name] = (offset, backup.tell() - offset, mode, digest.digest())
            try:
                yield
            finally:
                after = {
                    p.relative_to(self.root).as_posix()
                    for p in workspace_files(self.root)
                    if str(p) != backup_name
                }
                for name, (offset, length, mode, digest) in before.items():
                    if name in after:
                        with workspace_path(self.root, name).open("rb") as current:
                            if hashlib.file_digest(current, "sha256").digest() == digest:
                                continue
                    backup.seek(offset)
                    self._originals[name] = Snapshot(backup.read(length), mode)
                for name in after - before.keys() - self._originals.keys():
                    self._originals[name] = Snapshot(None, None)

    def get_diffs(self) -> list[FileDiff]:
        with self._lock:
            result = []
            for name, original in sorted(self._originals.items()):
                new = _read(workspace_path(self.root, name))
                if original.content != new:
                    result.append(_make_diff(name, original, new))
            return result

    def rollback_file(self, rel_path: str) -> None:
        with self._lock:
            path = workspace_path(self.root, rel_path)
            name = path.relative_to(self.root).as_posix()
            if name not in self._originals:
                raise ToolError(f"no snapshot for {name}")
            original = self._originals[name]
            if original.content is None:
                path.unlink(missing_ok=True)
            else:
                _publish(path, original.content, original.mode)
            del self._originals[name]

    def register_snapshot(
        self, rel_path: str, original_content: bytes | None, mode: int | None = None
    ) -> str:
        """Seed a pre-change snapshot (e.g. from persisted FileDiff records) for rollback."""
        with self._lock:
            path = workspace_path(self.root, rel_path)
            name = path.relative_to(self.root).as_posix()
            self._originals[name] = Snapshot(original_content, mode)
            return name

    def rollback_all(self) -> None:
        with self._lock:
            for name in reversed(list(self._originals)):
                self.rollback_file(name)
