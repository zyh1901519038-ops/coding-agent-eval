"""Policy-checked local commands and OS-level process-tree supervision."""

import contextlib
import ctypes
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

from .base import ExecResult, SandboxError, SandboxPolicy

# Keep a trusted copy for the lifetime of the agent, including when it edits
# a checkout of mini-agent itself. Each child gets a fresh private bootstrap.
_GUARD_SOURCE = Path(__file__).with_name("audit_guard.py").read_bytes()
META = re.compile(r"[;&|<>$\x60^%\r\n\x00]")
GIT_FLAGS = {
    "--short",
    "--branch",
    "--porcelain",
    "--porcelain=v1",
    "--porcelain=v2",
    "--stat",
    "--numstat",
    "--name-only",
    "--name-status",
    "--cached",
    "--staged",
    "--oneline",
    "--no-patch",
    "--patch",
    "--all",
    "--graph",
    "--decorate",
    "--no-color",
    "-s",
    "-b",
    "-n",
    "-p",
    "-i",
    "-F",
    "-w",
    "--",
}


def split_command(command: str) -> list[str]:
    if not isinstance(command, str) or not command.strip() or META.search(command):
        raise SandboxError("empty command or forbidden shell metacharacter")
    if os.name != "nt":
        return shlex.split(command)
    shell = ctypes.WinDLL("shell32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    count = ctypes.c_int()
    parse = shell.CommandLineToArgvW
    parse.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    argv = parse(command.strip(), ctypes.byref(count))
    if not argv:
        raise SandboxError("invalid Windows command line")
    try:
        return argv[: count.value]
    finally:
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree(argv)


def checked_command(argv: list[str], cwd: Path, root: Path) -> tuple[str, list[str]]:
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(arg, str) or META.search(arg) for arg in argv)
    ):
        raise SandboxError("invalid argument vector or forbidden shell metacharacter")
    name, *args = argv
    if name in {sys.executable, sys._base_executable} or (
        os.name == "nt"
        and os.path.normcase(os.path.normpath(name))
        in {
            os.path.normcase(os.path.normpath(sys.executable)),
            os.path.normcase(os.path.normpath(sys._base_executable)),
        }
    ):
        name = "python"
    if os.name == "nt":
        name = name.lower().removesuffix(".exe")
    if name == "git":
        if not args or args[0] not in {"status", "diff", "show", "log", "grep"}:
            raise SandboxError("only read-only git subcommands are allowed")
        for arg in args[1:]:
            if arg.startswith("-") and arg not in GIT_FLAGS and not re.fullmatch(r"-\d+", arg):
                raise SandboxError(f"unsupported git option: {arg}")
            if Path(arg).is_absolute() or ".." in Path(arg).parts:
                raise SandboxError("git path outside workspace")
        return name, args
    if any(arg.startswith("-c") for arg in args):
        raise SandboxError("inline commands and configuration overrides are disabled")
    if name in {"python", "python3"}:
        while args and args[0] in {"-B", "-u"}:
            args = args[1:]
        if args in (["--version"], ["-V"]):
            return "version", []
        if args[:2] in (["-m", "pytest"], ["-m", "unittest"]):
            return args[1], args[2:]
        if args and not args[0].startswith("-"):
            script = (cwd / args[0]).resolve()
            if script.is_relative_to(root) and script.suffix == ".py" and script.is_file():
                return "script", [str(script), *args[1:]]
        raise SandboxError("expected a workspace Python script, pytest or unittest")
    if name == "pytest":
        return name, args
    raise SandboxError(f"command is not allowed: {name}")


def host_executable(name: str, workspace: Path) -> str | None:
    """Resolve a host utility without launching executables supplied by the workspace."""
    filename = name + ".exe" if os.name == "nt" else name
    for directory in os.get_exec_path():
        base = Path(directory)
        if not base.is_absolute():
            continue
        found = shutil.which(str(base / filename))
        if found and not (path := Path(found).resolve()).is_relative_to(workspace):
            return str(path)
    return None


def clean_env(temporary: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "TEMP": str(temporary),
        "TMP": str(temporary),
        "TMPDIR": str(temporary),
        "HOME": str(temporary),
        "USERPROFILE": str(temporary),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_NO_LAZY_FETCH": "1",
        "PATH": os.defpath,
    }
    if os.name == "nt":
        system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        env.update(SystemRoot=str(system), PATH=str(system / "System32"))
    for key, value in (extra or {}).items():
        if key not in {"LANG", "LC_ALL", "TZ", "CI"}:
            raise SandboxError(f"environment override is not allowed: {key}")
        env[key] = value
    return env


class _WindowsJob:
    """Associate a suspended process with a job before its first instruction."""

    def __init__(self, memory_mb: int | None):
        from ctypes import wintypes as w

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        ptr = ctypes.c_size_t

        class Basic(ctypes.Structure):
            _fields_ = [
                ("process_time", ctypes.c_int64),
                ("job_time", ctypes.c_int64),
                ("flags", w.DWORD),
                ("working_min", ptr),
                ("working_max", ptr),
                ("active", w.DWORD),
                ("affinity", ptr),
                ("priority", w.DWORD),
                ("scheduling", w.DWORD),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("basic", Basic),
                ("io", ctypes.c_uint64 * 6),
                ("process_memory", ptr),
                ("job_memory", ptr),
                ("peak_process", ptr),
                ("peak_job", ptr),
            ]

        self.create = self.api("CreateJobObjectW", w.HANDLE, w.LPVOID, w.LPCWSTR)
        self.close_handle = self.api("CloseHandle", w.BOOL, w.HANDLE)
        self.handle = self.create(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limit = Extended()
        limit.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if memory_mb is not None:
            limit.basic.flags |= 0x100 | 0x200  # per process and aggregate job commit
            limit.process_memory = limit.job_memory = memory_mb * 1024**2
        configure = self.api(
            "SetInformationJobObject", w.BOOL, w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD
        )
        if not configure(self.handle, 9, ctypes.byref(limit), ctypes.sizeof(limit)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def api(self, name, returns, *args):
        fn = getattr(self.kernel, name)
        fn.restype, fn.argtypes = returns, args
        return fn

    def attach(self, proc: subprocess.Popen) -> None:
        from ctypes import wintypes as w

        class ThreadEntry(ctypes.Structure):
            _fields_ = [
                ("size", w.DWORD),
                ("usage", w.DWORD),
                ("tid", w.DWORD),
                ("pid", w.DWORD),
                ("priority", w.LONG),
                ("delta", w.LONG),
                ("flags", w.DWORD),
            ]

        assign = self.api("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
        if not assign(self.handle, int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Popen closes the primary thread handle. Recover it while the process
        # is still suspended (CREATE_SUSPENDED) and has exactly one thread.
        snapshot = self.api("CreateToolhelp32Snapshot", w.HANDLE, w.DWORD, w.DWORD)(4, 0)
        if snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = ThreadEntry(size=ctypes.sizeof(ThreadEntry))
            args = (w.HANDLE, ctypes.POINTER(ThreadEntry))
            more = self.api("Thread32First", w.BOOL, *args)(snapshot, ctypes.byref(entry))
            advance = self.api("Thread32Next", w.BOOL, *args)
            while more:
                if entry.pid == proc.pid:
                    thread = self.api("OpenThread", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)(
                        2, False, entry.tid
                    )
                    if not thread:
                        raise ctypes.WinError(ctypes.get_last_error())
                    try:
                        if self.api("ResumeThread", w.DWORD, w.HANDLE)(thread) == 0xFFFFFFFF:
                            raise ctypes.WinError(ctypes.get_last_error())
                        return
                    finally:
                        self.close_handle(thread)
                more = advance(snapshot, ctypes.byref(entry))
            raise SandboxError("suspended process has no primary thread")
        finally:
            self.close_handle(snapshot)

    def close(self) -> None:
        if self.handle:
            self.close_handle(self.handle)
            self.handle = None


class ProcessTree:
    """Own a child and its descendants until close(), including on normal exit."""

    def __init__(self, argv, *, memory_mb=None, **kwargs):
        self.job = _WindowsJob(memory_mb) if os.name == "nt" else None
        try:
            self.process = subprocess.Popen(
                argv,
                shell=False,
                start_new_session=os.name == "posix",
                creationflags=(0x4 | subprocess.CREATE_NO_WINDOW) if self.job else 0,
                **kwargs,
            )
            if self.job:
                try:
                    self.job.attach(self.process)
                except BaseException:
                    self.process.kill()
                    self.process.wait()
                    raise
        except BaseException:
            if self.job:
                self.job.close()
            raise
        self.closed = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.job:
            self.job.close()
        else:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()


def _drain(stream, result: list[str]) -> None:
    # Continue draining after the preview fills so the child cannot block on stdout.
    head, tail = bytearray(), bytearray()
    size = 0
    with stream:
        while chunk := stream.read(65536):
            size += len(chunk)
            take = min(44800 - len(head), len(chunk))
            head.extend(chunk[:take])
            tail.extend(chunk[take:])
            del tail[:-19200]
    marker = b"\n...[truncated]...\n" if size > 64000 else b""
    result.append((head + marker + tail).decode("utf-8", errors="replace"))


def capture(argv, cwd, env, timeout_s, memory_mb=None) -> ExecResult:
    started = time.monotonic()
    tree = ProcessTree(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        memory_mb=memory_mb,
    )
    outputs = [[], []]
    threads = [
        threading.Thread(target=_drain, args=(stream, result), daemon=True)
        for stream, result in zip((tree.process.stdout, tree.process.stderr), outputs, strict=True)
    ]
    timed_out = False
    try:
        for thread in threads:
            thread.start()
        tree.process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        tree.close()
        for thread in threads:
            thread.join()
    return ExecResult(
        exit_code=tree.process.returncode,
        timed_out=timed_out,
        stdout=outputs[0][0] if outputs[0] else "",
        stderr=outputs[1][0] if outputs[1] else "",
        duration_ms=(time.monotonic() - started) * 1000,
    )


class NativeSandbox:
    name = "native-win32" if os.name == "nt" else "native-posix"

    def __init__(self, policy: SandboxPolicy | None = None, workspace_root: Path | None = None):
        self.policy = policy or SandboxPolicy()
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None

    def exec(
        self,
        argv: list[str],
        cwd: Path,
        timeout_s: int = 20,
        env_extra: dict[str, str] | None = None,
        allow_network: bool = False,
    ) -> ExecResult:
        cwd = Path(cwd).resolve()
        root = self.workspace_root or cwd
        if not cwd.is_relative_to(root) or not cwd.is_dir() or timeout_s <= 0:
            raise SandboxError("invalid working directory or timeout")
        command, args = checked_command(argv, cwd, root)
        timeout = min(timeout_s, self.policy.timeout_s)
        with tempfile.TemporaryDirectory(prefix="mini-agent-") as temp:
            guard = Path(temp, "audit_guard.py")
            guard.write_bytes(_GUARD_SOURCE)
            env = clean_env(Path(temp), env_extra)
            env["GIT_CEILING_DIRECTORIES"] = str(root.parent)
            if command == "git":
                git = host_executable("git", root)
                if not git:
                    raise SandboxError("trusted git executable unavailable")
                args = [git, *args]
            options = {
                "workspace": str(root),
                "temporary": temp,
                "timeout": timeout,
                "network": self.policy.allow_network and allow_network,
                "memory": self.policy.memory_limit_mb,
                "packages": list(
                    dict.fromkeys(sysconfig.get_path(k) for k in ("purelib", "platlib"))
                ),
            }
            try:
                return capture(
                    [
                        sys._base_executable,
                        "-I",
                        "-S",
                        "-X",
                        "utf8",
                        str(guard),
                        json.dumps(options),
                        command,
                        *args,
                    ],
                    cwd,
                    env,
                    timeout,
                    self.policy.memory_limit_mb,
                )
            except OSError as exc:
                raise SandboxError(str(exc)) from exc
