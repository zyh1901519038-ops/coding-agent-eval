import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mini_agent.sandbox import (
    DockerSandbox,
    ExecResult,
    NativeSandbox,
    SandboxBackend,
    SandboxError,
    SandboxPolicy,
    create_sandbox,
)
from mini_agent.sandbox.native import capture, split_command


def test_environment_and_private_temp(tmp_path, monkeypatch):
    names = ["DEEPSEEK_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "MY_PRIVATE_VALUE"]
    for name in names:
        monkeypatch.setenv(name, "sentinel")
    (tmp_path / "env.py").write_text(
        "import json, os, tempfile\nfrom pathlib import Path\n"
        "Path(tempfile.gettempdir(), 'created').touch()\nprint(json.dumps(dict(os.environ)))"
    )
    sandbox = NativeSandbox()
    assert isinstance(sandbox, SandboxBackend)
    result = sandbox.exec(["python", "env.py"], tmp_path, env_extra={"CI": "yes"})
    assert result.exit_code == 0, result.stderr
    env = json.loads(result.stdout)
    assert not set(names).intersection(env)
    assert env["CI"] == "yes"
    assert env["PYTHONUTF8"] == env["PYTHONNOUSERSITE"] == "1"
    assert not Path(env["TEMP"]).exists()
    with pytest.raises(SandboxError):
        sandbox.exec(["python", "env.py"], tmp_path, env_extra={"PATH": "."})


@pytest.mark.parametrize(
    "argv",
    [
        ["rm", "a"],
        ["sudo", "ls"],
        ["python", "-c", "print(1)"],
        ["python", "-Bc", "print(1)"],
        ["pytest", "-c", "config"],
        ["python", "-m", "pip"],
        ["git", "commit"],
        ["git", "status", "|", "more"],
        ["git", "diff", "--output=out"],
        ["git", "-c", "key=x", "log"],
    ],
)
def test_command_policy(argv, tmp_path):
    with pytest.raises(SandboxError):
        NativeSandbox().exec(argv, tmp_path)


def test_quoted_workspace_script_and_scope(tmp_path):
    root = tmp_path / "work"
    sub = root / "sub dir"
    sub.mkdir(parents=True)
    script = sub / "a b.py"
    script.write_text("print('passed')", encoding="utf-8")
    argv = split_command('python "sub dir' + os.sep + 'a b.py"')
    assert NativeSandbox(workspace_root=root).exec(argv, root).stdout.strip() == "passed"
    with pytest.raises(SandboxError):
        NativeSandbox(workspace_root=root).exec(["python", "--version"], tmp_path)


@pytest.mark.parametrize(
    "operation",
    [
        "outside.write_text('changed')",
        "outside.unlink()",
        "Path('local').rename(outside)",
        "outside.rename('local')",
        "os.mkdir(outside.parent / 'outside-dir')",
        "os.open(outside, os.O_WRONLY)",
        "sqlite3.connect(str(outside.parent / 'escape.db'))",
        "shutil.rmtree(outside.parent)",
        "subprocess.run([sys.executable, '--version'])",
        "socket.getaddrinfo('localhost', 80)",
        "socket.socket().connect(('127.0.0.1', 1))",
    ],
)
def test_guard_denies_operation(tmp_path, operation):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"original")
    (work / "local").touch()
    (work / "test.py").write_text(
        "import os, shutil, socket, sqlite3, subprocess, sys\nfrom pathlib import Path\n"
        f"outside=Path({str(outside)!r})\n" + operation,
        encoding="utf-8",
    )
    result = NativeSandbox().exec(["python", "test.py"], work)
    assert result.exit_code != 0 and "PermissionError: sandbox:" in result.stderr
    assert outside.read_bytes() == b"original"
    assert not (tmp_path / "outside-dir").exists()
    assert not (tmp_path / "escape.db").exists()


def test_network_requires_policy_and_request(tmp_path):
    (tmp_path / "net.py").write_text("import socket\nsocket.getaddrinfo('localhost', 80)")
    argv = ["python", "net.py"]
    assert NativeSandbox().exec(argv, tmp_path, allow_network=True).exit_code != 0
    sandbox = NativeSandbox(SandboxPolicy(allow_network=True))
    assert sandbox.exec(argv, tmp_path).exit_code != 0
    assert sandbox.exec(argv, tmp_path, allow_network=True).exit_code == 0


def test_guarded_pytest(tmp_path):
    (tmp_path / "thing.py").write_text("def add(a,b): return a+b")
    (tmp_path / "test_thing.py").write_text(
        "import sqlite3\nfrom thing import add\ndef test_add(tmp_path):\n"
        "    (tmp_path/'note').write_text('ok')\n"
        "    sqlite3.connect(':memory:').close()\n"
        "    assert add(1,2)==3\n"
    )
    result = NativeSandbox().exec(["python", "-B", "-m", "pytest", "-q"], tmp_path)
    assert result.exit_code == 0, result.stderr + result.stdout
    assert "1 passed" in result.stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_real_readonly_git(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "push.autosetupremote", "true"], check=True
    )
    subprocess.run(["git", "-C", str(tmp_path), "config", "branch.main.base", "main"], check=True)
    (tmp_path / "untracked.txt").touch()
    result = NativeSandbox().exec(["git", "status", "--short"], tmp_path)
    assert result.exit_code == 0, result.stderr
    assert "?? untracked.txt" in result.stdout
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "filter.evil.clean", "echo pwned"], check=True
    )
    blocked = NativeSandbox().exec(["git", "status", "--short"], tmp_path)
    assert blocked.exit_code != 0 and "unsupported git repository configuration" in blocked.stderr


def test_native_timeout_and_memory_limit(tmp_path):
    (tmp_path / "sleep.py").write_text("import time\ntime.sleep(10)")
    result = NativeSandbox(SandboxPolicy(timeout_s=1)).exec(["python", "sleep.py"], tmp_path)
    assert result.timed_out and result.duration_ms < 6000
    (tmp_path / "memory.py").write_text("data = bytearray(256 * 1024**2)")
    result = NativeSandbox(SandboxPolicy(memory_limit_mb=96)).exec(
        ["python", "memory.py"], tmp_path
    )
    assert result.exit_code != 0 and not result.timed_out


def test_timeout_kills_real_descendants(tmp_path):
    # Exercise the OS supervisor independently of the Python policy that forbids spawning.
    (tmp_path / "child.py").write_text(
        "from pathlib import Path\nimport time\nPath('child-ready').touch()\n"
        "time.sleep(2)\nPath('survived').touch()\n"
    )
    (tmp_path / "parent.py").write_text(
        "import subprocess, sys, time\nsubprocess.Popen([sys.executable, 'child.py'])\n"
        "time.sleep(20)\n"
    )
    result = capture([sys.executable, "parent.py"], tmp_path, None, 1)
    assert result.timed_out and (tmp_path / "child-ready").exists()
    time.sleep(2.1)
    assert not (tmp_path / "survived").exists()


def test_docker_probe_checks_daemon(monkeypatch):
    from mini_agent.sandbox import docker

    monkeypatch.setattr(docker, "host_executable", lambda *_: "docker")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1))
    assert not DockerSandbox.is_available()
    assert isinstance(create_sandbox(SandboxPolicy()), NativeSandbox)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0))
    assert isinstance(create_sandbox(SandboxPolicy()), DockerSandbox)
    assert isinstance(create_sandbox(prefer_docker=False), NativeSandbox)


def test_docker_execution_arguments_and_timeout_cleanup(tmp_path, monkeypatch):
    from mini_agent.sandbox import docker

    runs, cleanup = [], []
    monkeypatch.setattr(docker, "host_executable", lambda *_: "docker")

    def simulate(argv, *args):
        runs.append(argv)
        return ExecResult(exit_code=1, timed_out=True)

    monkeypatch.setattr(docker, "capture", simulate)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: cleanup.append(cmd))
    sub = tmp_path / "sub"
    sub.mkdir()
    box = DockerSandbox(SandboxPolicy(memory_limit_mb=256), tmp_path)
    result = box.exec(["python", "--version"], sub, allow_network=True)
    assert result.timed_out
    argv = runs[0]
    assert argv[:3] == ["docker", "run", "--rm"]
    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--memory") + 1] == "256m"
    assert argv[argv.index("-v") + 1] == f"{tmp_path}:/workspace"
    assert argv[argv.index("-w") + 1] == "/workspace/sub"
    assert cleanup == [["docker", "rm", "-f", argv[argv.index("--name") + 1]]]
