"""Container backend. The selected image supplies the project's test dependencies."""

import os
import subprocess
from pathlib import Path, PurePosixPath
from uuid import uuid4

from .base import ExecResult, SandboxBackend, SandboxError, SandboxPolicy
from .native import NativeSandbox, capture, checked_command, clean_env, host_executable


class DockerSandbox:
    name = "docker"

    def __init__(
        self,
        policy: SandboxPolicy | None = None,
        workspace_root: Path | None = None,
        image: str = "python:3.12-slim",
    ):
        self.policy = policy or SandboxPolicy()
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        self.image = image

    @staticmethod
    def is_available() -> bool:
        docker = host_executable("docker", Path.cwd().resolve())
        if not docker:
            return False
        try:
            return (
                subprocess.run(
                    [docker, "info", "--format", "{{.ServerVersion}}"],
                    timeout=3,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                ).returncode
                == 0
            )
        except (OSError, subprocess.TimeoutExpired):
            return False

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
        mount = PurePosixPath("/workspace")
        if command == "script":
            args[0] = str(mount / Path(args[0]).relative_to(root).as_posix())
            program = ["python", "-B", *args]
        elif command == "version":
            program = ["python", "--version"]
        elif command == "git":
            program = ["git", "--no-pager", *args]
        else:
            program = ["python", "-B", "-m", command, *args]
        docker = host_executable("docker", root)
        if not docker:
            raise SandboxError("docker executable unavailable")
        name = "mini-agent-" + uuid4().hex
        network = "bridge" if self.policy.allow_network and allow_network else "none"
        run = [
            docker,
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            network,
            "--memory",
            f"{self.policy.memory_limit_mb}m",
            "--cpus",
            "1.0",
            "--pids-limit",
            "128",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev",
            "-v",
            f"{root}:{mount}:ro" if command == "git" else f"{root}:{mount}",
            "-w",
            str(mount / cwd.relative_to(root).as_posix()),
        ]
        if os.name == "posix":
            run += ["--user", f"{os.getuid()}:{os.getgid()}"]
        clean_env(Path("/tmp"), env_extra)  # same environment override policy as native
        for key, value in {
            "HOME": "/tmp",
            "PYTHONUTF8": "1",
            "PYTHONNOUSERSITE": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            **(env_extra or {}),
        }.items():
            run += ["-e", f"{key}={value}"]
        # The Docker client uses its own host context. Only '-e' enters the container.
        result = None
        try:
            result = capture(
                run + [self.image, *program], cwd, None, min(timeout_s, self.policy.timeout_s)
            )
            return result
        finally:
            # Killing the local client doesn't stop a container owned by the daemon.
            # On normal completion --rm has already removed it.
            if result is None or result.timed_out:
                try:
                    subprocess.run(
                        [docker, "rm", "-f", name],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise SandboxError(f"could not confirm Docker cleanup of {name}") from exc


def create_sandbox(
    policy: SandboxPolicy | None = None,
    workspace_root: Path | None = None,
    *,
    prefer_docker: bool = True,
) -> SandboxBackend:
    effective = policy or SandboxPolicy()
    backend = DockerSandbox if (prefer_docker and DockerSandbox.is_available()) else NativeSandbox
    return backend(effective, workspace_root)
