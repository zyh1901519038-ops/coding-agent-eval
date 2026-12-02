"""Trusted child entry point. Start with -I -S, before importing workspace code.

The audit policy covers CPython operations. Hostile native code requires an OS
isolation boundary such as the container backend.
"""

import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path


def install(root: Path, temporary: Path, network: bool) -> None:
    writable = (root.resolve(), temporary.resolve())
    null_device = Path(os.devnull).resolve()
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
    single_paths = {
        "os.remove": 1,
        "os.rmdir": 1,
        "os.mkdir": 2,
        "os.chmod": 2,
        "os.chown": 3,
        "os.utime": 3,
        "os.truncate": None,
        "os.setxattr": None,
        "os.removexattr": None,
        "os.chflags": None,
    }
    forbidden = {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.spawn",
        "os.startfile",
        "os.kill",
        "os.killpg",
        "pty.spawn",
        "_winapi.CreateProcess",
        "webbrowser.open",
        "os.symlink",
        "os.link",
        "sys.settrace",
        "sys.setprofile",
        "sys.addaudithook",
    }

    def check_path(value: object, dir_fd: int | None = None, *, opening=False) -> None:
        if isinstance(value, int) or dir_fd not in (None, -1):
            raise PermissionError("sandbox: descriptor-relative mutation denied")
        entry = Path(os.fsdecode(value))
        path = entry.resolve()
        if opening and path == null_device:
            return
        # Unlink and rename mutate the directory entry, which can be on the
        # other side of a symlink from its resolved target.
        inside = any(path.is_relative_to(base) for base in writable)
        if not opening:
            parent = entry.parent.resolve()
            inside = inside and any(parent.is_relative_to(base) for base in writable)
        if not inside:
            raise PermissionError(f"sandbox: write outside workspace denied: {path}")
        if path.is_file() and path.stat().st_nlink > 1:
            raise PermissionError("sandbox: mutation of a multiply-linked file denied")

    def audit(event: str, args: tuple) -> None:
        if event in forbidden or event.startswith(
            (
                "ctypes.",
                "winreg.Set",
                "winreg.Delete",
                "winreg.Create",
                "winreg.Load",
                "winreg.Save",
                "winreg.Connect",
            )
        ):
            raise PermissionError(f"sandbox: {event} denied")
        if not network and event.startswith("socket.") and event != "socket.__new__":
            raise PermissionError(f"sandbox: network denied ({event})")
        if event == "open" and args[2] & write_flags:
            if args[0] not in (1, 2) and args[0] != os.devnull:
                check_path(args[0], opening=True)
        elif event in single_paths:
            index = single_paths[event]
            check_path(args[0], args[index] if index is not None else None)
        elif event == "os.rename":
            check_path(args[0], args[2])
            check_path(args[1], args[3])
        elif event == "shutil.rmtree":
            check_path(args[0], args[1] if len(args) > 1 else None)
        elif event == "sqlite3.connect":
            target = os.fsdecode(args[0])
            if target not in ("", ":memory:"):
                if target.startswith("file:"):
                    raise PermissionError("sandbox: sqlite3 URI connections denied")
                check_path(target, opening=True)

    # CPython's open audit event omits dir_fd, unlike its rename/remove events.
    original_open = os.open

    def guarded_open(path, flags, mode=0o777, *, dir_fd=None):
        if flags & write_flags:
            check_path(path, dir_fd, opening=True)
        return original_open(path, flags, mode, dir_fd=dir_fd)

    os.open = guarded_open
    sys.addaudithook(audit)


def run_git(args: list[str]) -> int:
    git, *command = args
    # Repository config can register programs (filters, hooks and diff drivers).
    # Inspect key names without expanding includes or executing repo helpers.
    config = subprocess.run(
        [git, "config", "--no-includes", "--null", "--list", "--name-only"],
        capture_output=True,
        check=True,
    )
    harmless = re.compile(
        rb"core\.(repositoryformatversion|filemode|bare|logallrefupdates|symlinks|ignorecase|"
        rb"autocrlf|precomposeunicode|fscache|longpaths|eol|safecrlf|quotepath|protectntfs|"
        rb"preloadindex|untrackedcache)|user\.(name|email)|"
        rb"remote\.[^.]+\.(url|fetch|pushurl|tagopt|prune)|"
        rb"branch\..+\.(remote|merge|description|base|rebase|pushremote|vscode-merge-base)|"
        rb"extensions\.(objectformat|worktreeconfig)|init\.defaultbranch|"
        rb"push\.(default|autosetupremote|followtags)|pull\.(rebase|ff)|"
        rb"(color|advice|i18n)\..+"
    )
    if any(not harmless.fullmatch(key) for key in config.stdout.split(b"\0") if key):
        raise PermissionError("sandbox: unsupported git repository configuration")
    flags = [
        "--no-pager",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.hooksPath=" + os.devnull,
        "-c",
        "submodule.recurse=false",
        "-c",
        "diff.ignoreSubmodules=all",
        "-c",
        "log.showSignature=false",
    ]
    if command[0] in {"log", "show", "diff"}:
        command[1:1] = ["--no-ext-diff", "--no-textconv"]
    if command[0] == "status":
        command.insert(1, "--ignore-submodules=all")
    return subprocess.call([git, *flags, *command])


def main() -> None:
    options = json.loads(sys.argv[1])
    command, *args = sys.argv[2:]
    if os.name == "posix":
        import resource

        for kind, limit in (
            (resource.RLIMIT_AS, options["memory"] * 1024**2),
            (resource.RLIMIT_CPU, options["timeout"] + 1),
            (resource.RLIMIT_NOFILE, 256),
        ):
            _, hard = resource.getrlimit(kind)
            bound = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
            try:
                resource.setrlimit(kind, (bound, bound))
            except (OSError, ValueError):
                if sys.platform != "darwin" or kind != resource.RLIMIT_AS:
                    raise
    if command == "git":
        sys.exit(run_git(args))
    if command == "version":
        print(sys.version)
        return
    root = Path(options["workspace"])
    sys.path.extend(options["packages"])
    sys.dont_write_bytecode = True
    # Import the installed test runner (and colorama on Windows/Py3.11) before
    # installing the audit hook and before exposing the untrusted project path.
    pytest_mod = None
    if command == "pytest":
        import pytest as pytest_mod

        if os.name == "nt":
            try:
                import colorama  # noqa: F401
            except ImportError:
                pass
    install(root, Path(options["temporary"]), options["network"])
    if command == "pytest":
        assert pytest_mod is not None
        sys.path.insert(0, str(Path.cwd()))
        sys.exit(pytest_mod.main(args))
    if command == "unittest":
        sys.path.insert(0, str(Path.cwd()))
        sys.argv = ["unittest", *args]
        runpy.run_module("unittest", run_name="__main__", alter_sys=True)
    else:
        sys.argv = args
        sys.path.insert(0, str(Path(args[0]).resolve().parent))
        runpy.run_path(args[0], run_name="__main__")


if __name__ == "__main__":
    main()
