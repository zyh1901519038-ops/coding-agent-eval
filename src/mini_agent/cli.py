"""Unified command-line entry point for the mini-agent B1 package.

All concrete Pkg 1/2/3 modules are imported lazily inside command handlers so
`--help`, `--version`, `serve`, and independent unit tests never fail before
or outside full package integration.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import platform
import sys
import tempfile
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mini_agent import __version__
from mini_agent.config import Settings
from mini_agent.schemas import EvalConfig, RunEvent, RunRecord
from mini_agent.trace import TraceNotFoundError


def _configure_stdio_utf8() -> None:
    """Best-effort UTF-8 console output on Windows without breaking test capture."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _build_settings(
    *,
    db_path: Path | None = None,
    reports_dir: Path | None = None,
    model: str | None = None,
    max_turns: int | None = None,
    token_budget: int | None = None,
) -> Settings:
    overrides: dict[str, Any] = {}
    if db_path is not None:
        overrides["db_path"] = db_path
    if reports_dir is not None:
        overrides["reports_dir"] = reports_dir
    if model is not None:
        overrides["model"] = model
    if max_turns is not None:
        overrides["max_turns"] = max_turns
    if token_budget is not None:
        overrides["context_token_budget"] = token_budget
    return Settings(**overrides)


def _format_cli_event(event: RunEvent) -> str:
    payload = event.payload
    if event.event_type == "run_started":
        return (
            f"[start] run={event.run_id[:8]} strategy={payload.get('strategy')} "
            f"model={payload.get('model')}"
        )
    if event.event_type == "turn_started":
        return f"[turn {event.turn}] ---"
    if event.event_type == "context_compacted":
        return (
            f"[turn {event.turn}][compact] {payload.get('raw_tokens', 0)} -> "
            f"{payload.get('sent_tokens', 0)} tokens "
            f"(saved {payload.get('saved_tokens', 0)}, folded {payload.get('folded_count', 0)})"
        )
    if event.event_type == "tool_started":
        return (
            f"[turn {event.turn}][tool->] {payload.get('tool_name')} "
            f"({payload.get('tool_source', 'builtin')})"
        )
    if event.event_type == "tool_finished":
        status = "ok" if payload.get("ok", True) else "err"
        return (
            f"[turn {event.turn}][tool<-] {payload.get('tool_name')} "
            f"[{status}] ({payload.get('latency_ms', 0)}ms)"
        )
    if event.event_type == "llm_responded":
        thought = str(payload.get("thought") or payload.get("result_preview") or "").strip()
        snippet = thought[:100] + ("..." if len(thought) > 100 else "")
        return (
            f"[turn {event.turn}][llm] {payload.get('prompt_tokens', 0)}in/"
            f"{payload.get('completion_tokens', 0)}out {snippet}"
        )
    if event.event_type == "diff_updated":
        files = payload.get("files") or []
        file_count = payload.get("file_count", payload.get("count", len(files)))
        additions = payload.get("additions")
        deletions = payload.get("deletions")
        if additions is None:
            additions = sum(f.get("additions", 0) for f in files if isinstance(f, dict))
        if deletions is None:
            deletions = sum(f.get("deletions", 0) for f in files if isinstance(f, dict))
        return f"[diff] {file_count} file(s), +{additions}/-{deletions}"
    if event.event_type == "run_finished":
        return (
            f"[done] status={payload.get('status')} turns={payload.get('total_turns', 0)} "
            f"tokens={payload.get('total_tokens', 0)} duration={payload.get('duration_ms', 0)}ms"
        )
    return f"[{event.event_type}] {payload}"


def _cmd_run(args: argparse.Namespace) -> int:
    from mini_agent.web.app import CreateRunRequest, default_run_executor, load_default_store

    task_text = (args.task_flag or args.task or "").strip()
    if not task_text:
        print("Error: task prompt is required (pass positional task or --task).", file=sys.stderr)
        return 1

    workspace = Path(args.workspace).expanduser().resolve()
    if not workspace.exists() or not workspace.is_dir():
        print(f"Error: workspace directory not found: {args.workspace}", file=sys.stderr)
        return 1

    settings = _build_settings(
        db_path=args.db,
        model=args.model,
        max_turns=args.max_turns,
        token_budget=args.token_budget,
    )
    if args.mode == "live" and settings.api_key is None:
        print(
            "Error: live mode requires DEEPSEEK_API_KEY, LLM_API_KEY, or OPENAI_API_KEY.",
            file=sys.stderr,
        )
        return 1

    store = load_default_store(settings)
    resolved_model = args.model or ("mock" if args.mode == "mock" else settings.model)
    sandbox_mode = "native-win32" if platform.system() == "Windows" else "native-posix"
    if args.mode == "mock":
        sandbox_mode = f"{sandbox_mode}-mock"

    run = RunRecord(
        task=task_text,
        workspace=workspace,
        strategy=args.strategy,
        model=resolved_model,
        sandbox_mode=sandbox_mode,
        status="running",
    )
    store.create_run(run)

    req = CreateRunRequest(
        task=task_text,
        workspace=str(workspace),
        strategy=args.strategy,
        mode=args.mode,
        model=resolved_model,
        max_turns=args.max_turns,
        token_budget=args.token_budget,
    )

    def _on_event(event: RunEvent) -> None:
        if not args.json:
            print(_format_cli_event(event), flush=True)

    default_run_executor(run, req, _on_event, store, settings)
    detail = store.get_run_detail(run.run_id)

    if args.json:
        print(json.dumps(detail.model_dump(mode="json"), ensure_ascii=False, indent=2))
    else:
        print(f"\nRun ID: {detail.run.run_id}")
        if detail.run.final_answer:
            print(f"Answer: {detail.run.final_answer}")
    return 0 if detail.run.status == "completed" else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    from mini_agent.context.baseline import BaselineContextStrategy
    from mini_agent.context.optimized import OptimizedContextStrategy
    from mini_agent.core.loop import AgentRunner
    from mini_agent.llm.mock import ScriptedMockLLM
    from mini_agent.sandbox.native import NativeSandbox
    from mini_agent.tools.builtins import ToolRegistry
    from mini_agent.tools.diff_manager import DiffManager
    from mini_agent.web.app import (
        CreateRunRequest,
        EvalRunTriggerRequest,
        create_app,
        default_eval_executor,
        default_run_executor,
        load_default_store,
    )

    settings = _build_settings(db_path=args.db)
    store = load_default_store(settings)

    print("Running offline B1 demo...", flush=True)
    if args.workspace is None:
        demo_dir = Path(tempfile.mkdtemp(prefix="mini_agent_demo_"))
        (demo_dir / "demo_calc.py").write_text(
            "def add(a: int, b: int) -> int:\n"
            "    # Buggy implementation for offline demo\n"
            "    return a - b\n",
            encoding="utf-8",
        )
        sandbox = NativeSandbox(policy=settings.sandbox_policy, workspace_root=demo_dir)
        diff_manager = DiffManager(demo_dir)
        registry = ToolRegistry(
            workspace_root=demo_dir,
            sandbox=sandbox,
            diff_manager=diff_manager,
        )
        strategy_obj = (
            OptimizedContextStrategy()
            if args.strategy == "optimized"
            else BaselineContextStrategy()
        )
        script = [
            {
                "think": "Inspect demo workspace files.",
                "tool": "list_files",
                "args": {"dir": "."},
            },
            {
                "think": "Read demo_calc.py to locate the arithmetic bug.",
                "tool": "read_file",
                "args": {"path": "demo_calc.py"},
            },
            {
                "think": "Fix add() so it returns a + b instead of a - b.",
                "tool": "replace_in_file",
                "args": {
                    "path": "demo_calc.py",
                    "old": "    # Buggy implementation for offline demo\n    return a - b",
                    "new": "    # Fixed implementation\n    return a + b",
                },
            },
            {
                "think": "Inspect unified diff to confirm minimal patch.",
                "tool": "git_diff",
                "args": {},
            },
            {
                "final": "Fixed add(a, b) in demo_calc.py to return a + b and recorded diff.",
            },
        ]
        runner = AgentRunner(
            llm=ScriptedMockLLM(script, model="mock"),
            tools=registry,
            context_strategy=strategy_obj,
            trace_store=store,
            on_event=lambda ev: print(" ", _format_cli_event(ev), flush=True),
            diff_collector=diff_manager.get_diffs,
            settings=settings,
            model_name="mock",
            sandbox_mode="native-mock",
        )
        detail = runner.run(
            task="Demo: fix arithmetic bug in demo_calc.py and verify unified diff",
            workspace=demo_dir,
        )
    else:
        workspace = Path(args.workspace).expanduser().resolve()
        if not workspace.exists() or not workspace.is_dir():
            workspace = Path.cwd().resolve()

        run = RunRecord(
            task="Demo: inspect workspace structure and verify optimized context compaction",
            workspace=workspace,
            strategy=args.strategy,
            model="mock",
            sandbox_mode="native-mock",
            status="running",
        )
        store.create_run(run)
        req = CreateRunRequest(
            task=run.task,
            workspace=str(workspace),
            strategy=args.strategy,
            mode="mock",
            model="mock",
        )
        default_run_executor(
            run,
            req,
            lambda ev: print(" ", _format_cli_event(ev), flush=True),
            store,
            settings,
        )
        detail = store.get_run_detail(run.run_id)

    if detail.diffs:
        print("\nUnified Diff:", flush=True)
        for diff in detail.diffs:
            print(diff.unified_diff.rstrip(), flush=True)

    if args.with_eval:
        print("\nSeeding offline mock A/B eval comparison...", flush=True)
        outcome = default_eval_executor(
            EvalRunTriggerRequest(mode="mock", compare=True, wait=True),
            store,
            settings,
        )
        print(
            f"Eval A/B ready: baseline={outcome.get('baseline_eval_run_id')} "
            f"optimized={outcome.get('optimized_eval_run_id')}",
            flush=True,
        )

    print(f"\nDemo run completed: {detail.run.run_id} ({detail.run.total_tokens} tokens)")

    if args.serve:
        import uvicorn

        app = create_app(store=store, settings=settings)
        url = f"http://127.0.0.1:{args.port}"
        print(f"Serving demo console at {url} ...")
        if args.open:
            timer = threading.Timer(0.8, lambda: webbrowser.open(url))
            timer.daemon = True
            timer.start()
        uvicorn.run(app, host="127.0.0.1", port=args.port)

    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from mini_agent.eval.runner import EvalRunner
    from mini_agent.web.app import load_default_store

    settings = _build_settings(db_path=args.db, reports_dir=args.reports_dir, model=args.model)
    if args.mode == "live" and settings.api_key is None:
        print(
            "Error: live eval requires DEEPSEEK_API_KEY, LLM_API_KEY, or OPENAI_API_KEY.",
            file=sys.stderr,
        )
        return 1

    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else []
    store = load_default_store(settings)
    model_name = args.model or ("mock" if args.mode == "mock" else settings.model)

    cfg = EvalConfig(
        mode=args.mode,
        model=model_name,
        strategy=args.strategy,
        task_ids=task_ids,
        concurrency=args.concurrency,
        resume_eval_run_id=args.resume,
    )
    runner = EvalRunner(
        config=cfg,
        reports_dir=settings.reports_dir,
        trace_store=store,
        model=model_name,
    )

    if args.compare:
        comparison = runner.run_comparison(generate_report=True)
        b_rec = comparison.baseline.eval_run
        c_rec = comparison.candidate.eval_run
        print(
            f"[baseline] ({b_rec.eval_run_id}): Pass@1={b_rec.pass_rate * 100:.1f}% "
            f"({b_rec.passed_count}/{b_rec.task_count}) "
            f"AvgTokens={b_rec.avg_tokens:.0f} P95={b_rec.p95_latency_ms:.1f}ms"
        )
        print(
            f"[optimized] ({c_rec.eval_run_id}): Pass@1={c_rec.pass_rate * 100:.1f}% "
            f"({c_rec.passed_count}/{c_rec.task_count}) "
            f"AvgTokens={c_rec.avg_tokens:.0f} P95={c_rec.p95_latency_ms:.1f}ms"
        )
        if c_rec.report_md_path:
            print(f"Report MD:   {c_rec.report_md_path}")
        if c_rec.report_html_path:
            print(f"Report HTML: {c_rec.report_html_path}")
        return 0

    detail = runner.run()
    rec = detail.eval_run
    print(
        f"Eval ({rec.eval_run_id}) [{rec.strategy}/{rec.mode}]: "
        f"Pass@1={rec.pass_rate * 100:.1f}% ({rec.passed_count}/{rec.task_count}) "
        f"AvgTokens={rec.avg_tokens:.0f} P95={rec.p95_latency_ms:.1f}ms"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mini_agent.web.app import create_app

    settings = _build_settings(db_path=args.db)
    app = create_app(settings=settings)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{display_host}:{args.port}"
    print(f"mini-agent web console listening on {url}", flush=True)

    if args.open:
        timer = threading.Timer(0.8, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()

    if args.reload:
        uvicorn.run(
            "mini_agent.web.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_mcp_server(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).expanduser().resolve()
    if not workspace.exists() or not workspace.is_dir():
        print(f"Error: workspace directory not found: {args.workspace}", file=sys.stderr)
        return 1

    try:
        server_mod = importlib.import_module("mini_agent.mcp.builtin_server")
    except ImportError:
        print(
            "Error: built-in MCP server (mini_agent.mcp.builtin_server) is not installed yet.",
            file=sys.stderr,
        )
        return 1

    entry = getattr(server_mod, "run_server", None) or getattr(server_mod, "main", None)
    if not callable(entry):
        print(
            "Error: mini_agent.mcp.builtin_server exposes neither run_server nor main.",
            file=sys.stderr,
        )
        return 1

    sig = inspect.signature(entry)
    if "workspace" in sig.parameters:
        result = entry(workspace=workspace)
    elif len(sig.parameters) == 1:
        param_name = next(iter(sig.parameters))
        if param_name == "argv":
            result = entry(["--workspace", str(workspace)])
        else:
            result = entry(workspace)
    else:
        result = entry()
    return int(result) if isinstance(result, int) else 0


def _cmd_export(args: argparse.Namespace) -> int:
    from mini_agent.web.app import load_default_store, sanitize_filename_token

    settings = _build_settings(db_path=args.db)
    store = load_default_store(settings)

    try:
        if args.out == "-":
            with tempfile.TemporaryDirectory(prefix="mini_agent_cli_export_") as tmp_dir:
                tmp_path = Path(tmp_dir) / "export.jsonl"
                written = store.export_run_jsonl(args.run_id, tmp_path)
                sys.stdout.write(written.read_text(encoding="utf-8"))
            return 0

        target = (
            Path(args.out)
            if args.out
            else Path(f"run_{sanitize_filename_token(args.run_id)}.jsonl")
        )
        written = store.export_run_jsonl(args.run_id, target)
        print(f"Exported JSONL trace to {written}")
        return 0
    except TraceNotFoundError:
        print(f"Error: run_id not found: {args.run_id}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser and all B1 subcommands."""
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="B1 coding agent with local traces, reproducible evals, and web console",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # run
    p_run = subparsers.add_parser("run", help="Run the coding agent on a task")
    p_run.add_argument(
        "task",
        nargs="?",
        default=None,
        help="Task prompt for the coding agent (or pass --task)",
    )
    p_run.add_argument(
        "-t",
        "--task",
        dest="task_flag",
        default=None,
        help="Task prompt for the coding agent",
    )
    p_run.add_argument("-w", "--workspace", default=".", help="Workspace directory (default: .)")
    p_run.add_argument(
        "-s",
        "--strategy",
        choices=("baseline", "optimized"),
        default="optimized",
        help="Context management strategy (default: optimized)",
    )
    p_run.add_argument(
        "-m",
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Execution mode: offline mock or live LLM API (default: mock)",
    )
    p_run.add_argument("--model", default=None, help="Override LLM model name")
    p_run.add_argument("--max-turns", type=int, default=None, help="Maximum agent turns")
    p_run.add_argument("--token-budget", type=int, default=None, help="Context token budget")
    p_run.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    p_run.add_argument("--json", action="store_true", help="Print full RunDetail as JSON")
    p_run.set_defaults(handler=_cmd_run)

    # demo
    p_demo = subparsers.add_parser("demo", help="Run a zero-cost offline demonstration")
    p_demo.add_argument(
        "-w",
        "--workspace",
        default=None,
        help="Workspace directory (default: temporary self-contained demo workspace)",
    )
    p_demo.add_argument(
        "-s",
        "--strategy",
        choices=("baseline", "optimized"),
        default="optimized",
        help="Context strategy (default: optimized)",
    )
    p_demo.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    p_demo.add_argument(
        "--with-eval",
        action="store_true",
        help="Also seed an offline mock A/B eval comparison",
    )
    p_demo.add_argument("--serve", action="store_true", help="Start web console after demo")
    p_demo.add_argument("--port", type=int, default=8000, help="Web port when --serve is set")
    p_demo.add_argument("--open", action="store_true", help="Open browser when --serve is set")
    p_demo.set_defaults(handler=_cmd_demo)

    # eval
    p_eval = subparsers.add_parser("eval", help="Run benchmark evaluations and A/B comparisons")
    p_eval.add_argument(
        "-m",
        "--mode",
        choices=("mock", "live"),
        default="mock",
        help="Evaluation mode (default: mock)",
    )
    p_eval.add_argument(
        "-s",
        "--strategy",
        choices=("baseline", "optimized"),
        default="optimized",
        help="Single-run context strategy when --compare is not set",
    )
    p_eval.add_argument(
        "--compare",
        action="store_true",
        help="Run both baseline and optimized strategies for A/B comparison",
    )
    p_eval.add_argument("--model", default=None, help="Model ID for evaluation")
    p_eval.add_argument("--tasks", default=None, help="Comma-separated subset of task IDs")
    p_eval.add_argument(
        "--concurrency", type=int, default=1, help="Worker concurrency (default: 1)"
    )
    p_eval.add_argument("--resume", default=None, help="Resume an existing eval_run_id")
    p_eval.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    p_eval.add_argument(
        "--reports-dir", type=Path, default=None, help="Output directory for reports"
    )
    p_eval.set_defaults(handler=_cmd_eval)

    # serve
    p_serve = subparsers.add_parser("serve", help="Start the local FastAPI web console")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--open", action="store_true", help="Open console in default web browser")
    p_serve.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    p_serve.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload")
    p_serve.set_defaults(handler=_cmd_serve)

    # mcp-server
    p_mcp = subparsers.add_parser("mcp-server", help="Start the built-in stdio MCP code server")
    p_mcp.add_argument("-w", "--workspace", default=".", help="Workspace directory (default: .)")
    p_mcp.set_defaults(handler=_cmd_mcp_server)

    # export
    p_export = subparsers.add_parser("export", help="Export a run trace as JSONL")
    p_export.add_argument("run_id", help="Run ID to export")
    p_export.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output .jsonl file path (use '-' to print to stdout)",
    )
    p_export.add_argument("--db", type=Path, default=None, help="Override SQLite DB path")
    p_export.set_defaults(handler=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, dispatch to subcommand, and return process exit code."""
    _configure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
