"""CLI runner to execute the Gemma 4 agent in a target workspace directory."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any

from agent.events import AgentEvent, CompositeEventSink, EventSink, JsonlEventLogger
from agent.orchestrator import AgentOrchestrator, OrchestratorConfig, OrchestratorResult
from agent.verifier import VerifierConfig
from models.decider import DeciderClient, unload_default_runtime
from runtime.snapshots import TerminationStatus
from tools.web_tools import ENV_WEB_SEARCH_MODE

_PACKAGE_ROOT = Path(__file__).resolve().parent
_RUNS_DIR = _PACKAGE_ROOT / "data" / "runs"


def _load_dotenv_if_present() -> None:
    """Populate missing environment variables from a root ``.env`` file."""
    dotenv_path = _PACKAGE_ROOT / ".env"
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and ((value[0] == '"' and value[-1] == '"') or (value[0] == "'" and value[-1] == "'"))
        ):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


class _ConsoleEventPrinter:
    """Formats live ``AgentEvent`` updates for readable terminal inspection."""

    def __init__(self, *, show_thoughts: bool = True, show_answers: bool = False) -> None:
        self.show_thoughts = show_thoughts
        self.show_answers = show_answers

    def __call__(self, event: AgentEvent) -> None:
        d = event.data
        step = event.step_index

        if event.kind == "llm_request":
            attempt = d.get("attempt", 1)
            tokens = d.get("total_tokens", 0)
            print(
                f"\n[Step {step}] -> Calling {event.role} "
                f"(attempt {attempt}, {tokens} input tokens)...",
                flush=True,
            )
            return

        if event.kind == "llm_response":
            ms = d.get("duration_ms", 0)
            parse_ok = d.get("parse_ok", True)
            syms = d.get("selected_symbol_paths") or []
            sym_info = f", symbols={len(syms)}" if syms else ""
            status = "OK" if parse_ok else f"PARSE_ERROR: {d.get('parse_error', '')}"
            print(f"[Step {step}] <- {event.role} ({ms}ms{sym_info}) [{status}]", flush=True)

            thoughts = str(d.get("thoughts", "")).strip()
            if self.show_thoughts and thoughts:
                print("--- Thoughts ---", flush=True)
                print(thoughts, flush=True)
                print("----------------", flush=True)

            answer = str(d.get("answer", "")).strip()
            if self.show_answers and answer:
                print("--- Raw Answer ---", flush=True)
                print(answer, flush=True)
                print("------------------", flush=True)
            return

        if event.kind == "llm_error":
            print(f"[Step {step}] !! {event.role} error: {event.message}", flush=True)
            return

        if event.kind == "tool_executed":
            tool = d.get("tool", "tool")
            ok = "OK" if d.get("success") else "ERR"
            args = d.get("args") or {}
            args_preview = _compact_args(args)
            print(f"[Step {step}]    tool {tool}({args_preview}) -> {ok}", flush=True)
            if not d.get("success") and d.get("result_preview"):
                print(f"             {str(d['result_preview'])[:300]}", flush=True)
            return

        if event.kind == "verification":
            tag = "PASS" if d.get("passed") else "FAIL"
            print(f"[Step {step}]    verifier [{tag}]: {event.message}", flush=True)
            diag = str(d.get("diagnostics", "")).strip()
            if not d.get("passed") and diag:
                print(diag[:1200], flush=True)
            return

        if event.kind == "disk_rollback":
            print(f"[Step {step}] !! Disk rollback: {event.message}", flush=True)
            return

        if event.kind == "blocked":
            print(f"\n[Step {step}] ?? Agent blocked ({event.role}): {event.message}", flush=True)
            return

        if event.kind == "step_completed":
            status = "FAILED" if d.get("step_failed") else "OK"
            fails = d.get("consecutive_failures", 0)
            print(
                f"[Step {step}] == Step completed ({status}, consecutive_failures={fails})",
                flush=True,
            )
            return

        if event.kind == "terminated":
            status = d.get("status", "")
            print(f"\n[Step {step}] ** Terminated [{status}]: {event.message}", flush=True)


def _compact_args(args: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, val in args.items():
        if val is None:
            continue
        text = str(val).replace("\n", "\\n")
        if len(text) > 60:
            text = text[:57] + "..."
        parts.append(f"{key}={text!r}")
    return ", ".join(parts)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Gemma 4 agent on a specified workspace directory and task."
    )
    parser.add_argument(
        "--workspace",
        "-w",
        required=True,
        help="Target workspace directory where the agent will operate.",
    )
    goal_group = parser.add_mutually_exclusive_group()
    goal_group.add_argument(
        "--goal",
        "-g",
        default="",
        help="Task prompt for the agent.",
    )
    goal_group.add_argument(
        "--goal-file",
        default="",
        help="Path to a text/markdown file containing the task prompt.",
    )
    parser.add_argument(
        "--create-workspace",
        action="store_true",
        help="Create the workspace directory if it does not exist.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum orchestrator steps (default: 20).",
    )
    parser.add_argument(
        "--planner-interval",
        type=int,
        default=4,
        help="High-Level Planner interval in steps (default: 4).",
    )
    parser.add_argument(
        "--web-mode",
        choices=("auto", "google", "local"),
        default="auto",
        help="Web search mode (default: auto).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Disable auto-detected linter/test checks in WorkspaceVerifier.",
    )
    parser.add_argument(
        "--no-thoughts",
        action="store_true",
        help="Hide live model thoughts in terminal output (still saved in JSONL trace).",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Print raw XML responses from Gemma in terminal output.",
    )
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Do not write a JSONL trace file under data/runs/.",
    )
    return parser.parse_args(argv)


def _resolve_goal(args: argparse.Namespace) -> str:
    if args.goal_file:
        goal_path = Path(args.goal_file).expanduser().resolve()
        if not goal_path.is_file():
            raise SystemExit(f"Goal file does not exist: {goal_path}")
        goal = goal_path.read_text(encoding="utf-8").strip()
    elif args.goal:
        goal = str(args.goal).strip()
    else:
        try:
            goal = input("Enter task goal: ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise SystemExit(130) from exc

    if not goal:
        raise SystemExit("Task goal cannot be empty.")
    return goal


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_if_present()
    args = _parse_args(argv)

    workspace_path = Path(args.workspace).expanduser().resolve()
    if not workspace_path.exists():
        if args.create_workspace:
            workspace_path.mkdir(parents=True, exist_ok=True)
        else:
            print(
                f"Workspace directory does not exist: {workspace_path}\n"
                "Pass --create-workspace to create it automatically.",
                file=sys.stderr,
            )
            return 2
    if not workspace_path.is_dir():
        print(f"Workspace path is not a directory: {workspace_path}", file=sys.stderr)
        return 2

    goal = _resolve_goal(args)
    os.environ[ENV_WEB_SEARCH_MODE] = args.web_mode

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_sigint(signum: int, frame: Any) -> None:
        if not stop_event.is_set():
            stop_event.set()
            print(
                "\n[Interrupt received: stopping agent gracefully... press Ctrl+C again to force quit]",
                file=sys.stderr,
                flush=True,
            )
        else:
            signal.signal(signal.SIGINT, prev_sigint)
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_sigint)

    printer = _ConsoleEventPrinter(
        show_thoughts=not args.no_thoughts,
        show_answers=args.show_answers,
    )
    logger: JsonlEventLogger | None = None
    trace_path: Path | None = None
    sink: EventSink = printer

    if not args.no_trace:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        trace_path = _RUNS_DIR / f"cli_{stamp}.jsonl"
        logger = JsonlEventLogger(trace_path)
        sink = CompositeEventSink(printer, logger)

    print(f"Workspace : {workspace_path}")
    print(f"Goal      : {goal}")
    print(f"Web mode  : {args.web_mode}")
    if trace_path is not None:
        print(f"Trace     : {trace_path}")

    decider: DeciderClient | None = None
    result: OrchestratorResult | None = None

    try:
        decider = DeciderClient()
        config = OrchestratorConfig(
            max_steps=max(1, args.max_steps),
            high_level_planner_interval=max(1, args.planner_interval),
            verifier=VerifierConfig(run_syntax=True, auto_detect=not args.no_verify),
        )
        orchestrator = AgentOrchestrator.create_default(
            workspace_root=workspace_path,
            user_goal=goal,
            decider_client=decider,
            config=config,
            event_sink=sink,
            stop_event=stop_event,
        )

        result = orchestrator.run()
        while result.status == TerminationStatus.BLOCKED and not stop_event.is_set():
            print(f"\nAgent question: {result.pending_question}")
            try:
                reply = input("Your reply (empty to abort): ").strip()
            except (EOFError, KeyboardInterrupt):
                stop_event.set()
                break
            if not reply:
                stop_event.set()
                break
            result = orchestrator.resume_with_user_reply(reply)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if logger is not None:
            logger.close()
        if decider is not None:
            try:
                decider.unload()
            except Exception:  # noqa: BLE001
                pass
        try:
            unload_default_runtime()
        except Exception:  # noqa: BLE001
            pass

    if stop_event.is_set():
        print("\nRun stopped by user.")
        return 130

    if result is None:
        return 1

    print("\n=== Run Summary ===")
    print(f"Status         : {result.status.value}")
    print(f"Steps executed : {result.steps_executed}")
    if result.final_summary:
        print(f"Summary        : {result.final_summary}")
    if result.error:
        print(f"Error          : {result.error}")
    if trace_path is not None:
        print(f"Saved trace    : {trace_path} (viewable in web_ui.py)")

    return 0 if result.status == TerminationStatus.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())