"""Unified CLI launcher and diagnostic report runner for the 2-role coding agent."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any, Callable, Sequence

try:
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel

    _HAS_RICH = True
except ModuleNotFoundError:
    _HAS_RICH = False
    Console = Any  # type: ignore[misc, assignment]

    def escape(text: str) -> str:
        return text

_MISSING_DEP_ERROR: ModuleNotFoundError | None = None
try:
    from agent.events import AgentEvent, CompositeEventSink, EventSink, JsonlEventLogger
    from agent.orchestrator import AgentOrchestrator, OrchestratorConfig, OrchestratorResult
    from agent.report import RunReportWriter
    from agent.verifier import VerifierConfig
    from models.base import ModelApiError
    from models.decider import DeciderClient, unload_default_runtime
    from runtime.snapshots import TerminationStatus
except ModuleNotFoundError as exc:
    _MISSING_DEP_ERROR = exc

_PACKAGE_ROOT = Path(__file__).resolve().parent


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


class PlainEventPrinter:
    """Stdlib terminal event printer used when ``rich`` is not installed."""

    def __init__(
        self,
        *,
        show_thoughts: bool = True,
        show_answers: bool = False,
    ) -> None:
        self.show_thoughts = show_thoughts
        self.show_answers = show_answers

    def __call__(self, event: AgentEvent) -> None:
        kind = event.kind
        step = event.step_index + 1
        d = event.data

        if kind == "prompt_compiled":
            total = d.get("total_tokens", 0)
            blocks = d.get("block_tokens", {})
            turn = d.get("executor_turn")
            max_turns = d.get("max_executor_turns")
            turn_info = f" Turn {turn}/{max_turns}" if turn and max_turns else ""
            token_summary = (
                f"sys={blocks.get('system_env', 0)} "
                f"hist={blocks.get('dialog_history', 0)} "
                f"notes={blocks.get('agent_notes', 0)} "
                f"sym={blocks.get('symbol_tables', 0)} "
                f"read={blocks.get('read_files', 0)} "
                f"tools={blocks.get('tool_results', 0)}"
            )
            print(
                f"[Step {step}{turn_info}] {event.role} | tokens: {total}/30000 ({token_summary})",
                flush=True,
            )
            return

        if kind == "llm_response":
            ms = d.get("duration_ms", 0)
            parse_ok = d.get("parse_ok", True)
            syms = d.get("selected_symbol_paths") or []
            sym_info = f", symbols={len(syms)}" if syms else ""
            status = "OK" if parse_ok else f"PARSE_ERROR: {d.get('parse_error', '')}"
            print(f"  <- {event.role} ({ms}ms{sym_info}) [{status}]", flush=True)
            thoughts = str(d.get("thoughts", "")).strip()
            if self.show_thoughts and thoughts:
                print("--- Thoughts ---", flush=True)
                print(thoughts, flush=True)
                print("----------------", flush=True)
            answer = str(d.get("answer", "")).strip()
            if self.show_answers and answer:
                print("--- Answer ---", flush=True)
                print(answer, flush=True)
                print("--------------", flush=True)
            return

        if kind == "step_planner_decision":
            print(
                f"  [Decision] status={d.get('status')} | notes={d.get('notes_mode')} | "
                f"todo_updated={d.get('todo_updated')}",
                flush=True,
            )
            return

        if kind == "harness_action":
            cat = d.get("category", "action")
            print(f"  [Harness:{cat}] {event.message}", flush=True)
            return

        if kind == "llm_error":
            print(f"  [LLM Error] {event.role}: {event.message}", flush=True)
            return

        if kind == "tool_executed":
            tool = str(d.get("tool", "?"))
            if d.get("duplicate_blocked"):
                badge = "DUP_BLOCKED"
            elif d.get("success", False):
                badge = "OK"
            else:
                badge = "ERR"
            args_preview = _compact_args(d.get("args") or {})
            print(f"  -> {event.role}: {tool}({args_preview}) [{badge}]", flush=True)
            if not d.get("success", False) and d.get("result_preview"):
                print(f"     {str(d['result_preview'])[:300]}", flush=True)
            return

        if kind == "verification":
            badge = "PASS" if d.get("passed", False) else "FAIL"
            print(f"  [Verifier] [{badge}] {event.message}", flush=True)
            diag = str(d.get("diagnostics", "")).strip()
            if not d.get("passed", False) and diag:
                print(diag[:1200], flush=True)
            return

        if kind == "blocked":
            print(f"  [Blocked] {event.message}", flush=True)
            return

        if kind == "step_completed":
            status_str = "failed" if d.get("step_failed", False) else "ok"
            print(f"[Step {step}] finished ({status_str})", flush=True)
            return

        if kind == "terminated":
            print(f"[Terminated: {d.get('status', '')}] {event.message}", flush=True)


class RichEventPrinter:
    """Formats live agent events cleanly to the terminal using ``rich``."""

    def __init__(
        self,
        console: Console,
        *,
        show_thoughts: bool = True,
        show_answers: bool = False,
    ) -> None:
        self.console = console
        self.show_thoughts = show_thoughts
        self.show_answers = show_answers

    def __call__(self, event: AgentEvent) -> None:
        kind = event.kind
        step = event.step_index + 1
        d = event.data

        if kind == "prompt_compiled":
            total = d.get("total_tokens", 0)
            blocks = d.get("block_tokens", {})
            turn = d.get("executor_turn")
            max_turns = d.get("max_executor_turns")
            turn_info = f" Turn {turn}/{max_turns}" if turn and max_turns else ""
            token_summary = (
                f"sys={blocks.get('system_env', 0)} "
                f"hist={blocks.get('dialog_history', 0)} "
                f"notes={blocks.get('agent_notes', 0)} "
                f"sym={blocks.get('symbol_tables', 0)} "
                f"read={blocks.get('read_files', 0)} "
                f"tools={blocks.get('tool_results', 0)}"
            )
            self.console.print(
                f"[cyan][Step {step}{turn_info}][/cyan] [bold]{escape(event.role)}[/bold] "
                f"| tokens: [bold]{total}/30000[/bold] ({token_summary})"
            )
            return

        if kind == "llm_response":
            ms = d.get("duration_ms", 0)
            parse_ok = d.get("parse_ok", True)
            syms = d.get("selected_symbol_paths") or []
            sym_info = f", symbols={len(syms)}" if syms else ""
            status = (
                "[green]OK[/green]"
                if parse_ok
                else f"[red]PARSE_ERROR: {escape(str(d.get('parse_error', '')))}[/red]"
            )
            self.console.print(
                f"  <- {escape(event.role)} ({ms}ms{sym_info}) [{status}]"
            )
            thoughts = str(d.get("thoughts", "")).strip()
            if self.show_thoughts and thoughts:
                self.console.print("[dim]--- Thoughts ---[/dim]")
                self.console.print(thoughts, markup=False)
                self.console.print("[dim]----------------[/dim]")
            answer = str(d.get("answer", "")).strip()
            if self.show_answers and answer:
                self.console.print("[dim]--- Answer ---[/dim]")
                self.console.print(answer, markup=False)
                self.console.print("[dim]--------------[/dim]")
            return

        if kind == "step_planner_decision":
            self.console.print(
                f"  [blue][Decision][/blue] status={escape(str(d.get('status', '')))} | "
                f"notes={escape(str(d.get('notes_mode', '')))} | "
                f"todo_updated={d.get('todo_updated')}"
            )
            return

        if kind == "harness_action":
            cat = escape(str(d.get("category", "action")))
            self.console.print(f"  [yellow][Harness:{cat}][/yellow] {escape(event.message)}")
            return

        if kind == "llm_error":
            self.console.print(
                f"  [red][LLM Error][/red] {escape(event.role)}: {escape(event.message)}"
            )
            return

        if kind == "tool_executed":
            tool = escape(str(d.get("tool", "?")))
            ok = d.get("success", False)
            if d.get("duplicate_blocked"):
                badge = "[yellow]DUP_BLOCKED[/yellow]"
            elif ok:
                badge = "[green]OK[/green]"
            else:
                badge = "[red]ERR[/red]"
            args_preview = escape(_compact_args(d.get("args") or {}))
            self.console.print(f"  -> {escape(event.role)}: [bold]{tool}[/bold]({args_preview}) [{badge}]")
            if not ok and d.get("result_preview"):
                self.console.print(f"     {str(d['result_preview'])[:300]}", markup=False)
            return

        if kind == "verification":
            passed = d.get("passed", False)
            badge = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
            self.console.print(f"  [Verifier] [{badge}] {escape(event.message)}")
            diag = str(d.get("diagnostics", "")).strip()
            if not passed and diag:
                self.console.print(diag[:1200], markup=False)
            return

        if kind == "blocked":
            self.console.print(f"  [yellow][Blocked][/yellow] {escape(event.message)}")
            return

        if kind == "step_completed":
            failed = d.get("step_failed", False)
            status_str = "[red]failed[/red]" if failed else "[green]ok[/green]"
            self.console.print(
                f"[dim][Step {step}] finished ({status_str})[/dim]"
            )
            return

        if kind == "terminated":
            status = escape(str(d.get("status", "")))
            self.console.print(
                f"[bold magenta][Terminated: {status}][/bold magenta] {escape(event.message)}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="gemma-agent",
        description="Run the 2-role coding agent on a workspace directory and save a diagnostic report.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=None,
        help="Target workspace directory (prompts interactively when omitted in interactive mode).",
    )
    goal_group = parser.add_mutually_exclusive_group()
    goal_group.add_argument(
        "-g",
        "--goal",
        default=None,
        help="Task prompt for the agent. If omitted, prompts interactively.",
    )
    goal_group.add_argument(
        "--goal-file",
        default=None,
        help="Path to a text/markdown file containing the task prompt.",
    )
    parser.add_argument(
        "--provider",
        choices=["laguna", "nemotron", "nemotron-bolt", "openai"],
        default=None,
        help="Model provider (default: MODEL_PROVIDER env var or 'laguna').",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional explicit model identifier override.",
    )
    parser.add_argument(
        "--create-workspace",
        action="store_true",
        help="Create the workspace directory if it does not exist.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=30,
        help="Maximum main orchestrator steps (default: 30).",
    )
    parser.add_argument(
        "--max-executor-turns",
        type=int,
        default=24,
        help="Maximum Executor tool-loop turns per step (default: 24).",
    )
    parser.add_argument(
        "--lint-cmd",
        default=None,
        help="Optional explicit static analysis / linter command for verification.",
    )
    parser.add_argument(
        "--no-verify",
        "--no-auto-verify",
        action="store_true",
        dest="no_verify",
        help="Disable auto-detected static analysis (keeps syntax checks enabled).",
    )
    parser.add_argument(
        "--no-thoughts",
        action="store_true",
        help="Hide live model thoughts in terminal output (still saved in report & JSONL trace).",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Print raw model text responses in terminal output (always saved in report).",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory where run folders (report.md + trace.jsonl) are saved (default: data/runs).",
    )
    parser.add_argument(
        "--report-file",
        default=None,
        help="Custom path for the Markdown diagnostic report (default: <run_dir>/report.md).",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Disable writing the Markdown diagnostic report file.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Custom path for JSONL session trace (default: <run_dir>/trace.jsonl).",
    )
    parser.add_argument(
        "--no-log",
        "--no-trace",
        action="store_true",
        dest="no_log",
        help="Disable writing the JSONL session trace file.",
    )
    return parser


def _allocate_run_dir(runs_dir: Path | None) -> Path:
    base = runs_dir.expanduser().resolve() if runs_dir is not None else (_PACKAGE_ROOT / "data" / "runs")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = base / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = base / f"run_{stamp}_{suffix:02d}"
        suffix += 1
    return candidate


def _default_orchestrator_factory(
    *,
    workspace_root: Path,
    user_goal: str,
    config: OrchestratorConfig,
    decider_client: DeciderClient,
    event_sink: EventSink,
    stop_event: threading.Event | None = None,
) -> AgentOrchestrator:
    return AgentOrchestrator.create_default(
        workspace_root=workspace_root,
        user_goal=user_goal,
        decider_client=decider_client,
        config=config,
        event_sink=event_sink,
        stop_event=stop_event,
    )


def _resolve_workspace(
    args: argparse.Namespace,
    input_fn: Callable[[str], str],
    print_err: Callable[[str], None],
) -> Path | None:
    interactive = args.workspace is None and args.goal is None and args.goal_file is None
    if args.workspace is not None:
        raw_ws = str(args.workspace).strip()
    elif interactive:
        entered = input_fn("Workspace directory [.]: ").strip()
        raw_ws = entered or "."
    else:
        raw_ws = "."

    workspace_root = Path(raw_ws).expanduser().resolve()
    if not workspace_root.exists():
        if args.create_workspace:
            workspace_root.mkdir(parents=True, exist_ok=True)
        elif interactive:
            answer = input_fn(f"Directory does not exist ({workspace_root}). Create it? [y/N]: ").strip().lower()
            if answer in {"y", "yes", "д", "да"}:
                workspace_root.mkdir(parents=True, exist_ok=True)
            else:
                print_err(f"Workspace directory does not exist: {workspace_root}")
                return None
        else:
            print_err(f"Workspace directory does not exist: {workspace_root}")
            return None

    if not workspace_root.is_dir():
        print_err(f"Workspace path is not a directory: {workspace_root}")
        return None
    return workspace_root


def _resolve_goal(args: argparse.Namespace, input_fn: Callable[[str], str]) -> str:
    if args.goal_file:
        goal_path = Path(args.goal_file).expanduser().resolve()
        if not goal_path.is_file():
            raise ValueError(f"Goal file does not exist: {goal_path}")
        return goal_path.read_text(encoding="utf-8").strip()
    if args.goal is not None:
        return str(args.goal).strip()

    raw_goal = input_fn("Task goal (or @path/to/file): ").strip()
    if raw_goal.startswith("@") and len(raw_goal) > 1:
        goal_path = Path(raw_goal[1:].strip()).expanduser().resolve()
        if not goal_path.is_file():
            raise ValueError(f"Goal file does not exist: {goal_path}")
        return goal_path.read_text(encoding="utf-8").strip()
    return raw_goal


def _print_preview_environment_status(missing_err: ModuleNotFoundError) -> None:
    print("gemma-agent (Coding Agent — 2 Roles)")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(
        f"Environment note: dependency '{missing_err.name}' is not installed in this container."
    )
    print("Run locally with project dependencies:")
    print("  uv run python main.py")
    print('  uv run python main.py -w <workspace> -g "<task>"')


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    orchestrator_factory: Callable[..., Any] | None = None,
    decider_factory: Callable[[], Any] | None = None,
    input_fn: Callable[[str], str] = input,
    console: Console | None = None,
) -> int:
    """Parse arguments, run the orchestrator loop, save report/trace, and return exit code."""
    _load_dotenv_if_present()
    if _MISSING_DEP_ERROR is not None:
        if argv is None and len(sys.argv) <= 1:
            _print_preview_environment_status(_MISSING_DEP_ERROR)
            return 0
        print(
            f"Error: Missing required dependency '{_MISSING_DEP_ERROR.name}'. "
            "Install project dependencies (e.g. 'uv sync') and try again.",
            file=sys.stderr,
        )
        return 2

    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = console if console is not None else (Console() if _HAS_RICH else None)

    def _print_msg(text: str) -> None:
        if out is not None:
            out.print(text)
        else:
            print(text)

    def _print_err(text: str) -> None:
        if out is not None and _HAS_RICH:
            out.print(f"[red]Error:[/red] {escape(text)}")
        else:
            print(f"Error: {text}", file=sys.stderr)

    try:
        workspace_root = _resolve_workspace(args, input_fn, _print_err)
    except (EOFError, KeyboardInterrupt):
        _print_msg("\nAborted.")
        return 130
    if workspace_root is None:
        return 2

    try:
        goal = _resolve_goal(args, input_fn)
    except (EOFError, KeyboardInterrupt):
        _print_msg("\nAborted.")
        return 130
    except ValueError as exc:
        _print_err(str(exc))
        return 2

    if not goal:
        _print_err("Task goal cannot be empty.")
        return 2

    runs_base = Path(args.runs_dir) if args.runs_dir else None
    run_dir: Path | None = None
    if (not args.no_log and not args.log_file) or (not args.no_report and not args.report_file):
        run_dir = _allocate_run_dir(runs_base)

    log_path: Path | None = None
    if not args.no_log:
        if args.log_file:
            log_path = Path(args.log_file).expanduser().resolve()
        else:
            assert run_dir is not None
            log_path = run_dir / "trace.jsonl"

    report_path: Path | None = None
    if not args.no_report:
        if args.report_file:
            report_path = Path(args.report_file).expanduser().resolve()
        else:
            assert run_dir is not None
            report_path = run_dir / "report.md"

    jsonl_logger = JsonlEventLogger(log_path) if log_path is not None else None
    effective_provider = (args.provider or os.environ.get("MODEL_PROVIDER", "laguna")).strip().lower()
    report_writer = (
        RunReportWriter(
            report_path,
            workspace_root=workspace_root,
            user_goal=goal,
            provider=effective_provider,
            model=(args.model or ""),
            trace_path=log_path,
        )
        if report_path is not None
        else None
    )

    terminal_printer: EventSink = (
        RichEventPrinter(
            out,
            show_thoughts=not args.no_thoughts,
            show_answers=args.show_answers,
        )
        if out is not None and _HAS_RICH
        else PlainEventPrinter(
            show_thoughts=not args.no_thoughts,
            show_answers=args.show_answers,
        )
    )
    sink = CompositeEventSink(terminal_printer, jsonl_logger, report_writer)

    decider_client: Any = None
    make_decider = decider_factory or DeciderClient
    make_orchestrator = orchestrator_factory or _default_orchestrator_factory
    stop_event = threading.Event()

    install_sigint = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if install_sigint else None

    def _handle_sigint(signum: int, frame: Any) -> None:
        del signum, frame
        if not stop_event.is_set():
            stop_event.set()
            _print_msg(
                "\nInterrupt received: stopping gracefully... (press Ctrl+C again to force quit)"
            )
        else:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            raise KeyboardInterrupt

    if install_sigint:
        signal.signal(signal.SIGINT, _handle_sigint)

    config = OrchestratorConfig(
        max_steps=max(1, args.max_steps),
        max_executor_turns=max(1, args.max_executor_turns),
        provider=args.provider,
        model=args.model,
        verifier=VerifierConfig(
            run_syntax=True,
            lint_command=args.lint_cmd,
            auto_detect=not args.no_verify,
        ),
    )

    try:
        decider_client = make_decider()
        orchestrator = make_orchestrator(
            workspace_root=workspace_root,
            user_goal=goal,
            config=config,
            decider_client=decider_client,
            event_sink=sink,
            stop_event=stop_event,
        )

        if out is not None and _HAS_RICH:
            out.print(
                Panel.fit(
                    f"[bold]Workspace:[/bold] {escape(str(workspace_root))}\n"
                    f"[bold]Provider:[/bold] {escape(effective_provider)}"
                    + (f" ({escape(args.model)})" if args.model else "")
                    + f"\n[bold]Goal:[/bold] {escape(goal)}\n"
                    f"[bold]Max steps:[/bold] {config.max_steps}\n"
                    f"[bold]Max executor turns/step:[/bold] {config.max_executor_turns}"
                    + (f"\n[bold]Report:[/bold] {escape(str(report_path))}" if report_path else ""),
                    title="Coding Agent (2 Roles)",
                )
            )
        else:
            print("=== Coding Agent (2 Roles) ===")
            print(f"Workspace : {workspace_root}")
            print(f"Provider  : {effective_provider}" + (f" ({args.model})" if args.model else ""))
            print(f"Goal      : {goal}")
            print(f"Steps/Turn: {config.max_steps} / {config.max_executor_turns}")
            if report_path:
                print(f"Report    : {report_path}")
            print("==============================", flush=True)

        result: OrchestratorResult = orchestrator.run()
        while result.status == TerminationStatus.BLOCKED and not stop_event.is_set():
            if out is not None and _HAS_RICH:
                out.print(
                    Panel(
                        escape(result.pending_question or "Agent requires your input to proceed."),
                        title="Agent Question",
                        border_style="yellow",
                    )
                )
            else:
                print(
                    f"\n[Agent Question] {result.pending_question or 'Agent requires your input to proceed.'}",
                    flush=True,
                )
            try:
                reply = input_fn("Your reply (empty to abort): ").strip()
            except (EOFError, KeyboardInterrupt):
                reply = ""
            if not reply:
                _print_msg("Aborted by user while awaiting input.")
                return 1
            result = orchestrator.resume_with_user_reply(reply)

        if stop_event.is_set():
            _print_msg("\nRun stopped by user.")
            return 130

        if result.status == TerminationStatus.COMPLETED:
            if out is not None and _HAS_RICH:
                out.print(
                    Panel(
                        escape(result.final_summary or "Task completed."),
                        title=f"COMPLETED in {result.steps_executed} step(s)",
                        border_style="green",
                    )
                )
            else:
                print(
                    f"\n=== COMPLETED in {result.steps_executed} step(s) ===\n"
                    f"{result.final_summary or 'Task completed.'}",
                    flush=True,
                )
            return 0

        details = result.error or result.final_summary or f"Ended with status {result.status.value}."
        if out is not None and _HAS_RICH:
            out.print(
                Panel(
                    escape(details),
                    title=f"{result.status.value} after {result.steps_executed} step(s)",
                    border_style="red",
                )
            )
        else:
            print(
                f"\n=== {result.status.value} after {result.steps_executed} step(s) ===\n{details}",
                flush=True,
            )
        return 1

    except KeyboardInterrupt:
        stop_event.set()
        _print_msg("\nInterrupted by user.")
        return 130
    except (ModelApiError, ValueError, RuntimeError) as exc:
        _print_err(f"Runtime error: {exc}")
        return 1
    finally:
        if install_sigint and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if report_writer is not None:
            report_writer.close()
        if jsonl_logger is not None:
            jsonl_logger.close()
        if report_path is not None:
            _print_msg(f"Diagnostic report : {report_path}")
        if log_path is not None:
            _print_msg(f"Session trace     : {log_path}")
        if decider_client is not None and hasattr(decider_client, "unload"):
            try:
                decider_client.unload()
            except Exception:  # noqa: BLE001
                pass
        try:
            unload_default_runtime()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(run_cli())