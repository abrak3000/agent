"""Unified CLI runner and observability entrypoint for the 2-role coding agent."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import threading
from typing import Any, Callable, Sequence

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from agent.events import AgentEvent, CompositeEventSink, EventSink, JsonlEventLogger
from agent.orchestrator import AgentOrchestrator, OrchestratorConfig, OrchestratorResult
from agent.verifier import VerifierConfig
from models.base import ModelApiError
from models.decider import DeciderClient, unload_default_runtime
from runtime.snapshots import TerminationStatus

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


class RichEventPrinter:
    """Formats live agent events cleanly to the terminal."""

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
        step = event.step_index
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

        if kind == "llm_error":
            self.console.print(
                f"  [red][LLM Error][/red] {escape(event.role)}: {escape(event.message)}"
            )
            return

        if kind == "tool_executed":
            tool = escape(str(d.get("tool", "?")))
            ok = d.get("success", False)
            badge = "[green]OK[/green]" if ok else "[red]ERR[/red]"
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
        description="Run the 2-role coding agent on a workspace directory.",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        default=".",
        help="Target workspace directory (default: current directory).",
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
        help="Hide live model thoughts in terminal output (still saved in JSONL trace).",
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="Print raw model text responses in terminal output.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Path for JSONL session trace (default: data/runs/run_<timestamp>.jsonl).",
    )
    parser.add_argument(
        "--no-log",
        "--no-trace",
        action="store_true",
        dest="no_log",
        help="Disable writing the JSONL session trace file.",
    )
    return parser


def _default_log_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _PACKAGE_ROOT / "data" / "runs" / f"run_{stamp}.jsonl"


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


def _resolve_goal(args: argparse.Namespace, input_fn: Callable[[str], str]) -> str:
    if args.goal_file:
        goal_path = Path(args.goal_file).expanduser().resolve()
        if not goal_path.is_file():
            raise ValueError(f"Goal file does not exist: {goal_path}")
        return goal_path.read_text(encoding="utf-8").strip()
    if args.goal is not None:
        return str(args.goal).strip()
    return input_fn("Enter task goal: ").strip()


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    orchestrator_factory: Callable[..., Any] | None = None,
    decider_factory: Callable[[], Any] | None = None,
    input_fn: Callable[[str], str] = input,
    console: Console | None = None,
) -> int:
    """Parse arguments, run the orchestrator loop, handle BLOCKED prompts, and return exit code."""
    _load_dotenv_if_present()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = console or Console()

    workspace_root = Path(args.workspace).expanduser().resolve()
    if not workspace_root.exists():
        if args.create_workspace:
            workspace_root.mkdir(parents=True, exist_ok=True)
        else:
            out.print(f"[red]Error:[/red] Workspace directory does not exist: {workspace_root}")
            return 2
    if not workspace_root.is_dir():
        out.print(f"[red]Error:[/red] Workspace path is not a directory: {workspace_root}")
        return 2

    try:
        goal = _resolve_goal(args, input_fn)
    except (EOFError, KeyboardInterrupt):
        out.print("\nAborted.")
        return 130
    except ValueError as exc:
        out.print(f"[red]Error:[/red] {exc}")
        return 2

    if not goal:
        out.print("[red]Error:[/red] Task goal cannot be empty.")
        return 2

    jsonl_logger: JsonlEventLogger | None = None
    log_path: Path | None = None
    if not args.no_log:
        log_path = Path(args.log_file).expanduser().resolve() if args.log_file else _default_log_path()
        jsonl_logger = JsonlEventLogger(log_path)

    sink = CompositeEventSink(
        RichEventPrinter(
            out,
            show_thoughts=not args.no_thoughts,
            show_answers=args.show_answers,
        ),
        jsonl_logger,
    )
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
            out.print(
                "\n[yellow]Interrupt received: stopping gracefully... (press Ctrl+C again to force quit)[/yellow]"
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

        out.print(
            Panel.fit(
                f"[bold]Workspace:[/bold] {escape(str(workspace_root))}\n"
                f"[bold]Goal:[/bold] {escape(goal)}\n"
                f"[bold]Max steps:[/bold] {config.max_steps}\n"
                f"[bold]Max executor turns/step:[/bold] {config.max_executor_turns}",
                title="Coding Agent (2 Roles)",
            )
        )

        result: OrchestratorResult = orchestrator.run()
        while result.status == TerminationStatus.BLOCKED and not stop_event.is_set():
            out.print(
                Panel(
                    escape(result.pending_question or "Agent requires your input to proceed."),
                    title="Agent Question",
                    border_style="yellow",
                )
            )
            try:
                reply = input_fn("Your reply (empty to abort): ").strip()
            except (EOFError, KeyboardInterrupt):
                reply = ""
            if not reply:
                out.print("[yellow]Aborted by user while awaiting input.[/yellow]")
                return 1
            result = orchestrator.resume_with_user_reply(reply)

        if stop_event.is_set():
            out.print("\n[yellow]Run stopped by user.[/yellow]")
            return 130

        if result.status == TerminationStatus.COMPLETED:
            out.print(
                Panel(
                    escape(result.final_summary or "Task completed."),
                    title=f"COMPLETED in {result.steps_executed} step(s)",
                    border_style="green",
                )
            )
            return 0

        details = result.error or result.final_summary or f"Ended with status {result.status.value}."
        out.print(
            Panel(
                escape(details),
                title=f"{result.status.value} after {result.steps_executed} step(s)",
                border_style="red",
            )
        )
        return 1

    except KeyboardInterrupt:
        stop_event.set()
        out.print("\n[yellow]Interrupted by user.[/yellow]")
        return 130
    except (ModelApiError, ValueError, RuntimeError) as exc:
        out.print(f"[red]Runtime error:[/red] {escape(str(exc))}")
        return 1
    finally:
        if install_sigint and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if jsonl_logger is not None:
            jsonl_logger.close()
        if log_path is not None:
            out.print(f"[dim]Session trace: {escape(str(log_path))}[/dim]")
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