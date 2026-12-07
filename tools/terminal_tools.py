"""Command-line execution tool and managed background process controller."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Optional

DEFAULT_TIMEOUT_SECONDS: float = 30.0
MAX_TIMEOUT_SECONDS: float = 300.0
MAX_OUTPUT_CHARS: int = 50_000
MAX_STREAM_BUFFER_CHARS: int = 120_000
DEFAULT_BG_WAIT_SECONDS: float = 1.5
MAX_BG_WAIT_SECONDS: float = 10.0
MAX_BG_LOG_LINES: int = 2_000
_PROJECT_VENV_NAMES = frozenset({".venv", "venv", ".env"})


def _json_error(message: str, **details: Any) -> str:
    """Serialize an error payload to a JSON string."""
    payload: dict[str, Any] = {
        "success": False,
        "error": message,
    }
    payload.update(details)
    return json.dumps(payload, ensure_ascii=False)


def _truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Truncate text if it exceeds maximum allowed characters."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    omitted = len(text) - max_chars
    return f"{truncated}\n... [Output truncated: omitted {omitted} characters, limit is {max_chars}]"


def _is_agent_venv_for_cwd(agent_venv: Path, cwd: Path) -> bool:
    """Return True only when ``cwd`` belongs to the project owning ``agent_venv``."""
    project_root = agent_venv.parent
    home_dir = Path.home().resolve()
    if project_root == home_dir or project_root == project_root.parent:
        return False
    if agent_venv.name not in _PROJECT_VENV_NAMES:
        return False
    return cwd == project_root or cwd.is_relative_to(project_root)


def _build_command_env(cwd: Path) -> dict[str, str]:
    """Build a non-interactive environment isolated from the agent's own virtualenv."""
    env = os.environ.copy()

    if sys.prefix != sys.base_prefix:
        agent_venv_raw = Path(sys.prefix)
        agent_venv_resolved = agent_venv_raw.resolve()
        if not _is_agent_venv_for_cwd(agent_venv_resolved, cwd):
            bin_dirname = "Scripts" if os.name == "nt" else "bin"
            excluded_raw = {
                os.path.normpath(str(agent_venv_raw / bin_dirname)),
                os.path.normpath(str(agent_venv_resolved / bin_dirname)),
                os.path.normpath(str(Path(sys.executable).parent)),
            }
            excluded_resolved = {
                str((agent_venv_resolved / bin_dirname).resolve()),
            }

            raw_path = env.get("PATH", "")
            if raw_path:
                kept_entries: list[str] = []
                for entry in raw_path.split(os.pathsep):
                    if not entry:
                        continue
                    norm_entry = os.path.normpath(entry)
                    try:
                        res_entry = str(Path(entry).resolve())
                    except OSError:
                        res_entry = norm_entry
                    if norm_entry in excluded_raw or res_entry in excluded_resolved:
                        continue
                    kept_entries.append(entry)
                env["PATH"] = os.pathsep.join(kept_entries)

            active_venv = env.get("VIRTUAL_ENV", "").strip()
            if active_venv:
                try:
                    active_venv_resolved = Path(active_venv).expanduser().resolve()
                except OSError:
                    active_venv_resolved = Path(active_venv)
                if (
                    active_venv_resolved == agent_venv_resolved
                    or os.path.normpath(active_venv) == os.path.normpath(str(agent_venv_raw))
                ):
                    env.pop("VIRTUAL_ENV", None)

            env.pop("__PYVENV_LAUNCHER__", None)

    env["CI"] = "1"
    env["DEBIAN_FRONTEND"] = "noninteractive"
    env["PAGER"] = "cat"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _resolve_cwd_for_command(cwd: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Validate and resolve optional working directory."""
    if not cwd:
        return None, None
    cwd_path = Path(cwd).expanduser().resolve()
    if not cwd_path.exists():
        return None, f"Working directory does not exist: {cwd}"
    if not cwd_path.is_dir():
        return None, f"Specified working directory is not a directory: {cwd}"
    return str(cwd_path), None


def _kill_process_group(pgid: int, proc: subprocess.Popen[str], sig: int = signal.SIGKILL) -> None:
    """Terminate a process group safely on POSIX or fallback to direct kill."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(pgid, sig)
            return
        except OSError:
            pass
    try:
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
    except OSError:
        pass


def _drain_stream(stream: Any, chunks: list[str], max_chars: int = MAX_STREAM_BUFFER_CHARS) -> None:
    """Read text chunks from a subprocess pipe up to a bounded character cap."""
    total_chars = 0
    truncated_marker_added = False
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if total_chars < max_chars:
                remaining = max_chars - total_chars
                pieces = chunk[:remaining]
                chunks.append(pieces)
                total_chars += len(pieces)
                if len(chunk) > remaining and not truncated_marker_added:
                    chunks.append("\n... [Stream buffer limit reached; remaining output discarded]")
                    truncated_marker_added = True
            elif not truncated_marker_added:
                chunks.append("\n... [Stream buffer limit reached; remaining output discarded]")
                truncated_marker_added = True
    except (OSError, ValueError):
        pass


def execute_command(
    command: str,
    timeout: Optional[float | int] = None,
    cwd: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> str:
    """Execute a self-contained terminal command with process-group cleanup and cancellation.

    Features:
    - Instant cancellation: polls ``stop_event`` and kills the process group immediately.
    - Process-group cleanup: always kills any lingering child processes in the command's
      process group when the command finishes, times out, or is cancelled.
    - Non-interactive execution & virtualenv isolation from the agent's own venv.
    """
    stripped_cmd = command.strip() if command else ""
    if not stripped_cmd:
        return _json_error("Command string cannot be empty", command=command)

    if stop_event is not None and stop_event.is_set():
        return json.dumps(
            {
                "success": False,
                "exit_code": 130,
                "cancelled": True,
                "stdout": "",
                "stderr": "Command cancelled by stop signal.",
                "error": "Command cancelled by stop signal.",
            },
            ensure_ascii=False,
        )

    if timeout is None:
        actual_timeout = DEFAULT_TIMEOUT_SECONDS
    else:
        try:
            parsed_timeout = float(timeout)
            if parsed_timeout <= 0:
                return _json_error(
                    f"Timeout must be greater than 0, got {timeout}",
                    command=command,
                )
            actual_timeout = min(parsed_timeout, MAX_TIMEOUT_SECONDS)
        except (ValueError, TypeError):
            return _json_error(
                f"Invalid timeout value: {timeout}",
                command=command,
            )

    resolved_cwd, cwd_error = _resolve_cwd_for_command(cwd)
    if cwd_error:
        return _json_error(cwd_error, command=command)

    effective_cwd = Path(resolved_cwd) if resolved_cwd else Path.cwd().resolve()
    env = _build_command_env(effective_cwd)

    try:
        proc = subprocess.Popen(
            stripped_cmd,
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=resolved_cwd,
            env=env,
            start_new_session=True,
        )
    except Exception as exc:  # noqa: BLE001
        return _json_error(f"Failed to execute command: {exc}")

    try:
        pgid = os.getpgid(proc.pid) if hasattr(os, "getpgid") else proc.pid
    except OSError:
        pgid = proc.pid

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    deadline = time.monotonic() + actual_timeout

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            if proc.poll() is not None:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            if stop_event is not None:
                if stop_event.wait(timeout=0.05):
                    cancelled = True
                    break
            else:
                time.sleep(0.05)
    finally:
        # Always reap the entire process group before joining reader threads so
        # backgrounded child processes cannot hold stdout/stderr pipes open.
        _kill_process_group(pgid, proc, signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    raw_stdout = "".join(stdout_chunks)
    raw_stderr = "".join(stderr_chunks)

    if cancelled:
        return json.dumps(
            {
                "success": False,
                "exit_code": 130,
                "cancelled": True,
                "stdout": _truncate_output(raw_stdout),
                "stderr": _truncate_output(raw_stderr or "Command cancelled by stop signal."),
                "error": "Command cancelled by stop signal.",
            },
            ensure_ascii=False,
        )

    if timed_out:
        return json.dumps(
            {
                "success": False,
                "exit_code": 124,
                "stdout": _truncate_output(raw_stdout),
                "stderr": _truncate_output(
                    raw_stderr or f"Command timed out after {actual_timeout:.1f}s."
                ),
                "error": f"Command timed out after {actual_timeout:.1f}s",
            },
            ensure_ascii=False,
        )

    stdout = _truncate_output(raw_stdout)
    stderr = _truncate_output(raw_stderr)
    exit_code = proc.returncode if proc.returncode is not None else 1
    success = exit_code == 0

    payload: dict[str, Any] = {
        "success": success,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
    }
    if not success:
        payload["error"] = f"Command failed with exit code {exit_code}"

    return json.dumps(payload, ensure_ascii=False)


@dataclass
class _ManagedProcess:
    """Active background subprocess tracked for log inspection and guaranteed cleanup."""

    process_id: str
    command: str
    cwd: str
    proc: subprocess.Popen[str]
    pgid: int
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_BG_LOG_LINES))
    total_lines_seen: int = 0
    read_cursor: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    reader_thread: threading.Thread | None = None


def _drain_managed_lines(entry: _ManagedProcess) -> None:
    stream = entry.proc.stdout
    if stream is None:
        return
    try:
        for line in stream:
            cleaned = line.rstrip("\r\n")
            with entry.lock:
                entry.lines.append(cleaned)
                entry.total_lines_seen += 1
    except (OSError, ValueError):
        pass


class BackgroundProcessManager:
    """Lifecycle-managed registry for long-lived background services within a run/step."""

    def __init__(self, default_cwd: str | Path = ".") -> None:
        self.default_cwd = Path(default_cwd).expanduser().resolve()
        self._lock = threading.Lock()
        self._seq = 0
        self._processes: dict[str, _ManagedProcess] = {}

    def _read_snapshot(self, entry: _ManagedProcess, *, tail_lines: int = 120) -> tuple[str, str]:
        with entry.lock:
            all_lines = list(entry.lines)
            total = entry.total_lines_seen
            oldest_index = total - len(all_lines)
            cursor = max(entry.read_cursor, oldest_index)
            new_start = cursor - oldest_index
            new_lines = all_lines[new_start:] if new_start < len(all_lines) else []
            entry.read_cursor = total
            tail = all_lines[-max(1, tail_lines) :] if all_lines else []
        return "\n".join(new_lines), "\n".join(tail)

    def _terminate_entry(self, entry: _ManagedProcess) -> tuple[Optional[int], str]:
        if entry.proc.poll() is None:
            _kill_process_group(entry.pgid, entry.proc, signal.SIGTERM)
            deadline = time.monotonic() + 1.0
            while entry.proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
        _kill_process_group(entry.pgid, entry.proc, signal.SIGKILL)
        try:
            entry.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        if entry.reader_thread is not None:
            entry.reader_thread.join(timeout=2.0)
        if entry.proc.stdout is not None:
            try:
                entry.proc.stdout.close()
            except OSError:
                pass
        _, tail = self._read_snapshot(entry, tail_lines=120)
        return entry.proc.returncode, _truncate_output(tail)

    def start(
        self,
        command: str,
        *,
        cwd: Optional[str] = None,
        wait_seconds: Optional[float | int] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> str:
        """Start a tracked background process and verify it remains alive during startup."""
        stripped_cmd = command.strip() if command else ""
        if not stripped_cmd:
            return _json_error("Command string cannot be empty", command=command)

        if stop_event is not None and stop_event.is_set():
            return _json_error("Cancelled by stop signal.", command=command)

        if wait_seconds is None:
            actual_wait = DEFAULT_BG_WAIT_SECONDS
        else:
            try:
                parsed = float(wait_seconds)
                if parsed < 0:
                    return _json_error(
                        f"wait_seconds must be >= 0, got {wait_seconds}",
                        command=command,
                    )
                actual_wait = min(parsed, MAX_BG_WAIT_SECONDS)
            except (ValueError, TypeError):
                return _json_error(f"Invalid wait_seconds value: {wait_seconds}", command=command)

        resolved_cwd, cwd_error = _resolve_cwd_for_command(cwd)
        if cwd_error:
            return _json_error(cwd_error, command=command)

        effective_cwd = Path(resolved_cwd) if resolved_cwd else self.default_cwd
        env = _build_command_env(effective_cwd)

        try:
            proc = subprocess.Popen(
                stripped_cmd,
                shell=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(effective_cwd),
                env=env,
                start_new_session=True,
            )
        except Exception as exc:  # noqa: BLE001
            return _json_error(f"Failed to start background process: {exc}", command=command)

        try:
            pgid = os.getpgid(proc.pid) if hasattr(os, "getpgid") else proc.pid
        except OSError:
            pgid = proc.pid

        with self._lock:
            self._seq += 1
            proc_id = f"proc_{self._seq}"
            entry = _ManagedProcess(
                process_id=proc_id,
                command=stripped_cmd,
                cwd=str(effective_cwd),
                proc=proc,
                pgid=pgid,
            )
            reader = threading.Thread(target=_drain_managed_lines, args=(entry,), daemon=True)
            entry.reader_thread = reader
            reader.start()
            self._processes[proc_id] = entry

        deadline = time.monotonic() + actual_wait
        cancelled = False
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            if proc.poll() is not None:
                break
            if stop_event is not None:
                if stop_event.wait(timeout=0.05):
                    cancelled = True
                    break
            else:
                time.sleep(0.05)

        if cancelled:
            with self._lock:
                self._processes.pop(proc_id, None)
            _, tail = self._terminate_entry(entry)
            return json.dumps(
                {
                    "success": False,
                    "process_id": proc_id,
                    "running": False,
                    "output": tail,
                    "error": "Background process cancelled by stop signal.",
                },
                ensure_ascii=False,
            )

        exit_code = proc.poll()
        if exit_code is not None:
            with self._lock:
                self._processes.pop(proc_id, None)
            _, tail = self._terminate_entry(entry)
            success = exit_code == 0
            payload: dict[str, Any] = {
                "success": success,
                "process_id": proc_id,
                "running": False,
                "exit_code": exit_code,
                "output": tail,
            }
            if not success:
                payload["error"] = f"Background process exited immediately with code {exit_code}."
            return json.dumps(payload, ensure_ascii=False)

        new_out, _ = self._read_snapshot(entry)
        return json.dumps(
            {
                "success": True,
                "process_id": proc_id,
                "pid": proc.pid,
                "running": True,
                "output": _truncate_output(new_out),
            },
            ensure_ascii=False,
        )

    def read(self, process_id: str, *, tail_lines: int = 120) -> str:
        """Read buffered output and liveness status for a tracked background process."""
        pid = (process_id or "").strip()
        if not pid:
            return _json_error("Parameter 'process_id' is required.")

        with self._lock:
            entry = self._processes.get(pid)
        if entry is None:
            return _json_error(f"Unknown or already stopped process_id: {pid!r}")

        exit_code = entry.proc.poll()
        running = exit_code is None
        new_out, tail_out = self._read_snapshot(entry, tail_lines=tail_lines)
        payload: dict[str, Any] = {
            "success": True,
            "process_id": pid,
            "running": running,
            "new_output": _truncate_output(new_out),
            "tail_output": _truncate_output(tail_out),
        }
        if not running:
            payload["exit_code"] = exit_code
            with self._lock:
                self._processes.pop(pid, None)
            self._terminate_entry(entry)
        return json.dumps(payload, ensure_ascii=False)

    def stop(self, process_id: Optional[str] = None) -> str:
        """Stop one tracked background process, or all active processes when omitted."""
        pid = (process_id or "").strip()
        if not pid or pid.lower() == "all":
            stopped = self.stop_all()
            return json.dumps(
                {
                    "success": True,
                    "stopped_processes": stopped,
                },
                ensure_ascii=False,
            )

        with self._lock:
            entry = self._processes.pop(pid, None)
        if entry is None:
            return _json_error(f"Unknown or already stopped process_id: {pid!r}")

        exit_code, tail = self._terminate_entry(entry)
        return json.dumps(
            {
                "success": True,
                "process_id": pid,
                "exit_code": exit_code,
                "output": tail,
            },
            ensure_ascii=False,
        )

    def stop_all(self) -> list[dict[str, Any]]:
        """Stop and reap every active background process managed by this instance."""
        with self._lock:
            entries = list(self._processes.values())
            self._processes.clear()

        results: list[dict[str, Any]] = []
        for entry in entries:
            exit_code, tail = self._terminate_entry(entry)
            results.append(
                {
                    "process_id": entry.process_id,
                    "command": entry.command,
                    "exit_code": exit_code,
                    "output_tail": tail[-1000:],
                }
            )
        return results