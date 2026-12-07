"""FastAPI backend and run manager for the Coding Agent Web UI."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, AsyncIterator, Callable
import uuid

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.events import AgentEvent, CompositeEventSink, EventSink, JsonlEventLogger, emit_event
from agent.orchestrator import AgentOrchestrator, OrchestratorConfig, OrchestratorResult
from agent.verifier import VerifierConfig
from main import _load_dotenv_if_present
from models.base import ModelApiError
from models.decider import DeciderClient, unload_default_runtime
from runtime.snapshots import TerminationStatus

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_RUNS_DIR = _PACKAGE_ROOT / "data" / "runs"

TERMINAL_STATUSES = {
    TerminationStatus.COMPLETED.value,
    TerminationStatus.FAILED.value,
    TerminationStatus.MAX_STEPS_EXCEEDED.value,
    "STOPPED",
    "ERROR",
}


class StartRunRequest(BaseModel):
    workspace: str = Field(..., min_length=1)
    goal: str = Field(..., min_length=1)
    provider: str = Field(default="laguna")
    max_steps: int = Field(default=30, ge=1, le=200)
    max_executor_turns: int = Field(default=24, ge=1, le=50)
    no_verify: bool = Field(default=False)
    create_workspace: bool = Field(default=False)


class ReplyRunRequest(BaseModel):
    reply: str = Field(..., min_length=1)


class MkdirRequest(BaseModel):
    parent: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)


@dataclass
class RunSession:
    run_id: str
    workspace: str
    goal: str
    provider: str
    max_steps: int
    created_at: str
    max_executor_turns: int = 24
    log_path: Path | None = None
    status: str = TerminationStatus.RUNNING.value
    steps_executed: int = 0
    pending_question: str = ""
    final_summary: str = ""
    error: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    reply_queue: queue.Queue[str | None] = field(default_factory=queue.Queue)
    lock: threading.Lock = field(default_factory=threading.Lock)
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any] | None]]] = field(
        default_factory=list
    )

    def to_summary_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "run_id": self.run_id,
                "source": "live",
                "workspace": self.workspace,
                "goal": self.goal,
                "provider": self.provider,
                "max_steps": self.max_steps,
                "max_executor_turns": self.max_executor_turns,
                "created_at": self.created_at,
                "status": self.status,
                "steps_executed": self.steps_executed,
                "pending_question": self.pending_question,
                "final_summary": self.final_summary,
                "error": self.error,
                "event_count": len(self.events),
                "log_file": str(self.log_path) if self.log_path else "",
            }

    def add_event(self, event_dict: dict[str, Any]) -> None:
        with self.lock:
            event_dict = dict(event_dict)
            event_dict["_seq"] = len(self.events)
            self.events.append(event_dict)

            kind = event_dict.get("kind")
            step_idx = event_dict.get("step_index")
            if isinstance(step_idx, int):
                self.steps_executed = max(self.steps_executed, step_idx)

            data = event_dict.get("data") or {}
            if kind == "state_snapshot":
                snap_status = data.get("status")
                if snap_status:
                    self.status = str(snap_status)
            elif kind == "blocked":
                self.status = TerminationStatus.BLOCKED.value
                self.pending_question = str(event_dict.get("message") or "")
            elif kind == "terminated":
                term_status = data.get("status")
                if term_status:
                    self.status = str(term_status)
                if self.status == TerminationStatus.COMPLETED.value:
                    self.final_summary = str(event_dict.get("message") or "")

            subs = list(self.subscribers)

        for loop, sub_q in subs:
            try:
                loop.call_soon_threadsafe(sub_q.put_nowait, event_dict)
            except RuntimeError:
                pass

    def close_subscribers(self) -> None:
        with self.lock:
            subs = list(self.subscribers)
        for loop, sub_q in subs:
            try:
                loop.call_soon_threadsafe(sub_q.put_nowait, None)
            except RuntimeError:
                pass


def _default_orchestrator_factory(
    *,
    workspace_root: Path,
    user_goal: str,
    config: OrchestratorConfig,
    decider_client: Any,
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


def _parse_jsonl_run(path: Path) -> dict[str, Any] | None:
    """Read a historical JSONL trace file into summary + events."""
    if not path.is_file():
        return None
    events: list[dict[str, Any]] = []
    goal = ""
    workspace = ""
    provider = ""
    max_steps = None
    max_executor_turns = None
    status = "UNKNOWN"
    created_at = ""
    steps_executed = 0
    final_summary = ""
    error = ""

    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev["_seq"] = len(events)
        events.append(ev)

        if not created_at and ev.get("timestamp"):
            created_at = str(ev["timestamp"])
        step_idx = ev.get("step_index")
        if isinstance(step_idx, int):
            steps_executed = max(steps_executed, step_idx)

        kind = ev.get("kind")
        data = ev.get("data") or {}
        if kind == "run_meta":
            goal = str(data.get("goal") or goal)
            workspace = str(data.get("workspace") or workspace)
            provider = str(data.get("provider") or provider)
            max_steps = data.get("max_steps", max_steps)
            max_executor_turns = data.get("max_executor_turns", max_executor_turns)
        elif kind == "state_snapshot":
            if data.get("status"):
                status = str(data["status"])
            if not goal:
                entries = data.get("uncompressed_entries") or []
                for entry in entries:
                    if entry.get("role") == "user" and entry.get("content"):
                        goal = str(entry["content"])
                        break
        elif kind == "llm_response" and not workspace:
            sys_inst = str(data.get("system_instruction") or "")
            for sline in sys_inst.splitlines():
                if "- **Working Directory:**" in sline or sline.startswith("- Working Directory:"):
                    workspace = sline.split(":", 1)[1].strip().strip("`")
                    break
        elif kind == "terminated":
            if data.get("status"):
                status = str(data["status"])
            if status == TerminationStatus.COMPLETED.value:
                final_summary = str(ev.get("message") or "")
            elif ev.get("message"):
                error = str(ev.get("message") or "")

    if not created_at:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        created_at = mtime.isoformat(timespec="seconds")

    if status == "RUNNING" and events:
        status = "INTERRUPTED"

    return {
        "run_id": path.stem,
        "source": "history",
        "workspace": workspace,
        "goal": goal,
        "provider": provider,
        "max_steps": max_steps,
        "max_executor_turns": max_executor_turns,
        "created_at": created_at,
        "status": status,
        "steps_executed": steps_executed,
        "pending_question": "",
        "final_summary": final_summary,
        "error": error,
        "event_count": len(events),
        "log_file": str(path),
        "events": events,
    }


class AgentRunManager:
    """Manages agent execution threads, stop/resume signals, and trace history."""

    def __init__(
        self,
        *,
        runs_dir: Path = _RUNS_DIR,
        orchestrator_factory: Callable[..., Any] | None = None,
        decider_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._orchestrator_factory = orchestrator_factory or _default_orchestrator_factory
        self._decider_factory = decider_factory or DeciderClient
        self._sessions: dict[str, RunSession] = {}
        self._lock = threading.Lock()

    def active_run_id(self) -> str | None:
        with self._lock:
            for run_id, sess in self._sessions.items():
                if sess.status in {TerminationStatus.RUNNING.value, TerminationStatus.BLOCKED.value}:
                    return run_id
        return None

    def start_run(self, req: StartRunRequest) -> RunSession:
        _load_dotenv_if_present()
        provider = req.provider.strip().lower()
        if provider == "nemotron_bolt":
            provider = "nemotron-bolt"
        if provider not in {"laguna", "nemotron", "nemotron-bolt", "openai"}:
            raise ValueError("Provider must be 'laguna', 'nemotron', 'nemotron-bolt', or 'openai'.")

        workspace_root = Path(req.workspace).expanduser().resolve()
        if not workspace_root.exists():
            if req.create_workspace:
                workspace_root.mkdir(parents=True, exist_ok=True)
            else:
                raise ValueError(f"Workspace directory does not exist: {workspace_root}")
        if not workspace_root.is_dir():
            raise ValueError(f"Workspace path is not a directory: {workspace_root}")

        goal = req.goal.strip()
        if not goal:
            raise ValueError("Task goal cannot be empty.")

        with self._lock:
            for sess in self._sessions.values():
                if sess.status in {TerminationStatus.RUNNING.value, TerminationStatus.BLOCKED.value}:
                    raise RuntimeError(
                        f"Another run ({sess.run_id}) is currently {sess.status}. Stop it first."
                    )

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_id = f"ui_{stamp}_{uuid.uuid4().hex[:6]}"
            log_path = self.runs_dir / f"{run_id}.jsonl"
            session = RunSession(
                run_id=run_id,
                workspace=str(workspace_root),
                goal=goal,
                provider=provider,
                max_steps=req.max_steps,
                max_executor_turns=req.max_executor_turns,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                log_path=log_path,
            )
            self._sessions[run_id] = session

        worker = threading.Thread(
            target=self._run_worker,
            args=(session, req, workspace_root),
            name=f"agent-run-{run_id}",
            daemon=True,
        )
        worker.start()
        return session

    def _run_worker(self, session: RunSession, req: StartRunRequest, workspace_root: Path) -> None:
        jsonl_logger: JsonlEventLogger | None = None
        decider_client: Any = None

        def _memory_sink(event: AgentEvent) -> None:
            session.add_event(event.to_dict())

        try:
            jsonl_logger = JsonlEventLogger(session.log_path) if session.log_path else None
            sink = CompositeEventSink(_memory_sink, jsonl_logger)

            emit_event(
                sink,
                "run_meta",
                0,
                role="system",
                message="Run initialized",
                workspace=str(workspace_root),
                goal=session.goal,
                provider=session.provider,
                max_steps=req.max_steps,
                max_executor_turns=req.max_executor_turns,
            )

            config = OrchestratorConfig(
                max_steps=req.max_steps,
                max_executor_turns=req.max_executor_turns,
                provider=session.provider,
                verifier=VerifierConfig(
                    run_syntax=True,
                    auto_detect=not req.no_verify,
                ),
            )
            decider_client = self._decider_factory()
            orchestrator = self._orchestrator_factory(
                workspace_root=workspace_root,
                user_goal=session.goal,
                config=config,
                decider_client=decider_client,
                event_sink=sink,
                stop_event=session.stop_event,
            )

            result: OrchestratorResult = orchestrator.run()

            while result.status == TerminationStatus.BLOCKED and not session.stop_event.is_set():
                with session.lock:
                    session.status = TerminationStatus.BLOCKED.value
                    session.pending_question = result.pending_question or "Agent requires input."

                reply = session.reply_queue.get()
                if reply is None or session.stop_event.is_set():
                    session.stop_event.set()
                    emit_event(
                        sink,
                        "terminated",
                        session.steps_executed,
                        role="system",
                        message="Run stopped by user while awaiting input.",
                        status="STOPPED",
                    )
                    with session.lock:
                        session.status = "STOPPED"
                        session.pending_question = ""
                    break

                with session.lock:
                    session.status = TerminationStatus.RUNNING.value
                    session.pending_question = ""
                result = orchestrator.resume_with_user_reply(reply)

            with session.lock:
                if session.stop_event.is_set():
                    session.status = "STOPPED"
                elif result.status != TerminationStatus.BLOCKED:
                    session.status = result.status.value
                    session.steps_executed = result.steps_executed
                    session.final_summary = result.final_summary
                    session.error = result.error

        except (ModelApiError, ValueError, RuntimeError, Exception) as exc:  # noqa: BLE001
            with session.lock:
                session.status = "ERROR"
                session.error = str(exc)
            err_event = AgentEvent(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                kind="terminated",
                step_index=session.steps_executed,
                role="system",
                message=str(exc),
                data={"status": "ERROR"},
            )
            session.add_event(err_event.to_dict())
            if jsonl_logger is not None:
                jsonl_logger(err_event)
        finally:
            if jsonl_logger is not None:
                jsonl_logger.close()
            if decider_client is not None and hasattr(decider_client, "unload"):
                try:
                    decider_client.unload()
                except Exception:  # noqa: BLE001
                    pass
            try:
                unload_default_runtime()
            except Exception:  # noqa: BLE001
                pass
            session.close_subscribers()

    def stop_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(run_id)
        if session is None:
            raise KeyError(f"Run not found: {run_id}")
        session.stop_event.set()
        session.reply_queue.put(None)
        return session.to_summary_dict()

    def reply_run(self, run_id: str, reply: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(run_id)
        if session is None:
            raise KeyError(f"Run not found: {run_id}")
        with session.lock:
            if session.status != TerminationStatus.BLOCKED.value:
                raise RuntimeError(f"Run is not waiting for input (status={session.status}).")
        cleaned = reply.strip()
        if not cleaned:
            raise ValueError("Reply cannot be empty.")
        session.reply_queue.put(cleaned)
        return session.to_summary_dict()

    def list_runs(self, limit: int = 40) -> list[dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        with self._lock:
            for run_id, sess in self._sessions.items():
                summaries[run_id] = sess.to_summary_dict()

        if self.runs_dir.is_dir():
            files = sorted(
                self.runs_dir.glob("*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for path in files[:limit]:
                if path.stem in summaries:
                    continue
                parsed = _parse_jsonl_run(path)
                if parsed is not None:
                    parsed.pop("events", None)
                    summaries[path.stem] = parsed

        result = list(summaries.values())
        result.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return result[:limit]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            sess = self._sessions.get(run_id)
        if sess is not None:
            summary = sess.to_summary_dict()
            with sess.lock:
                summary["events"] = list(sess.events)
            return summary

        candidate = self.runs_dir / f"{run_id}.jsonl"
        if candidate.is_file():
            return _parse_jsonl_run(candidate)
        return None


def create_app(manager: AgentRunManager | None = None) -> FastAPI:
    """Create the FastAPI application."""
    run_manager = manager or AgentRunManager()
    app = FastAPI(title="Coding Agent UI", version="0.2.0")
    app.state.run_manager = run_manager

    @app.get("/")
    def index() -> FileResponse:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return FileResponse(
            html_path,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "active_run_id": run_manager.active_run_id(),
            "default_workspace": str(_PACKAGE_ROOT),
        }

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        return {
            "runs": run_manager.list_runs(),
            "active_run_id": run_manager.active_run_id(),
        }

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run_data = run_manager.get_run(run_id)
        if run_data is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run_data

    @app.post("/api/runs")
    def start_run(req: StartRunRequest) -> JSONResponse:
        try:
            sess = run_manager.start_run(req)
            return JSONResponse(status_code=201, content=sess.to_summary_dict())
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str) -> dict[str, Any]:
        try:
            return run_manager.stop_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id}/reply")
    def reply_run(run_id: str, req: ReplyRunRequest) -> dict[str, Any]:
        try:
            return run_manager.reply_run(run_id, req.reply)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        after: int = Query(default=-1, ge=-1),
    ) -> StreamingResponse:
        with run_manager._lock:
            sess = run_manager._sessions.get(run_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Live run '{run_id}' not found.")

        loop = asyncio.get_running_loop()
        sub_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        with sess.lock:
            backlog = [ev for ev in sess.events if int(ev.get("_seq", 0)) > after]
            is_done = sess.status in TERMINAL_STATUSES
            if not is_done:
                sess.subscribers.append((loop, sub_q))

        async def _event_gen() -> AsyncIterator[str]:
            try:
                last_sent = after
                for ev in backlog:
                    last_sent = max(last_sent, int(ev.get("_seq", 0)))
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

                if is_done:
                    yield f"event: done\ndata: {json.dumps({'status': sess.status})}\n\n"
                    return

                while True:
                    try:
                        item = await asyncio.wait_for(sub_q.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue

                    if item is None:
                        yield f"event: done\ndata: {json.dumps({'status': sess.status})}\n\n"
                        break

                    seq = int(item.get("_seq", 0))
                    if seq <= last_sent:
                        continue
                    last_sent = seq
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            finally:
                with sess.lock:
                    sess.subscribers = [(l, q) for (l, q) in sess.subscribers if q is not sub_q]

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/fs/list")
    def fs_list(
        path: str = Query(default=""),
        show_hidden: bool = Query(default=False),
    ) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path.strip() else Path.home().resolve()
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a valid directory: {target}")

        entries: list[dict[str, str]] = []
        try:
            for item in sorted(target.iterdir(), key=lambda p: p.name.lower()):
                if not item.is_dir():
                    continue
                if not show_hidden and item.name.startswith("."):
                    continue
                entries.append({"name": item.name, "path": str(item)})
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"Permission denied: {target}") from exc

        parent = str(target.parent) if target.parent != target else None
        quick_paths = [
            {"label": "Home", "path": str(Path.home().resolve())},
            {"label": "gemma_agent", "path": str(_PACKAGE_ROOT)},
            {"label": "Workspaces", "path": str((_PACKAGE_ROOT / "data" / "workspaces").resolve())},
            {"label": "/tmp", "path": "/tmp"},
        ]
        return {
            "current_path": str(target),
            "parent_path": parent,
            "entries": entries,
            "quick_paths": quick_paths,
        }

    @app.post("/api/fs/mkdir")
    def fs_mkdir(req: MkdirRequest) -> dict[str, str]:
        parent = Path(req.parent).expanduser().resolve()
        if not parent.is_dir():
            raise HTTPException(status_code=400, detail=f"Parent is not a directory: {parent}")
        name = req.name.strip()
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise HTTPException(status_code=400, detail="Invalid folder name.")
        new_dir = (parent / name).resolve()
        new_dir.mkdir(parents=True, exist_ok=True)
        return {"path": str(new_dir), "name": new_dir.name}

    @app.post("/api/fs/pick-native")
    def fs_pick_native() -> dict[str, Any]:
        if sys.platform != "darwin":
            raise HTTPException(status_code=501, detail="Native folder dialog is only supported on macOS.")
        script = 'POSIX path of (choose folder with prompt "Select Workspace Directory")'
        proc = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            return {"cancelled": True, "path": ""}
        chosen = proc.stdout.strip().rstrip("/") or "/"
        return {"cancelled": False, "path": chosen}

    return app


app = create_app()