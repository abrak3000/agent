"""Tests for the Gemma Agent Web UI FastAPI backend."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

from fastapi.testclient import TestClient

from agent.events import EventSink, emit_event
from agent.orchestrator import OrchestratorConfig, OrchestratorResult
from runtime.snapshots import TerminationStatus
from ui.server import AgentRunManager, create_app


class _FakeDecider:
    def unload(self) -> None:
        pass


class _FakeOrchestrator:
    def __init__(
        self,
        *,
        event_sink: EventSink,
        stop_event: threading.Event,
        mode: str = "complete",
    ) -> None:
        self.event_sink = event_sink
        self.stop_event = stop_event
        self.mode = mode

    def run(self) -> OrchestratorResult:
        emit_event(
            self.event_sink,
            "llm_request",
            0,
            role="executor",
            attempt=1,
            nonce="ab12",
            total_tokens=120,
            block_tokens={"system_env": 100, "active_task": 20},
        )
        if self.mode == "wait_stop":
            deadline = time.monotonic() + 5.0
            while not self.stop_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.02)
            emit_event(
                self.event_sink,
                "terminated",
                0,
                role="system",
                message="Stopped by user.",
                status="STOPPED",
            )
            return OrchestratorResult(status=TerminationStatus.FAILED, steps_executed=0)

        emit_event(
            self.event_sink,
            "llm_response",
            0,
            role="executor",
            attempt=1,
            nonce="ab12",
            duration_ms=42,
            total_tokens=120,
            thoughts="Inspecting files first.",
            answer="<summary_ab12>Read README</summary_ab12>",
            native_tool_calls=[{"function": {"name": "read_file", "arguments": {"file_path": "README.md"}}}],
            system_instruction="sys",
            question="q",
            parse_ok=True,
            parse_error="",
        )
        emit_event(
            self.event_sink,
            "tool_executed",
            0,
            role="executor",
            tool="read_file",
            success=True,
            args={"file_path": "README.md"},
            result_preview='{"content": "hello"}',
        )

        if self.mode == "blocked":
            emit_event(
                self.event_sink,
                "blocked",
                0,
                role="step_planner",
                message="Which port should I use?",
            )
            return OrchestratorResult(
                status=TerminationStatus.BLOCKED,
                steps_executed=0,
                pending_question="Which port should I use?",
            )

        emit_event(
            self.event_sink,
            "terminated",
            0,
            role="step_planner",
            message="All done.",
            status=TerminationStatus.COMPLETED.value,
        )
        return OrchestratorResult(
            status=TerminationStatus.COMPLETED,
            steps_executed=1,
            final_summary="All done.",
        )

    def resume_with_user_reply(self, reply: str) -> OrchestratorResult:
        emit_event(
            self.event_sink,
            "terminated",
            1,
            role="step_planner",
            message=f"Completed with reply: {reply}",
            status=TerminationStatus.COMPLETED.value,
        )
        return OrchestratorResult(
            status=TerminationStatus.COMPLETED,
            steps_executed=1,
            final_summary=f"Completed with reply: {reply}",
        )


def _make_client(tmp_path: Path, mode: str = "complete") -> TestClient:
    def _orch_factory(
        *,
        workspace_root: Path,
        user_goal: str,
        config: OrchestratorConfig,
        decider_client: Any,
        event_sink: EventSink,
        stop_event: threading.Event | None = None,
    ) -> _FakeOrchestrator:
        del workspace_root, user_goal, config, decider_client
        assert stop_event is not None
        return _FakeOrchestrator(event_sink=event_sink, stop_event=stop_event, mode=mode)

    manager = AgentRunManager(
        runs_dir=tmp_path / "runs",
        orchestrator_factory=_orch_factory,
        decider_factory=_FakeDecider,
    )
    return TestClient(create_app(manager))


def test_index_and_fs_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    assert "Gemma Agent" in res.text

    mk = client.post("/api/fs/mkdir", json={"parent": str(tmp_path), "name": "proj"})
    assert mk.status_code == 200
    assert (tmp_path / "proj").is_dir()

    ls = client.get("/api/fs/list", params={"path": str(tmp_path)})
    assert ls.status_code == 200
    names = [e["name"] for e in ls.json()["entries"]]
    assert "proj" in names


def test_run_lifecycle_and_full_trace(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    client = _make_client(tmp_path, mode="complete")

    start = client.post("/api/runs", json={"workspace": str(ws), "goal": "Test goal"})
    assert start.status_code == 201
    run_id = start.json()["run_id"]

    for _ in range(50):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] == "COMPLETED":
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Run did not complete in time")

    kinds = [e["kind"] for e in detail["events"]]
    assert "llm_request" in kinds
    assert "llm_response" in kinds
    assert "tool_executed" in kinds
    assert "terminated" in kinds

    resp_ev = next(e for e in detail["events"] if e["kind"] == "llm_response")
    assert resp_ev["data"]["thoughts"] == "Inspecting files first."
    assert resp_ev["data"]["answer"] == "<summary_ab12>Read README</summary_ab12>"


def test_stop_running_agent(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    client = _make_client(tmp_path, mode="wait_stop")

    start = client.post("/api/runs", json={"workspace": str(ws), "goal": "Long task"})
    assert start.status_code == 201
    run_id = start.json()["run_id"]

    time.sleep(0.05)
    stop = client.post(f"/api/runs/{run_id}/stop")
    assert stop.status_code == 200

    for _ in range(50):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] == "STOPPED":
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Run did not stop in time")


def test_blocked_and_reply(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    client = _make_client(tmp_path, mode="blocked")

    start = client.post("/api/runs", json={"workspace": str(ws), "goal": "Need input"})
    assert start.status_code == 201
    run_id = start.json()["run_id"]

    for _ in range(50):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] == "BLOCKED":
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Run did not reach BLOCKED")

    rep = client.post(f"/api/runs/{run_id}/reply", json={"reply": "8080"})
    assert rep.status_code == 200

    for _ in range(50):
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] == "COMPLETED":
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Run did not complete after reply")
    assert "8080" in detail["final_summary"]
