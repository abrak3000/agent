"""Structured execution events and JSONL trace logger for the agent runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """Single lifecycle, prompt, tool, or verification event emitted during a run."""

    timestamp: str
    kind: str
    step_index: int
    role: str = ""
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "kind": self.kind,
            "step_index": self.step_index,
            "role": self.role,
            "message": self.message,
            "data": self.data,
        }


EventSink = Callable[[AgentEvent], None]


def emit_event(
    sink: EventSink | None,
    kind: str,
    step_index: int,
    *,
    role: str = "",
    message: str = "",
    **data: Any,
) -> AgentEvent:
    """Create an ``AgentEvent`` and forward it to ``sink`` if provided."""
    event = AgentEvent(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        kind=kind,
        step_index=step_index,
        role=role,
        message=message,
        data=data,
    )
    if sink is not None:
        sink(event)
    return event


class JsonlEventLogger:
    """Append-only JSONL session trace writer."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path).expanduser().resolve()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.log_path.open("a", encoding="utf-8")

    def __call__(self, event: AgentEvent) -> None:
        self._handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> JsonlEventLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CompositeEventSink:
    """Fan-out sink dispatching events to multiple downstream listeners."""

    def __init__(self, *sinks: EventSink | None) -> None:
        self._sinks = [s for s in sinks if s is not None]

    def __call__(self, event: AgentEvent) -> None:
        for sink in self._sinks:
            sink(event)