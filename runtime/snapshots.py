"""Agent state container and termination statuses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from runtime.agent_notes import AgentNotesStore
from runtime.dialog_history import DialogHistoryStore
from runtime.read_files import ReadFilesStore
from runtime.tool_results import ToolResultsStore


class TerminationStatus(str, Enum):
    """Deterministic lifecycle state of the orchestrator."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"


@dataclass(slots=True)
class AgentState:
    """Single source of truth for orchestrator execution state and context blocks."""

    workspace_root: Path
    dialog_history: DialogHistoryStore
    agent_notes: AgentNotesStore
    read_files: ReadFilesStore
    tool_results: ToolResultsStore
    step_index: int = 0
    max_steps: int = 30
    status: TerminationStatus = TerminationStatus.RUNNING
    todo_state: str = ""
    pending_user_question: str = ""
    final_summary: str = ""
    last_step_failed: bool = False

    @classmethod
    def create(
        cls,
        workspace_root: str | Path = ".",
        *,
        user_goal: str = "",
        max_steps: int = 30,
    ) -> AgentState:
        root = Path(workspace_root).expanduser().resolve()
        history = DialogHistoryStore()
        if user_goal.strip():
            history.add_user_message(user_goal)
        return cls(
            workspace_root=root,
            dialog_history=history,
            agent_notes=AgentNotesStore(),
            read_files=ReadFilesStore(root),
            tool_results=ToolResultsStore(root),
            max_steps=max_steps,
        )