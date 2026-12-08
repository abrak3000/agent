"""Two-role orchestrator (Step Planner + bounded multi-turn Executor)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import threading
from typing import Any

from agent.events import EventSink, emit_event
from agent.roles import RoleExecutor, build_history_summarizer, format_tool_call_brief
from agent.verifier import VerificationResult, VerifierConfig, WorkspaceVerifier
from models.base import (
    ModelApiError,
    ModelCancelledError,
    ModelClientLike,
    assistant_message_from_response,
)
from models.decider_client import DeciderClient
from models.nemotron_client import (
    DEFAULT_BOLT_MODEL,
    DEFAULT_LAGUNA_MODEL,
    DEFAULT_LIGHTNING_MODEL,
    NemotronClient,
)
from runtime.decider_pipeline import DeciderPipeline
from runtime.dialog_history import SummarizerFn
from runtime.prompt_compiler import CompiledPrompt, HARD_INPUT_TOKEN_CEILING, PromptCompiler
from runtime.protocol import XmlProtocolError
from runtime.snapshot_store import SnapshotError, SnapshotStore
from runtime.snapshots import AgentState, TerminationStatus
from runtime.symbol_cache import ProjectFileMap, SymbolTableCache, build_project_file_map
from runtime.tokenizer import count_tokens
from tools.dispatcher import ToolDispatcher, ToolExecutionResult
from tools.file_tools import DEFAULT_LIST_MAX_DEPTH, _is_ignored_dir, _is_ignored_file

_READ_ONLY_TOOLS = frozenset(
    {"read_file", "get_symbol_code", "list_directory", "search_directory", "web_search"}
)
_MUTATING_TOOLS = frozenset({"create_file", "edit_file"})
_MAX_CONVERSATION_TOOL_TOKENS = 8_000
_SOFT_CONVERSATION_COMPACT_TOKENS = 24_500
_HARD_CONVERSATION_SAFETY_CEILING = HARD_INPUT_TOKEN_CEILING - 500
_COMPACT_NOTICE_PREFIX = "### Earlier Turns in This Step (Compacted)"


@dataclass(frozen=True, slots=True)
class OrchestratorConfig:
    """Runtime limits, provider selection, and verification configuration for a run."""

    max_steps: int = 30
    max_executor_turns: int = 24
    provider: str | None = None
    model: str | None = None
    verifier: VerifierConfig = VerifierConfig()


@dataclass(frozen=True, slots=True)
class OrchestratorResult:
    """Terminal or paused outcome of ``AgentOrchestrator.run``."""

    status: TerminationStatus
    steps_executed: int
    final_summary: str = ""
    pending_question: str = ""
    error: str = ""


def _canonical_call_key(
    action: str,
    params: dict[str, Any],
    workspace_root: Path,
) -> tuple[str, str]:
    """Normalize tool call arguments for duplicate detection within a step."""
    normalized: dict[str, Any] = {}
    for key, val in sorted(params.items()):
        if key in {"file_path", "directory_path", "cwd"} and val is not None:
            raw = str(val).strip()
            if raw:
                candidate = Path(raw).expanduser()
                if not candidate.is_absolute():
                    candidate = workspace_root / candidate
                normalized[key] = str(candidate.resolve())
                continue
        if key == "command" and val is not None:
            normalized[key] = " ".join(str(val).split())
            continue
        if isinstance(val, str):
            normalized[key] = val.strip()
        else:
            normalized[key] = val
    if action == "execute_command" and "cwd" not in normalized:
        normalized["cwd"] = str(workspace_root)
    if action == "search_directory" and "directory_path" not in normalized:
        normalized["directory_path"] = str(workspace_root)
    if action == "list_directory":
        if "directory_path" not in normalized:
            normalized["directory_path"] = str(workspace_root)
        if "max_depth" not in normalized:
            normalized["max_depth"] = DEFAULT_LIST_MAX_DEPTH
    return action, json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def _workspace_fingerprint(
    workspace_root: Path,
    max_files: int = 5_000,
) -> tuple[tuple[str, int, int], ...] | None:
    """Return a lightweight stat snapshot of visible workspace files."""
    entries: list[tuple[str, int, int]] = []
    try:
        for dirpath, dirnames, filenames in os.walk(workspace_root, topdown=True, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if not _is_ignored_dir(name))
            rel_dir = Path(dirpath).relative_to(workspace_root)
            for fname in sorted(filenames):
                if _is_ignored_file(fname):
                    continue
                full = Path(dirpath) / fname
                try:
                    st = full.stat()
                except OSError:
                    continue
                rel = fname if rel_dir == Path(".") else (rel_dir / fname).as_posix()
                entries.append((rel, st.st_mtime_ns, st.st_size))
                if len(entries) > max_files:
                    return None
    except OSError:
        return None
    return tuple(entries)


def _cap_conversation_tool_text(
    text: str,
    max_tokens: int = _MAX_CONVERSATION_TOOL_TOKENS,
) -> str:
    if max_tokens <= 0:
        return "{}"
    if not text or count_tokens(text) <= max_tokens:
        return text
    lines = text.splitlines()
    marker = "\n... [truncated to fit turn token budget]"
    low, high = 0, len(lines)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = "\n".join(lines[:mid]) + (marker if mid > 0 else "")
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if best:
        return best
    return text[: max(0, max_tokens * 3)] + marker


def _estimate_conversation_tokens(
    system_instruction: str,
    messages: list[dict[str, Any]],
) -> int:
    total = count_tokens(system_instruction)
    for msg in messages:
        total += count_tokens(str(msg.get("content") or ""))
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") or {}
            total += count_tokens(str(fn.get("name") or ""))
            raw_args = fn.get("arguments", {})
            args_text = (
                raw_args
                if isinstance(raw_args, str)
                else json.dumps(raw_args, ensure_ascii=False)
            )
            total += count_tokens(args_text)
    return total


def _group_executor_turns(
    messages: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Split ``messages[1:]`` into atomic ``(assistant, [tool, ...])`` turn groups."""
    groups: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    idx = 1
    while idx < len(messages):
        msg = messages[idx]
        if msg.get("role") == "assistant":
            tool_msgs: list[dict[str, Any]] = []
            j = idx + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                tool_msgs.append(messages[j])
                j += 1
            groups.append((msg, tool_msgs))
            idx = j
        else:
            idx += 1
    return groups


def _flatten_groups(
    base_user_msg: dict[str, Any],
    groups: list[tuple[dict[str, Any], list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    rebuilt: list[dict[str, Any]] = [base_user_msg]
    for asst, tools in groups:
        rebuilt.append(asst)
        rebuilt.extend(tools)
    return rebuilt


def _summarize_tool_payload_brief(
    tool_name: str,
    content: str,
    *,
    max_tokens: int = 180,
) -> str:
    if count_tokens(content) <= max_tokens:
        return content
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return _cap_conversation_tool_text(content, max_tokens)

    if not isinstance(parsed, dict):
        return _cap_conversation_tool_text(content, max_tokens)

    if tool_name in {"read_file", "get_symbol_code"} and parsed.get("success", True) is not False:
        return json.dumps(
            {
                "success": True,
                "compacted": True,
                "file_path": parsed.get("file_path"),
                "total_lines": parsed.get("total_lines"),
                "note": "Earlier file slice compacted; refer to Read Files or latest edits.",
            },
            ensure_ascii=False,
        )

    compact_dict: dict[str, Any] = {"compacted": True}
    for key in ("success", "file_path", "process_id", "running", "exit_code", "error"):
        if key in parsed:
            compact_dict[key] = parsed[key]
    for text_key in ("output", "content", "new_output", "tail_output", "snippet"):
        val = parsed.get(text_key)
        if isinstance(val, str) and val:
            compact_dict[text_key] = _cap_conversation_tool_text(val, max(64, max_tokens - 60))
            break
    rendered = json.dumps(compact_dict, ensure_ascii=False)
    if count_tokens(rendered) <= max_tokens:
        return rendered
    return _cap_conversation_tool_text(rendered, max_tokens)


def _compact_assistant_args(asst_msg: dict[str, Any]) -> dict[str, Any]:
    """Shrink bulky create_file / edit_file arguments in older completed turn groups."""
    tool_calls = asst_msg.get("tool_calls") or ()
    if not tool_calls:
        return asst_msg

    cloned = copy.deepcopy(asst_msg)
    for tc in cloned.get("tool_calls") or ():
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if name not in {"create_file", "edit_file"}:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except json.JSONDecodeError:
                continue
        elif isinstance(raw_args, dict):
            args_obj = dict(raw_args)
        else:
            continue
        if not isinstance(args_obj, dict):
            continue

        changed = False
        for field_name in ("content", "target", "replacement"):
            val = args_obj.get(field_name)
            if isinstance(val, str) and count_tokens(val) > 120:
                args_obj[field_name] = f"[compacted {len(val)} chars after write]"
                changed = True
        if changed:
            fn["arguments"] = args_obj if isinstance(raw_args, dict) else json.dumps(args_obj, ensure_ascii=False)
    return cloned


def _resolve_call_path(raw_path: Any, workspace_root: Path) -> str | None:
    raw = str(raw_path or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_root / candidate
    return str(candidate.resolve())


def _compact_executor_conversation(
    *,
    system_instruction: str,
    messages: list[dict[str, Any]],
    workspace_root: Path,
    ceiling: int = _HARD_CONVERSATION_SAFETY_CEILING,
    report_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Keep multi-turn Executor conversations strictly within the 30k-token ceiling."""
    if len(messages) <= 1:
        return messages

    tokens_initial = _estimate_conversation_tokens(system_instruction, messages)
    base_user_msg = dict(messages[0])
    groups = _group_executor_turns(messages)
    if not groups:
        return messages

    # 1. Always mark earlier read_file / get_symbol_code calls as superseded when a later
    #    turn wrote or re-read the exact same file.
    later_modified_or_read: set[str] = set()
    updated_groups: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    superseded_count = 0
    for asst, tools in reversed(groups):
        calls = asst.get("tool_calls") or ()
        call_by_id: dict[str, tuple[str, str | None]] = {}
        for tc in calls:
            tc_id = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args)
                except json.JSONDecodeError:
                    args_dict = {}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            fpath = (
                _resolve_call_path(args_dict.get("file_path"), workspace_root)
                if isinstance(args_dict, dict)
                else None
            )
            call_by_id[tc_id] = (name, fpath)

        new_tools: list[dict[str, Any]] = []
        for tmsg in tools:
            tcopy = dict(tmsg)
            tc_id = str(tcopy.get("tool_call_id") or "")
            tname = str(tcopy.get("name") or "")
            _, fpath = call_by_id.get(tc_id, (tname, None))
            if (
                tname in {"read_file", "get_symbol_code"}
                and fpath is not None
                and fpath in later_modified_or_read
            ):
                new_content = json.dumps(
                    {
                        "success": True,
                        "compacted": True,
                        "file_path": fpath,
                        "note": "Superseded by later read or edit in this step.",
                    },
                    ensure_ascii=False,
                )
                if tcopy.get("content") != new_content:
                    superseded_count += 1
                tcopy["content"] = new_content
            new_tools.append(tcopy)

        for tmsg in tools:
            tc_id = str(tmsg.get("tool_call_id") or "")
            cname, fpath = call_by_id.get(tc_id, (str(tmsg.get("name") or ""), None))
            if fpath and cname in {"create_file", "edit_file", "read_file"}:
                later_modified_or_read.add(fpath)

        updated_groups.append((asst, new_tools))

    groups = list(reversed(updated_groups))
    rebuilt = _flatten_groups(base_user_msg, groups)
    tokens_after_superseded = _estimate_conversation_tokens(system_instruction, rebuilt)
    if tokens_after_superseded <= _SOFT_CONVERSATION_COMPACT_TOKENS:
        if report_out is not None and superseded_count > 0:
            report_out.update(
                {
                    "tokens_before": tokens_initial,
                    "tokens_after": tokens_after_superseded,
                    "stages": ["superseded_reads"],
                    "superseded_reads": superseded_count,
                }
            )
        return rebuilt

    stages: list[str] = []
    if superseded_count > 0:
        stages.append("superseded_reads")

    # 2. Compact older turn groups (keeping the latest 2 turns verbatim when possible).
    protected_tail = min(2, len(groups))
    cutoff = len(groups) - protected_tail
    summarized_turns = 0
    for idx in range(cutoff):
        asst, tools = groups[idx]
        compacted_asst = _compact_assistant_args(asst)
        compacted_tools = [
            {
                **tmsg,
                "content": _summarize_tool_payload_brief(
                    str(tmsg.get("name") or ""),
                    str(tmsg.get("content") or ""),
                    max_tokens=160,
                ),
            }
            for tmsg in tools
        ]
        groups[idx] = (compacted_asst, compacted_tools)
        summarized_turns += 1
    if summarized_turns > 0:
        stages.append("summarized_older_turns")

    rebuilt = _flatten_groups(base_user_msg, groups)
    tokens_after_stage2 = _estimate_conversation_tokens(system_instruction, rebuilt)
    if tokens_after_stage2 <= ceiling:
        if report_out is not None:
            report_out.update(
                {
                    "tokens_before": tokens_initial,
                    "tokens_after": tokens_after_stage2,
                    "stages": stages,
                    "superseded_reads": superseded_count,
                    "summarized_turns": summarized_turns,
                }
            )
        return rebuilt

    # 3. Evict oldest turn groups atomically while keeping at least the latest turn group.
    evicted_summaries: list[str] = []
    evicted_turns = 0
    while len(groups) > 1 and _estimate_conversation_tokens(system_instruction, rebuilt) > ceiling:
        dropped_asst, dropped_tools = groups.pop(0)
        evicted_turns += 1
        briefs: list[str] = []
        for tc in dropped_asst.get("tool_calls") or ():
            fn = tc.get("function") or {}
            briefs.append(str(fn.get("name") or "tool"))
        outcomes = [str(t.get("name") or "tool") for t in dropped_tools]
        label = ", ".join(briefs or outcomes or ["turn"])
        evicted_summaries.append(f"- Executed [{label}]")

        base_text = str(messages[0].get("content") or "")
        compact_block = f"{_COMPACT_NOTICE_PREFIX}\n" + "\n".join(evicted_summaries[-12:])
        marker = "\n\n## Active Step Task & Constraints"
        if marker in base_text:
            head, tail = base_text.split(marker, 1)
            base_user_msg["content"] = f"{head}\n\n{compact_block}{marker}{tail}"
        else:
            base_user_msg["content"] = f"{base_text}\n\n{compact_block}"
        rebuilt = _flatten_groups(base_user_msg, groups)

    if evicted_turns > 0:
        stages.append("evicted_turn_groups")

    tokens_after_stage3 = _estimate_conversation_tokens(system_instruction, rebuilt)
    if tokens_after_stage3 <= ceiling:
        if report_out is not None:
            report_out.update(
                {
                    "tokens_before": tokens_initial,
                    "tokens_after": tokens_after_stage3,
                    "stages": stages,
                    "superseded_reads": superseded_count,
                    "summarized_turns": summarized_turns,
                    "evicted_turns": evicted_turns,
                }
            )
        return rebuilt

    # 4. Last resort: shrink tool outputs in the single remaining turn group and trim middle of initial prompt.
    last_asst, last_tools = groups[-1]
    shrunk_tools = [
        {
            **tmsg,
            "content": _summarize_tool_payload_brief(
                str(tmsg.get("name") or ""),
                str(tmsg.get("content") or ""),
                max_tokens=1_200,
            ),
        }
        for tmsg in last_tools
    ]
    groups[-1] = (_compact_assistant_args(last_asst), shrunk_tools)
    rebuilt = _flatten_groups(base_user_msg, groups)

    overflow = _estimate_conversation_tokens(system_instruction, rebuilt) - ceiling
    if overflow > 0:
        base_text = str(base_user_msg.get("content") or "")
        marker = "## Active Step Task & Constraints"
        if marker in base_text:
            idx = base_text.rfind(marker)
            prefix = base_text[:idx]
            active_tail = base_text[idx:]
            target_prefix_tokens = max(256, count_tokens(prefix) - overflow - 64)
            trimmed_prefix = _cap_conversation_tool_text(prefix, target_prefix_tokens)
            base_user_msg["content"] = f"{trimmed_prefix}\n\n{active_tail}"
        else:
            target_tokens = max(256, count_tokens(base_text) - overflow - 64)
            base_user_msg["content"] = _cap_conversation_tool_text(base_text, target_tokens)
        rebuilt = _flatten_groups(base_user_msg, groups)

    stages.append("trimmed_last_turn_or_prefix")
    if report_out is not None:
        report_out.update(
            {
                "tokens_before": tokens_initial,
                "tokens_after": _estimate_conversation_tokens(system_instruction, rebuilt),
                "stages": stages,
                "superseded_reads": superseded_count,
                "summarized_turns": summarized_turns,
                "evicted_turns": evicted_turns,
            }
        )
    return rebuilt


class AgentOrchestrator:
    """Orchestrator coordinating Step Planner and bounded multi-turn Executor."""

    def __init__(
        self,
        *,
        state: AgentState,
        roles: RoleExecutor,
        dispatcher: ToolDispatcher,
        verifier: WorkspaceVerifier,
        decider_pipeline: DeciderPipeline,
        symbol_cache: SymbolTableCache,
        max_executor_turns: int = 24,
        summarizer: SummarizerFn | None = None,
        event_sink: EventSink | None = None,
        stop_event: threading.Event | None = None,
        snapshots: SnapshotStore | None = None,
    ) -> None:
        self.state = state
        self.roles = roles
        self.dispatcher = dispatcher
        self.verifier = verifier
        self.decider_pipeline = decider_pipeline
        self.symbol_cache = symbol_cache
        self.max_executor_turns = max(1, max_executor_turns)
        self.summarizer = summarizer
        self.event_sink = event_sink
        self.stop_event = stop_event

        self._snapshots = snapshots
        self._snapshot_started = False
        self._snapshot_step_start: str | None = None
        self._pending_paths: set[str] = set()
        self._step_modified_paths: set[str] = set()

    @classmethod
    def create_default(
        cls,
        *,
        workspace_root: str | Path,
        user_goal: str,
        model_client: ModelClientLike | None = None,
        decider_client: DeciderClient | None = None,
        config: OrchestratorConfig | None = None,
        event_sink: EventSink | None = None,
        stop_event: threading.Event | None = None,
        snapshot_store: SnapshotStore | None = None,
    ) -> AgentOrchestrator:
        """Wire the Laguna/Nemotron + Decider stack around a workspace directory."""
        cfg = config or OrchestratorConfig()
        root = Path(workspace_root).expanduser().resolve()
        provider = (cfg.provider or os.environ.get("MODEL_PROVIDER", "laguna")).strip().lower()
        if provider == "nemotron_bolt":
            provider = "nemotron-bolt"

        if model_client is not None:
            active_client = model_client
        elif provider in {"laguna", "poolside", "laguna-xs", "poolside/laguna-xs-2.1"}:
            chosen_model = (
                (cfg.model or "").strip()
                or os.environ.get("LAGUNA_MODEL", "").strip()
                or os.environ.get("NEMOTRON_MODEL", "").strip()
                or DEFAULT_LAGUNA_MODEL
            )
            active_client = NemotronClient(model=chosen_model, stop_event=stop_event)
        elif provider == "nemotron":
            chosen_model = (
                (cfg.model or "").strip()
                or os.environ.get("NEMOTRON_MODEL", "").strip()
                or DEFAULT_LIGHTNING_MODEL
            )
            active_client = NemotronClient(model=chosen_model, stop_event=stop_event)
        elif provider == "nemotron-bolt":
            chosen_model = (cfg.model or "").strip() or DEFAULT_BOLT_MODEL
            active_client = NemotronClient(model=chosen_model, stop_event=stop_event)
        elif provider == "openai":
            chosen_model = (cfg.model or "").strip() or os.environ.get("OPENAI_MODEL", "").strip() or None
            active_client = NemotronClient(model=chosen_model, stop_event=stop_event)
        else:
            raise ValueError(
                "Provider must be 'laguna', 'nemotron', 'nemotron-bolt', or 'openai'."
            )

        decider = decider_client or DeciderClient()
        symbol_cache = SymbolTableCache(root)
        decider_pipeline = DeciderPipeline(decider, symbol_cache)
        prompt_compiler = PromptCompiler(decider_pipeline)
        roles = RoleExecutor(
            active_client,
            prompt_compiler,
            event_sink=event_sink,
            stop_event=stop_event,
        )
        dispatcher = ToolDispatcher(
            root,
            model_client=active_client,
            stop_event=stop_event,
        )
        verifier = WorkspaceVerifier(
            root,
            decider_pipeline,
            config=cfg.verifier,
            stop_event=stop_event,
        )
        state = AgentState.create(
            root,
            user_goal=user_goal,
            max_steps=cfg.max_steps,
        )
        snapshots = snapshot_store
        if snapshots is None:
            snapshots = SnapshotStore(root)
            try:
                SnapshotStore.prune()
            except Exception:  # noqa: BLE001
                pass
        return cls(
            state=state,
            roles=roles,
            dispatcher=dispatcher,
            verifier=verifier,
            decider_pipeline=decider_pipeline,
            symbol_cache=symbol_cache,
            max_executor_turns=cfg.max_executor_turns,
            summarizer=build_history_summarizer(active_client, stop_event=stop_event),
            event_sink=event_sink,
            stop_event=stop_event,
            snapshots=snapshots,
        )

    def resume_with_user_reply(self, user_reply: str) -> OrchestratorResult:
        """Provide user answer to a ``BLOCKED`` state and resume execution."""
        if self.state.status != TerminationStatus.BLOCKED:
            raise RuntimeError(
                f"Cannot resume orchestrator from status {self.state.status.value}."
            )
        cleaned = user_reply.strip()
        if not cleaned:
            raise ValueError("user_reply must be a non-empty string.")

        self.state.dialog_history.add_user_message(cleaned)
        self.state.pending_user_question = ""
        self.state.status = TerminationStatus.RUNNING
        self.state.last_step_failed = False
        return self.run()

    def _is_stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def _stop_terminated(self) -> OrchestratorResult:
        self.dispatcher.cleanup_processes()
        self._finish_step_snapshot()
        self.state.status = TerminationStatus.FAILED
        self._emit_state_snapshot()
        emit_event(
            self.event_sink,
            "terminated",
            self.state.step_index,
            message="Stopped by user.",
            status="STOPPED",
        )
        return OrchestratorResult(
            status=self.state.status,
            steps_executed=self.state.step_index,
            error="Stopped by user.",
        )

    def _emit_state_snapshot(self) -> None:
        if self.event_sink is None:
            return

        read_files_info: list[dict[str, object]] = []
        for path_str in self.state.read_files.tracked_paths():
            entry = self.state.read_files.get_entry(path_str)
            if entry is None:
                continue
            try:
                disp = Path(path_str).relative_to(self.state.workspace_root).as_posix()
            except ValueError:
                disp = path_str
            read_files_info.append(
                {
                    "path": disp,
                    "total_lines": entry.total_lines,
                    "slices": [[sl.start_line, sl.end_line] for sl in entry.slices],
                    "full": entry.is_full_file,
                    "modified": entry.modified_in_step,
                }
            )

        emit_event(
            self.event_sink,
            "state_snapshot",
            self.state.step_index,
            status=self.state.status.value,
            todo_state=self.state.todo_state,
            agent_notes=self.state.agent_notes.text,
            read_files=read_files_info,
            compressed_chunks=list(self.state.dialog_history.compressed_chunks),
            uncompressed_entries=[
                {"role": e.role, "content": e.content}
                for e in self.state.dialog_history.uncompressed_entries
            ],
        )

    def run(self) -> OrchestratorResult:
        """Run the orchestrator loop with Step Planner and bounded multi-turn Executor."""
        self._begin_snapshot_run()
        if self.state.step_index == 0:
            initial_entries = list(self.state.dialog_history.uncompressed_entries)
            user_goal = initial_entries[0].content if initial_entries else ""
            emit_event(
                self.event_sink,
                "run_started",
                0,
                role="orchestrator",
                message="Agent run started",
                workspace_root=str(self.state.workspace_root),
                user_goal=user_goal,
                max_steps=self.state.max_steps,
                max_executor_turns=self.max_executor_turns,
                model=str(getattr(self.roles.model, "model", "") or ""),
                base_url=str(getattr(self.roles.model, "base_url", "") or ""),
                snapshots_available=self._snapshots_active,
                snapshot_disabled_reason=(
                    getattr(self._snapshots, "disabled_reason", "")
                    if self._snapshots is not None
                    else "disabled"
                ),
            )
        self._emit_state_snapshot()

        try:
            while self.state.status == TerminationStatus.RUNNING:
                if self._is_stopped():
                    return self._stop_terminated()

                if self.state.step_index >= self.state.max_steps:
                    self.state.status = TerminationStatus.MAX_STEPS_EXCEEDED
                    self._emit_state_snapshot()
                    emit_event(
                        self.event_sink,
                        "terminated",
                        self.state.step_index,
                        message="Reached max_steps limit.",
                        status=self.state.status.value,
                    )
                    return OrchestratorResult(
                        status=self.state.status,
                        steps_executed=self.state.step_index,
                        error=f"Exceeded max_steps ({self.state.max_steps}).",
                    )

                self.state.read_files.clear_step_flags()
                self._step_modified_paths.clear()
                file_map = build_project_file_map(self.state.workspace_root)

                # 1. Step Planner & State Manager (runs every iteration).
                try:
                    sp, sp_prompt, _ = self.roles.run_step_planner(
                        state=self.state,
                        file_map=file_map,
                    )
                    emit_event(
                        self.event_sink,
                        "prompt_compiled",
                        self.state.step_index,
                        role="step_planner",
                        total_tokens=sp_prompt.total_tokens,
                        block_tokens=sp_prompt.block_tokens,
                        decider_info=dict(sp_prompt.decider_info),
                        overflow_trims=list(sp_prompt.overflow_trims),
                    )
                    if sp_prompt.overflow_trims:
                        emit_event(
                            self.event_sink,
                            "harness_action",
                            self.state.step_index,
                            role="orchestrator",
                            category="prompt_overflow_trim",
                            message="Step Planner prompt trimmed to fit 30k ceiling: "
                            + ", ".join(sp_prompt.overflow_trims),
                            target_role="step_planner",
                            trims=list(sp_prompt.overflow_trims),
                        )
                    todo_updated = sp.todo_state is not None
                    if sp.todo_state is not None:
                        self.state.todo_state = sp.todo_state
                    self.state.agent_notes.apply_update(sp.notes)
                    emit_event(
                        self.event_sink,
                        "step_planner_decision",
                        self.state.step_index,
                        role="step_planner",
                        message=f"status={sp.status}",
                        status=sp.status,
                        executor_task=sp.executor_task,
                        summary=sp.summary,
                        todo_updated=todo_updated,
                        todo_state=self.state.todo_state,
                        notes_mode="UNCHANGED" if sp.notes is None else sp.notes.mode,
                        notes_chars=len(sp.notes.content) if sp.notes is not None else 0,
                    )
                    self._emit_state_snapshot()
                except ModelCancelledError:
                    return self._stop_terminated()
                except ModelApiError as exc:
                    return self._terminal_failure(f"Step Planner failed: {exc}")
                except XmlProtocolError as exc:
                    cancelled = self._advance_after_step_error(f"Step Planner format error: {exc}")
                    if cancelled is not None:
                        return cancelled
                    continue

                if sp.status == "project_completed":
                    if self._pending_paths:
                        verif = self._verify_pending_changes()
                        if verif is not None and not verif.passed:
                            self.state.tool_results.record_raw(
                                "verifier",
                                verif.diagnostics or verif.summary,
                                is_error=True,
                            )
                            cancelled = self._advance_after_step_error(
                                "Pending file verification failed before completion."
                            )
                            if cancelled is not None:
                                return cancelled
                            continue

                    self.state.dialog_history.add_summary("step_planner", sp.summary)
                    self.state.status = TerminationStatus.COMPLETED
                    self.state.final_summary = sp.summary
                    self._emit_state_snapshot()
                    emit_event(
                        self.event_sink,
                        "terminated",
                        self.state.step_index,
                        role="step_planner",
                        message=sp.summary,
                        status=self.state.status.value,
                    )
                    return OrchestratorResult(
                        status=self.state.status,
                        steps_executed=self.state.step_index,
                        final_summary=sp.summary,
                    )

                if sp.status == "blocked":
                    question = sp.executor_task or sp.summary or "Step Planner reported a blocker."
                    self.state.dialog_history.add_summary("step_planner", sp.summary)
                    self.state.status = TerminationStatus.BLOCKED
                    self.state.pending_user_question = question
                    self._emit_state_snapshot()
                    emit_event(
                        self.event_sink,
                        "blocked",
                        self.state.step_index,
                        role="step_planner",
                        message=question,
                    )
                    return OrchestratorResult(
                        status=self.state.status,
                        steps_executed=self.state.step_index,
                        pending_question=question,
                    )

                # 2. Native Multi-Turn Executor Loop within the step.
                self._begin_step_snapshot()
                step_failed = False
                finished_by_model = False
                aborted_by_loop = False
                final_executor_summary = ""
                turn_summaries: list[str] = []
                step_action_records: list[str] = []

                exec_prompt = self.roles.compile_executor_prompt(
                    state=self.state,
                    file_map=file_map,
                    executor_task=sp.executor_task,
                    max_turns=self.max_executor_turns,
                )
                if exec_prompt.overflow_trims:
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="orchestrator",
                        category="prompt_overflow_trim",
                        message="Executor base prompt trimmed to fit 30k ceiling: "
                        + ", ".join(exec_prompt.overflow_trims),
                        target_role="executor",
                        trims=list(exec_prompt.overflow_trims),
                    )
                messages: list[dict[str, Any]] = [
                    {"role": "user", "content": exec_prompt.question},
                ]

                seen_readonly_calls: set[tuple[str, str]] = set()
                last_command_key: tuple[str, str] | None = None
                duplicate_streak = 0
                duplicate_total = 0
                turns_used = 0

                try:
                    for turn_idx in range(self.max_executor_turns):
                        if self._is_stopped():
                            return self._stop_terminated()
                        turns_used = turn_idx + 1

                        remaining_turns = self.max_executor_turns - turn_idx
                        turn_prompt = exec_prompt
                        if self.max_executor_turns >= 6 and remaining_turns <= 3:
                            notice = (
                                "\n\n## Turn Budget Notice\n"
                                f"Only {remaining_turns} turn(s) remain in this step. "
                                "Stop any active background processes, wrap up verification, and return "
                                "your structured Markdown completion report now."
                            )
                            turn_prompt = replace(
                                exec_prompt,
                                system_instruction=exec_prompt.system_instruction + notice,
                            )
                            emit_event(
                                self.event_sink,
                                "harness_action",
                                self.state.step_index,
                                role="orchestrator",
                                category="turn_budget_notice",
                                message=f"Injected Turn Budget Notice ({remaining_turns} turn(s) remaining)",
                                executor_turn=turn_idx + 1,
                                remaining_turns=remaining_turns,
                            )

                        compaction_info: dict[str, Any] = {}
                        messages = _compact_executor_conversation(
                            system_instruction=turn_prompt.system_instruction,
                            messages=messages,
                            workspace_root=self.state.workspace_root,
                            report_out=compaction_info,
                        )
                        if compaction_info:
                            stages_str = ", ".join(compaction_info.get("stages") or [])
                            emit_event(
                                self.event_sink,
                                "harness_action",
                                self.state.step_index,
                                role="orchestrator",
                                category="context_compacted",
                                message=(
                                    f"Executor context compacted on turn {turn_idx + 1}: "
                                    f"{compaction_info.get('tokens_before')} -> "
                                    f"{compaction_info.get('tokens_after')} tokens ({stages_str})"
                                ),
                                executor_turn=turn_idx + 1,
                                **compaction_info,
                            )
                        approx_tokens = _estimate_conversation_tokens(
                            turn_prompt.system_instruction,
                            messages,
                        )
                        emit_event(
                            self.event_sink,
                            "prompt_compiled",
                            self.state.step_index,
                            role="executor",
                            total_tokens=approx_tokens,
                            block_tokens=turn_prompt.block_tokens,
                            decider_info=dict(turn_prompt.decider_info),
                            overflow_trims=list(turn_prompt.overflow_trims),
                            executor_turn=turn_idx + 1,
                            max_executor_turns=self.max_executor_turns,
                        )

                        try:
                            exec_out, raw_response, _ = self.roles.run_executor_turn(
                                compiled=turn_prompt,
                                messages=messages,
                                step_index=self.state.step_index,
                                turn_index=turn_idx + 1,
                                max_turns=self.max_executor_turns,
                                workspace_root=self.state.workspace_root,
                            )
                        except ModelCancelledError:
                            return self._stop_terminated()
                        except ModelApiError as exc:
                            self._finish_step_snapshot()
                            return self._terminal_failure(f"Executor failed: {exc}")
                        except XmlProtocolError as exc:
                            step_failed = True
                            self.state.tool_results.record_raw("executor", str(exc), is_error=True)
                            turn_summaries.append(f"Executor error on turn {turn_idx + 1}: {exc}")
                            emit_event(
                                self.event_sink,
                                "harness_action",
                                self.state.step_index,
                                role="orchestrator",
                                category="executor_exit",
                                message=f"Executor aborted on turn {turn_idx + 1} due to protocol/validation error: {exc}",
                                reason="protocol_error",
                                turns_used=turns_used,
                                max_turns=self.max_executor_turns,
                            )
                            break

                        if not exec_out.tool_calls:
                            finished_by_model = True
                            if exec_out.summary:
                                final_executor_summary = exec_out.summary
                                turn_summaries.append(exec_out.summary)
                            self._emit_state_snapshot()
                            break

                        messages.append(assistant_message_from_response(raw_response))

                        for call_idx, (call, raw_call) in enumerate(
                            zip(exec_out.tool_calls, raw_response.tool_calls),
                            start=1,
                        ):
                            if self._is_stopped():
                                return self._stop_terminated()

                            call_id = str(raw_call.get("id") or f"call_{call_idx}")
                            brief = format_tool_call_brief(
                                call,
                                workspace_root=self.state.workspace_root,
                            )
                            call_key = _canonical_call_key(
                                call.action,
                                call.params,
                                self.state.workspace_root,
                            )
                            is_duplicate = (
                                (call.action in _READ_ONLY_TOOLS and call_key in seen_readonly_calls)
                                or (
                                    call.action == "execute_command"
                                    and last_command_key is not None
                                    and call_key == last_command_key
                                )
                            )

                            if is_duplicate:
                                duplicate_streak += 1
                                duplicate_total += 1
                                dup_msg = (
                                    f"Duplicate call blocked: '{call.action}' with identical arguments already "
                                    "ran in this step and no workspace files changed since. Use the existing "
                                    "result already in this conversation, try a different action, or respond "
                                    "with your Markdown completion report without tool calls."
                                )
                                dup_payload = {
                                    "success": False,
                                    "error": dup_msg,
                                    "duplicate_blocked": True,
                                }
                                dup_json = json.dumps(dup_payload, ensure_ascii=False)
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": call_id,
                                        "name": call.action,
                                        "content": dup_json,
                                    }
                                )
                                step_action_records.append(f"{brief} -> BLOCKED (duplicate)")
                                emit_event(
                                    self.event_sink,
                                    "tool_executed",
                                    self.state.step_index,
                                    role="executor",
                                    tool=call.action,
                                    success=False,
                                    duplicate_blocked=True,
                                    args=call.params,
                                    result_preview=dup_json[:1000],
                                    executor_turn=turn_idx + 1,
                                    max_executor_turns=self.max_executor_turns,
                                )
                                loop_aborted = duplicate_streak >= 2 or duplicate_total >= 3
                                emit_event(
                                    self.event_sink,
                                    "harness_action",
                                    self.state.step_index,
                                    role="orchestrator",
                                    category="loop_aborted" if loop_aborted else "duplicate_blocked",
                                    message=(
                                        f"Loop breaker aborted step after repeated duplicate call: {brief}"
                                        if loop_aborted
                                        else f"Blocked duplicate call ({duplicate_streak=}, {duplicate_total=}): {brief}"
                                    ),
                                    tool=call.action,
                                    brief=brief,
                                    duplicate_streak=duplicate_streak,
                                    duplicate_total=duplicate_total,
                                    executor_turn=turn_idx + 1,
                                )
                                if loop_aborted:
                                    aborted_by_loop = True
                                    step_failed = True
                                    self.state.tool_results.record_raw(
                                        "orchestrator",
                                        f"Aborted step due to repeated duplicate tool calls ({brief}).",
                                        is_error=True,
                                    )
                                    turn_summaries.append(
                                        f"Aborted turn {turn_idx + 1}: repeated duplicate calls ({brief})."
                                    )
                                    break
                                continue

                            duplicate_streak = 0
                            fp_before = (
                                _workspace_fingerprint(self.state.workspace_root)
                                if call.action == "execute_command"
                                else None
                            )
                            result = self.dispatcher.execute("executor", call.action, call.params)
                            if self._is_stopped():
                                return self._stop_terminated()

                            if call.action in _MUTATING_TOOLS and result.success:
                                seen_readonly_calls.clear()
                                last_command_key = None
                            elif call.action == "execute_command":
                                fp_after = _workspace_fingerprint(self.state.workspace_root)
                                if fp_before is None or fp_after is None or fp_after != fp_before:
                                    seen_readonly_calls.clear()
                                last_command_key = call_key
                            elif call.action in _READ_ONLY_TOOLS and result.success:
                                seen_readonly_calls.add(call_key)
                                last_command_key = None
                            else:
                                last_command_key = None

                            if result.success and result.modified_path:
                                self._step_modified_paths.add(self._absolute(result.modified_path))

                            if call.action == "execute_command" and "exit_code" in result.payload:
                                exit_code = result.payload.get("exit_code")
                                outcome = (
                                    f"OK (exit={exit_code})"
                                    if result.success
                                    else f"ERR (exit={exit_code})"
                                )
                            else:
                                outcome = "OK" if result.success else "ERR"
                            step_action_records.append(f"{brief} -> {outcome}")

                            emit_event(
                                self.event_sink,
                                "tool_executed",
                                self.state.step_index,
                                role="executor",
                                tool=call.action,
                                success=result.success,
                                args=call.params,
                                result_preview=result.raw_json[:1000],
                                executor_turn=turn_idx + 1,
                                max_executor_turns=self.max_executor_turns,
                            )

                            file_map, tool_msg_content = self._ingest_tool_result(
                                file_map=file_map,
                                call_params=call.params,
                                result=result,
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "name": call.action,
                                    "content": _cap_conversation_tool_text(tool_msg_content),
                                }
                            )

                        if exec_out.summary and not aborted_by_loop:
                            turn_summaries.append(exec_out.summary)
                        self._emit_state_snapshot()

                        if aborted_by_loop:
                            break
                finally:
                    self.dispatcher.cleanup_processes()

                if finished_by_model:
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="orchestrator",
                        category="executor_exit",
                        message=f"Executor finished step normally on turn {turns_used}/{self.max_executor_turns}",
                        reason="finished_by_model",
                        turns_used=turns_used,
                        max_turns=self.max_executor_turns,
                    )
                elif not aborted_by_loop and not step_failed:
                    self.state.tool_results.record_raw(
                        "orchestrator",
                        f"Executor reached max_executor_turns ({self.max_executor_turns}) before giving a final report.",
                        is_error=False,
                    )
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="orchestrator",
                        category="executor_exit",
                        message=f"Executor hit max_executor_turns ({self.max_executor_turns}) without final report",
                        reason="max_executor_turns_reached",
                        turns_used=turns_used,
                        max_turns=self.max_executor_turns,
                    )

                if final_executor_summary:
                    summary_body = final_executor_summary
                else:
                    deduped_summaries = list(dict.fromkeys(s for s in turn_summaries if s))
                    summary_body = " ".join(deduped_summaries).strip()

                actions_suffix = (
                    f" [Actions: {'; '.join(step_action_records)}]" if step_action_records else ""
                )
                assigned_prefix = f"Task: {sp.executor_task.strip()}"
                outcome_text = f"{summary_body}{actions_suffix}".strip()
                full_summary = (
                    f"{assigned_prefix}\nOutcome: {outcome_text}"
                    if outcome_text
                    else assigned_prefix
                )
                self.state.dialog_history.add_summary("executor", full_summary)

                self.state.tool_results.advance_iteration()
                self._finish_step_snapshot()

                # 3. Per-turn syntax & static analysis on files modified/created this step.
                verif = self._verify_pending_changes()
                if verif is not None and not verif.passed:
                    step_failed = True
                    self.state.tool_results.record_raw(
                        "verifier",
                        verif.diagnostics or verif.summary,
                        is_error=True,
                    )

                self.state.last_step_failed = step_failed

                try:
                    compressed_hist = self.state.dialog_history.compress_if_needed(
                        summarizer=self.summarizer
                    )
                except ModelCancelledError:
                    return self._stop_terminated()
                if compressed_hist:
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="orchestrator",
                        category="history_compressed",
                        message=(
                            "Compressed oldest Dialog History entries "
                            f"(compressed_chunks={len(self.state.dialog_history.compressed_chunks)}, "
                            f"uncompressed_entries={len(self.state.dialog_history.uncompressed_entries)})"
                        ),
                        compressed_chunks=len(self.state.dialog_history.compressed_chunks),
                        uncompressed_entries=len(self.state.dialog_history.uncompressed_entries),
                    )
                if self._is_stopped():
                    return self._stop_terminated()

                tracked_before = set(self.state.read_files.tracked_paths())
                self.state.read_files.evict_to_budget(
                    7_500,
                    active_error_paths=self.state.tool_results.active_error_paths(),
                )
                tracked_after = set(self.state.read_files.tracked_paths())
                evicted_read_paths = sorted(tracked_before - tracked_after)
                if evicted_read_paths:
                    rel_evicted: list[str] = []
                    for abs_p in evicted_read_paths:
                        try:
                            rel_evicted.append(Path(abs_p).relative_to(self.state.workspace_root).as_posix())
                        except ValueError:
                            rel_evicted.append(abs_p)
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="orchestrator",
                        category="read_files_evicted",
                        message=f"Evicted {len(rel_evicted)} file(s) from Read Files LRU cache: {', '.join(rel_evicted)}",
                        evicted_paths=rel_evicted,
                    )
                emit_event(
                    self.event_sink,
                    "step_completed",
                    self.state.step_index,
                    step_failed=step_failed,
                )
                self.state.step_index += 1
                self._emit_state_snapshot()
        finally:
            self.dispatcher.cleanup_processes()

        return OrchestratorResult(
            status=self.state.status,
            steps_executed=self.state.step_index,
            final_summary=self.state.final_summary,
            pending_question=self.state.pending_user_question,
        )

    @property
    def _snapshots_active(self) -> bool:
        return self._snapshots is not None and self._snapshots.available

    def _absolute(self, path: str) -> str:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.state.workspace_root / candidate
        return str(candidate.resolve())

    def _begin_snapshot_run(self) -> None:
        """Capture the real (possibly dirty) worktree as the run baseline."""
        if self._snapshot_started:
            return
        self._snapshot_started = True
        if not self._snapshots_active:
            return
        baseline = self._snapshots.start()
        self._snapshot_step_start = baseline
        self._pending_paths.clear()

    def _begin_step_snapshot(self) -> None:
        if not self._snapshots_active:
            return
        tree = self._snapshots.capture()
        if tree:
            self._snapshot_step_start = tree

    def _finish_step_snapshot(self) -> None:
        """Capture post-step state, diff changed paths, and refresh stale caches."""
        for path in self._step_modified_paths:
            self._pending_paths.add(path)

        if not self._snapshots_active:
            return

        before = self._snapshot_step_start
        after = self._snapshots.capture()
        if not after:
            return

        if before:
            try:
                step = self._snapshots.record_step(self.state.step_index, before, after)
            except (SnapshotError, OSError) as exc:
                self._snapshots.disable(f"Snapshot diff disabled: {exc}")
                emit_event(
                    self.event_sink,
                    "harness_action",
                    self.state.step_index,
                    role="orchestrator",
                    category="snapshot_error",
                    message=f"Snapshot diff disabled: {exc}",
                )
                return
            changed = step.changed_paths()
            if changed:
                for rel_path in changed:
                    absolute = self._absolute(rel_path)
                    self._pending_paths.add(absolute)
                    self.symbol_cache.invalidate(absolute)
                self.state.read_files.reconcile_against_disk()
                emit_event(
                    self.event_sink,
                    "harness_action",
                    self.state.step_index,
                    role="orchestrator",
                    category="snapshot_diff",
                    message=f"Shadow-git detected {len(changed)} changed file(s): {', '.join(changed)}",
                    changed_paths=list(changed),
                )

        self._snapshot_step_start = after

    def _verify_pending_changes(self) -> VerificationResult | None:
        """Run per-turn syntax and static analysis checks on modified/created code files."""
        paths = sorted(self._pending_paths)
        if not paths:
            return None

        verif = self.verifier.verify(paths)
        emit_event(
            self.event_sink,
            "verification",
            self.state.step_index,
            role="verifier",
            passed=verif.passed,
            message=verif.summary,
            diagnostics=verif.diagnostics,
        )

        if verif.passed:
            if self._snapshots_active and self._snapshot_step_start:
                self._snapshots.mark_verified(self._snapshot_step_start)
            self._pending_paths.clear()
        else:
            self.state.dialog_history.add_summary(
                "verifier",
                f"Verification failed: {verif.summary}",
            )
        return verif

    def _ingest_tool_result(
        self,
        *,
        file_map: ProjectFileMap,
        call_params: dict[str, object],
        result: ToolExecutionResult,
    ) -> tuple[ProjectFileMap, str]:
        if result.tool_name == "read_file" and result.success:
            self.state.read_files.ingest_read_file_payload(result.payload)
            self.state.tool_results.record_execution(result)
            return file_map, result.raw_json

        if result.tool_name == "get_symbol_code" and result.success:
            self.state.read_files.ingest_symbol_code_payload(result.payload)
            self.state.tool_results.record_execution(result)
            return file_map, result.raw_json

        if result.tool_name in {"create_file", "edit_file"} and result.success and result.modified_path:
            raw_rep = call_params.get("replacement")
            edited_snippet = (
                str(raw_rep)
                if result.tool_name == "edit_file" and raw_rep is not None
                else None
            )
            edited_start = result.payload.get("edited_start_line")
            edited_end = result.payload.get("edited_end_line")
            old_total = result.payload.get("old_total_lines")
            self.state.read_files.sync_after_write(
                result.modified_path,
                edited_snippet=edited_snippet,
                full_overwrite=(result.tool_name == "create_file"),
                edited_start_line=edited_start if isinstance(edited_start, int) else None,
                edited_end_line=edited_end if isinstance(edited_end, int) else None,
                old_total_lines=old_total if isinstance(old_total, int) else None,
            )
            self.symbol_cache.invalidate(result.modified_path)
            self.state.tool_results.record_execution(result)
            if result.tool_name == "create_file":
                return build_project_file_map(self.state.workspace_root), result.raw_json
            return file_map, result.raw_json

        if result.tool_name == "execute_command":
            if "stdout" in result.payload or "stderr" in result.payload:
                distilled, distill_info = self.decider_pipeline.distill_terminal_output_with_info(
                    stdout=str(result.payload.get("stdout", "")),
                    stderr=str(result.payload.get("stderr", "")),
                    exit_code=result.payload.get("exit_code"),
                    command=str(call_params.get("command") or ""),
                )
                if distill_info.get("mode") not in {None, "empty", "verbatim"}:
                    emit_event(
                        self.event_sink,
                        "harness_action",
                        self.state.step_index,
                        role="decider",
                        category="terminal_distill",
                        message=(
                            f"Terminal output distilled ({distill_info.get('mode')}): "
                            f"{distill_info.get('raw_tokens')} -> {distill_info.get('distilled_tokens')} tokens "
                            f"(spans={distill_info.get('spans_count')})"
                        ),
                        command=str(call_params.get("command") or ""),
                        exit_code=result.payload.get("exit_code"),
                        **distill_info,
                    )
                self.state.tool_results.record_execution(result, distilled_command_output=distilled)
                conv_payload: dict[str, Any] = {
                    "success": result.success,
                    "exit_code": result.payload.get("exit_code"),
                }
                if result.payload.get("cancelled"):
                    conv_payload["cancelled"] = True
                if result.payload.get("error"):
                    conv_payload["error"] = result.payload["error"]
                if distilled:
                    conv_payload["output"] = distilled
                conv_text = json.dumps(conv_payload, ensure_ascii=False)
            else:
                self.state.tool_results.record_execution(result)
                conv_text = result.raw_json
            self.state.read_files.reconcile_against_disk()
            return build_project_file_map(self.state.workspace_root), conv_text

        self.state.tool_results.record_execution(result)
        return file_map, result.raw_json

    def _advance_after_step_error(self, message: str) -> OrchestratorResult | None:
        self.state.last_step_failed = True
        self.state.dialog_history.add_summary("error", f"Step failure: {message}")
        self.state.tool_results.record_raw("orchestrator", message, is_error=True)
        try:
            self.state.dialog_history.compress_if_needed(summarizer=self.summarizer)
        except ModelCancelledError:
            return self._stop_terminated()
        emit_event(
            self.event_sink,
            "step_completed",
            self.state.step_index,
            message=message,
            step_failed=True,
        )
        self.state.step_index += 1
        self._emit_state_snapshot()
        return None

    def _terminal_failure(self, message: str) -> OrchestratorResult:
        self.dispatcher.cleanup_processes()
        self.state.status = TerminationStatus.FAILED
        self._emit_state_snapshot()
        emit_event(
            self.event_sink,
            "terminated",
            self.state.step_index,
            message=message,
            status=self.state.status.value,
        )
        return OrchestratorResult(
            status=self.state.status,
            steps_executed=self.state.step_index,
            error=message,
        )