"""Stateless role executors for Step Planner and native multi-turn Executor."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence, TypeVar

from agent.events import EventSink, emit_event
from models.base import ModelCancelledError, ModelClientLike, ModelResponse
from runtime.dialog_history import SummarizerFn
from runtime.prompt_compiler import CompiledPrompt, PromptCompiler
from runtime.protocol import (
    ExecutorOutput,
    ParsedToolCall,
    StepPlannerOutput,
    XmlProtocolError,
    parse_executor_metadata,
    parse_step_planner_response,
)
from runtime.snapshots import AgentState
from runtime.symbol_cache import ProjectFileMap
from runtime.tokenizer import count_tokens
from tools.api_schemas import EXECUTOR_API_TOOLS
from tools.dispatcher import validate_tool_calls

T = TypeVar("T")

DEFAULT_THOUGHTS_BY_ROLE: dict[str, bool] = {
    "step_planner": True,
    "executor": True,
}


def build_history_summarizer(
    model_client: ModelClientLike,
    *,
    max_summary_tokens: int = 800,
    stop_event: threading.Event | None = None,
) -> SummarizerFn:
    """Create a stateless LLM summarizer callback for Dialog History compression."""

    def _summarize(evicted_entries_text: str) -> str:
        prompt = (
            f"Condense the following chronological history slice in <= {max_summary_tokens} tokens.\n"
            "Preserve user instructions, key milestones achieved, modified/created files, "
            "and unresolved blockers or errors. Be concise, objective, and factual.\n\n"
            f"[History Slice to Condense]\n{evicted_entries_text}"
        )
        response = model_client.ask(
            prompt,
            include_thoughts=False,
            temperature=0.2,
            stop_event=stop_event,
        )
        return response.answer.strip()

    return _summarize


def _parse_native_tool_calls(raw_calls: tuple[dict[str, Any], ...]) -> list[ParsedToolCall]:
    parsed: list[ParsedToolCall] = []
    for index, raw_call in enumerate(raw_calls, start=1):
        function = raw_call.get("function") or {}
        name = str(function.get("name") or "").strip()
        raw_arguments = function.get("arguments")
        if raw_arguments is None or raw_arguments == "":
            params: dict[str, Any] = {}
        elif isinstance(raw_arguments, dict):
            params = dict(raw_arguments)
        elif isinstance(raw_arguments, str):
            try:
                loaded = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise XmlProtocolError(
                    f"API tool call #{index} ({name or 'unknown'}) has invalid JSON arguments: {exc}. "
                    "Return valid JSON arguments."
                ) from exc
            if not isinstance(loaded, dict):
                raise XmlProtocolError(
                    f"API tool call #{index} ({name or 'unknown'}) arguments must be a JSON object."
                )
            params = loaded
        else:
            raise XmlProtocolError(
                f"API tool call #{index} ({name or 'unknown'}) arguments must be a JSON object."
            )
        parsed.append(ParsedToolCall(action=name, params=params))
    return parsed


def _short_arg_text(value: Any, max_len: int = 70) -> str:
    text = str(value).replace("\n", "\\n").strip()
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def _short_path(raw_path: Any, workspace_root: Path | None) -> str:
    raw = str(raw_path or "").strip()
    if not raw:
        return "?"
    if workspace_root is None:
        return raw
    try:
        return Path(raw).expanduser().resolve().relative_to(workspace_root).as_posix()
    except (ValueError, OSError):
        return raw


def format_tool_call_brief(
    call: ParsedToolCall,
    *,
    workspace_root: Path | None = None,
) -> str:
    """Format a concise argument-aware description of a single tool call."""
    action = call.action
    p = call.params

    if action == "read_file":
        path = _short_path(p.get("file_path"), workspace_root)
        s, e = p.get("start_line"), p.get("end_line")
        if s is not None or e is not None:
            return f"read_file({path}, L{s or 1}-L{e or 'end'})"
        return f"read_file({path})"

    if action == "get_symbol_code":
        path = _short_path(p.get("file_path"), workspace_root)
        sym = _short_arg_text(p.get("symbol_name", ""), 50)
        return f"get_symbol_code({path}, {sym!r})"

    if action == "list_directory":
        raw_dir = p.get("directory_path") or "."
        path = _short_path(raw_dir, workspace_root) if raw_dir != "." else "."
        depth = p.get("max_depth")
        if depth is not None:
            return f"list_directory({path}, depth={depth})"
        return f"list_directory({path})"

    if action == "search_directory":
        pat = _short_arg_text(p.get("pattern", ""), 50)
        return f"search_directory({pat!r})"

    if action == "create_file":
        return f"create_file({_short_path(p.get('file_path'), workspace_root)})"

    if action == "edit_file":
        path = _short_path(p.get("file_path"), workspace_root)
        return f"edit_file({path}, append=True)" if p.get("append") else f"edit_file({path})"

    if action == "execute_command":
        cmd = _short_arg_text(p.get("command", ""), 70)
        return f"execute_command({cmd!r})"

    if action == "start_background_process":
        cmd = _short_arg_text(p.get("command", ""), 70)
        return f"start_background_process({cmd!r})"

    if action == "read_background_process":
        pid = _short_arg_text(p.get("process_id", ""), 30)
        return f"read_background_process({pid!r})"

    if action == "stop_background_process":
        pid = p.get("process_id") or "all"
        return f"stop_background_process({pid!r})"

    if action == "web_search":
        q = _short_arg_text(p.get("query", ""), 60)
        return f"web_search({q!r})"

    return f"{action}()"


def _summarize_tool_calls_fallback(
    calls: list[ParsedToolCall],
    *,
    workspace_root: Path | None = None,
) -> str:
    briefs = [format_tool_call_brief(call, workspace_root=workspace_root) for call in calls]
    return f"Executed: {', '.join(briefs)}."


def _format_workspace_files_preview(file_map: ProjectFileMap, *, limit: int = 40) -> str:
    paths = file_map.all_relative_paths
    if not paths:
        return "NONE (0 files — empty workspace)"
    shown = paths[:limit]
    text = ", ".join(shown)
    if len(paths) > limit:
        text += f" (+{len(paths) - limit} more; see Project File Map)"
    return text


def _format_messages_for_trace(messages: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for idx, msg in enumerate(messages, start=1):
        role = str(msg.get("role", "?"))
        if role == "assistant":
            text = str(msg.get("content") or "").strip()
            tool_calls = msg.get("tool_calls") or ()
            lines = [f"[Turn Message #{idx} | assistant]"]
            if text:
                lines.append(text)
            for tc in tool_calls:
                fn = tc.get("function") or {}
                lines.append(
                    f"-> tool_call {fn.get('name')}: {json.dumps(fn.get('arguments', {}), ensure_ascii=False)}"
                )
            parts.append("\n".join(lines))
        elif role == "tool":
            name = msg.get("name") or msg.get("tool_call_id") or "tool"
            content = str(msg.get("content") or "")
            parts.append(f"[Turn Message #{idx} | tool:{name}]\n{content}")
        else:
            parts.append(f"[Turn Message #{idx} | {role}]\n{msg.get('content') or ''}")
    return "\n\n".join(parts)


def _estimate_prompt_tokens(
    system_instruction: str,
    question: str | None,
    messages: Sequence[dict[str, Any]] | None,
) -> int:
    total = count_tokens(system_instruction)
    if messages is None:
        return total + count_tokens(question or "")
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


def _apply_retry_correction(
    system_instruction: str,
    messages: Sequence[dict[str, Any]],
    correction: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Attach a validation correction without breaking message role alternation."""
    updated = [dict(m) for m in messages]
    notice = f"## Correction Required\n{correction}"
    if updated and updated[-1].get("role") == "user":
        prev = str(updated[-1].get("content") or "")
        updated[-1]["content"] = f"{prev}\n\n{notice}"
        return system_instruction, updated
    return f"{system_instruction}\n\n{notice}", updated


class RoleExecutor:
    """Executes Step Planner and native multi-turn Executor prompts."""

    def __init__(
        self,
        model_client: ModelClientLike,
        prompt_compiler: PromptCompiler,
        *,
        max_format_retries: int = 2,
        thoughts_by_role: dict[str, bool] | None = None,
        event_sink: EventSink | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.model = model_client
        self.compiler = prompt_compiler
        self.max_format_retries = max(0, max_format_retries)
        self.thoughts_by_role = dict(DEFAULT_THOUGHTS_BY_ROLE)
        if thoughts_by_role:
            self.thoughts_by_role.update(thoughts_by_role)
        self.event_sink = event_sink
        self.stop_event = stop_event

    def _call_model(
        self,
        *,
        compiled: CompiledPrompt,
        system_instruction: str | None = None,
        question: str | None = None,
        messages: Sequence[dict[str, Any]] | None = None,
        include_thoughts: bool,
        step_index: int,
        attempt: int,
        tools: list[dict[str, Any]] | None = None,
        extra_event_data: dict[str, Any] | None = None,
    ) -> tuple[ModelResponse, int, int]:
        if self.stop_event is not None and self.stop_event.is_set():
            raise ModelCancelledError("Request cancelled by stop signal.")

        active_sys = (
            system_instruction if system_instruction is not None else compiled.system_instruction
        )
        total_tokens = (
            _estimate_prompt_tokens(active_sys, question, messages)
            if messages is not None
            else count_tokens(active_sys) + count_tokens(question or "")
        )
        trace_question = (
            question
            if question is not None
            else _format_messages_for_trace(messages or ())
        )

        extra = dict(extra_event_data or {})
        turn_label = (
            f" turn {extra['executor_turn']}/{extra['max_executor_turns']}"
            if "executor_turn" in extra and "max_executor_turns" in extra
            else ""
        )
        emit_event(
            self.event_sink,
            "llm_request",
            step_index,
            role=compiled.role,
            message=f"Calling {compiled.role}{turn_label} (attempt {attempt + 1})",
            attempt=attempt + 1,
            nonce=compiled.nonce,
            include_thoughts=include_thoughts,
            total_tokens=total_tokens,
            block_tokens=compiled.block_tokens,
            **extra,
        )

        started = time.perf_counter()
        try:
            response = self.model.ask(
                question,
                include_thoughts=include_thoughts,
                messages=messages,
                system_instruction=active_sys,
                stop_event=self.stop_event,
                tools=tools,
            )
        except ModelCancelledError:
            raise
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000)
            emit_event(
                self.event_sink,
                "llm_error",
                step_index,
                role=compiled.role,
                message=str(exc),
                attempt=attempt + 1,
                nonce=compiled.nonce,
                duration_ms=duration_ms,
                system_instruction=active_sys,
                question=trace_question,
                **extra,
            )
            raise

        duration_ms = round((time.perf_counter() - started) * 1000)
        return response, duration_ms, total_tokens

    def _emit_response_event(
        self,
        *,
        compiled: CompiledPrompt,
        system_instruction: str,
        trace_question: str,
        total_tokens: int,
        response: ModelResponse,
        include_thoughts: bool,
        step_index: int,
        attempt: int,
        duration_ms: int,
        parse_ok: bool,
        parse_error: str = "",
        extra_event_data: dict[str, Any] | None = None,
    ) -> None:
        extra = dict(extra_event_data or {})
        msg = (
            f"{compiled.role} responded in {duration_ms}ms"
            if parse_ok
            else f"Response validation error in {compiled.role}: {parse_error}"
        )
        emit_event(
            self.event_sink,
            "llm_response",
            step_index,
            role=compiled.role,
            message=msg,
            attempt=attempt + 1,
            nonce=compiled.nonce,
            duration_ms=duration_ms,
            include_thoughts=include_thoughts,
            total_tokens=total_tokens,
            block_tokens=compiled.block_tokens,
            selected_symbol_paths=list(compiled.selected_symbol_paths),
            decider_info=dict(compiled.decider_info),
            overflow_trims=list(compiled.overflow_trims),
            thoughts=response.thoughts,
            answer=response.answer,
            native_tool_calls=list(response.tool_calls),
            system_instruction=system_instruction,
            question=trace_question,
            parse_ok=parse_ok,
            parse_error=parse_error,
            **extra,
        )

    def _ask_planner_with_retry(
        self,
        compiled: CompiledPrompt,
        parser: Callable[[str, str], T],
        *,
        include_thoughts: bool,
        step_index: int,
    ) -> tuple[T, ModelResponse]:
        question = compiled.question
        last_error: XmlProtocolError | None = None

        for attempt in range(self.max_format_retries + 1):
            response, duration_ms, total_tokens = self._call_model(
                compiled=compiled,
                question=question,
                include_thoughts=include_thoughts,
                step_index=step_index,
                attempt=attempt,
            )
            try:
                parsed = parser(response.answer, compiled.nonce)
                self._emit_response_event(
                    compiled=compiled,
                    system_instruction=compiled.system_instruction,
                    trace_question=question,
                    total_tokens=total_tokens,
                    response=response,
                    include_thoughts=include_thoughts,
                    step_index=step_index,
                    attempt=attempt,
                    duration_ms=duration_ms,
                    parse_ok=True,
                )
                return parsed, response
            except XmlProtocolError as exc:
                last_error = exc
                self._emit_response_event(
                    compiled=compiled,
                    system_instruction=compiled.system_instruction,
                    trace_question=question,
                    total_tokens=total_tokens,
                    response=response,
                    include_thoughts=include_thoughts,
                    step_index=step_index,
                    attempt=attempt,
                    duration_ms=duration_ms,
                    parse_ok=False,
                    parse_error=str(exc),
                )
                if attempt >= self.max_format_retries:
                    break
                correction = (
                    f"Your previous response was rejected. Exact problem: {exc}\n"
                    f"Fix that exact problem and return ONLY the required *_{compiled.nonce} XML tags. "
                    f"Include <notes_{compiled.nonce}> and place <summary_{compiled.nonce}> last."
                )
                question = f"{compiled.question}\n\n## Format Correction Required\n{correction}"

        assert last_error is not None
        raise last_error

    def run_step_planner(
        self,
        *,
        state: AgentState,
        file_map: ProjectFileMap,
    ) -> tuple[StepPlannerOutput, CompiledPrompt, ModelResponse]:
        require_todo = not state.todo_state.strip()
        context_lines = [
            f"- **Iteration:** #{state.step_index + 1} (max iterations: {state.max_steps})",
            f"- **Workspace Files ({len(file_map.all_relative_paths)}):** {_format_workspace_files_preview(file_map)}",
        ]
        if state.last_step_failed:
            context_lines.append(
                "- **Previous Iteration Outcome:** FAILED — inspect Tool Results and prioritize fixing the error first"
            )

        task_text = (
            "### Iteration Context\n"
            + "\n".join(context_lines)
            + "\n\n### Current Milestone Plan (`todo_state`)\n"
            f"{state.todo_state or '(none yet)'}\n\n"
            "### Objective\n"
            "Inspect the actual workspace state, update `todo_state` if empty or if milestone statuses changed "
            "(unnumbered `- [ ]` / `- [x]` bullets), update `<notes_...>` with the current file/symbol/line map "
            "and verified progress (or `UNCHANGED`), and choose `continue` (with a clear, specific `executor_task` "
            "explaining WHAT and HOW), `project_completed`, or `blocked`."
        )
        compiled = self.compiler.compile_role_prompt(
            role="step_planner",
            state=state,
            file_map=file_map,
            active_task_text=task_text,
        )
        parsed, resp = self._ask_planner_with_retry(
            compiled,
            lambda text, nonce: parse_step_planner_response(
                text,
                nonce,
                require_todo_state=require_todo,
                require_notes=True,
            ),
            include_thoughts=self.thoughts_by_role.get("step_planner", True),
            step_index=state.step_index,
        )
        return parsed, compiled, resp

    def compile_executor_prompt(
        self,
        *,
        state: AgentState,
        file_map: ProjectFileMap,
        executor_task: str,
        max_turns: int = 24,
    ) -> CompiledPrompt:
        """Compile the initial stateless state prompt once at the start of an Executor step."""
        task_text = (
            "### Execution Context\n"
            f"- **Iteration:** #{state.step_index + 1}\n"
            f"- **Turn Budget for This Step:** {max_turns} turns\n\n"
            "### Assigned Task for This Step\n"
            f"{executor_task}\n\n"
            "### Completion Instructions\n"
            "Execute ONLY the assigned task above using API tools. "
            "When finished (or blocked), stop calling tools and respond with your structured Markdown completion report."
        )
        return self.compiler.compile_role_prompt(
            role="executor",
            state=state,
            file_map=file_map,
            active_task_text=task_text,
        )

    def run_executor_turn(
        self,
        *,
        compiled: CompiledPrompt,
        messages: Sequence[dict[str, Any]],
        step_index: int,
        turn_index: int,
        max_turns: int,
        workspace_root: Path | None = None,
    ) -> tuple[ExecutorOutput, ModelResponse, int]:
        """Execute one turn inside the native multi-turn Executor conversation."""
        attempt_system = compiled.system_instruction
        attempt_messages = [dict(m) for m in messages]
        last_error: XmlProtocolError | None = None
        extra_data: dict[str, Any] = {
            "executor_turn": turn_index,
            "max_executor_turns": max_turns,
        }

        for attempt in range(self.max_format_retries + 1):
            response, duration_ms, total_tokens = self._call_model(
                compiled=compiled,
                system_instruction=attempt_system,
                messages=attempt_messages,
                include_thoughts=self.thoughts_by_role.get("executor", True),
                step_index=step_index,
                attempt=attempt,
                tools=EXECUTOR_API_TOOLS,
                extra_event_data=extra_data,
            )
            trace_question = _format_messages_for_trace(attempt_messages)
            try:
                if response.tool_calls:
                    native_calls = _parse_native_tool_calls(response.tool_calls)
                    validation_error = validate_tool_calls(native_calls)
                    if validation_error:
                        raise XmlProtocolError(validation_error)

                    summary, _ = parse_executor_metadata(response.answer, compiled.nonce)
                    if not summary:
                        summary = _summarize_tool_calls_fallback(
                            native_calls,
                            workspace_root=workspace_root,
                        )
                    parsed = ExecutorOutput(
                        tool_calls=native_calls,
                        summary=summary,
                        notes=None,
                    )
                else:
                    summary, _ = parse_executor_metadata(response.answer, compiled.nonce)
                    if not summary:
                        raise XmlProtocolError(
                            "Response contained neither API tool calls nor a completion report. "
                            "Call the required API tool(s), or return a structured Markdown completion "
                            "report without tool calls if the assigned task is finished."
                        )
                    parsed = ExecutorOutput(
                        tool_calls=[],
                        summary=summary,
                        notes=None,
                    )

                self._emit_response_event(
                    compiled=compiled,
                    system_instruction=attempt_system,
                    trace_question=trace_question,
                    total_tokens=total_tokens,
                    response=response,
                    include_thoughts=self.thoughts_by_role.get("executor", True),
                    step_index=step_index,
                    attempt=attempt,
                    duration_ms=duration_ms,
                    parse_ok=True,
                    extra_event_data=extra_data,
                )
                return parsed, response, total_tokens
            except XmlProtocolError as exc:
                last_error = exc
                self._emit_response_event(
                    compiled=compiled,
                    system_instruction=attempt_system,
                    trace_question=trace_question,
                    total_tokens=total_tokens,
                    response=response,
                    include_thoughts=self.thoughts_by_role.get("executor", True),
                    step_index=step_index,
                    attempt=attempt,
                    duration_ms=duration_ms,
                    parse_ok=False,
                    parse_error=str(exc),
                    extra_event_data=extra_data,
                )
                if attempt >= self.max_format_retries:
                    break
                correction = (
                    f"Your previous response was rejected. Exact problem: {exc}\n"
                    "Either return valid API tool call(s) with all required arguments, or return a "
                    "structured Markdown completion report without tool calls if the assigned task is complete."
                )
                attempt_system, attempt_messages = _apply_retry_correction(
                    compiled.system_instruction,
                    messages,
                    correction,
                )

        assert last_error is not None
        raise last_error