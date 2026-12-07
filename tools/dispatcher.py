"""Unified tool argument validator, role-allowlist enforcer, and execution dispatcher."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
from typing import Any, Literal, Sequence

from models.base import ModelClientLike
from symbols import SymbolExtractorError, get_symbol_code
from tools.file_tools import (
    DEFAULT_LIST_MAX_DEPTH,
    create_file,
    edit_file,
    list_directory,
    read_file,
    search_directory,
)
from tools.terminal_tools import BackgroundProcessManager, execute_command
from tools.web_tools import web_search

ToolRole = Literal["executor"]

EXECUTOR_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "get_symbol_code",
        "list_directory",
        "search_directory",
        "create_file",
        "edit_file",
        "execute_command",
        "start_background_process",
        "read_background_process",
        "stop_background_process",
        "web_search",
    }
)

_ROLE_ALLOWLISTS: dict[ToolRole, frozenset[str]] = {
    "executor": EXECUTOR_TOOLS,
}

_REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "read_file": ("file_path",),
    "get_symbol_code": ("file_path", "symbol_name"),
    "list_directory": (),
    "search_directory": ("pattern",),
    "create_file": ("file_path", "content"),
    "edit_file": ("file_path",),
    "execute_command": ("command",),
    "start_background_process": ("command",),
    "read_background_process": ("process_id",),
    "stop_background_process": (),
    "web_search": ("query",),
}

_ALLOWED_PARAMS: dict[str, frozenset[str]] = {
    "read_file": frozenset({"file_path", "start_line", "end_line"}),
    "get_symbol_code": frozenset({"file_path", "symbol_name", "include_decorators"}),
    "list_directory": frozenset({"directory_path", "max_depth"}),
    "search_directory": frozenset({"pattern", "directory_path", "max_depth"}),
    "create_file": frozenset({"file_path", "content"}),
    "edit_file": frozenset({"file_path", "target", "replacement", "append"}),
    "execute_command": frozenset({"command", "timeout", "cwd"}),
    "start_background_process": frozenset({"command", "cwd", "wait_seconds"}),
    "read_background_process": frozenset({"process_id", "tail_lines"}),
    "stop_background_process": frozenset({"process_id"}),
    "web_search": frozenset({"query"}),
}


def validate_tool_calls(tool_calls: Sequence[Any]) -> str | None:
    """Validate Executor tool calls before they reach the dispatcher."""
    if not tool_calls:
        return "Executor produced no tool calls."

    for index, call in enumerate(tool_calls, start=1):
        action = str(getattr(call, "action", "") or "").strip()
        params = getattr(call, "params", {}) or {}
        if action not in EXECUTOR_TOOLS:
            return (
                f"Tool call #{index} uses unknown action {action!r}. "
                f"Allowed actions: {', '.join(sorted(EXECUTOR_TOOLS))}."
            )

        if not isinstance(params, dict):
            return f"Tool call #{index} ({action}) parameters must be an object."

        extra = sorted(set(params) - _ALLOWED_PARAMS[action])
        if extra:
            return (
                f"Tool call #{index} ({action}) has unexpected parameter(s): "
                f"{', '.join(extra)}."
            )

        for key in _REQUIRED_PARAMS.get(action, ()):
            if key not in params or params[key] is None:
                return (
                    f"Tool call #{index} ({action}) is missing required parameter {key!r}."
                )
            if key != "content" and not str(params[key]).strip():
                return (
                    f"Tool call #{index} ({action}) has an empty value for required "
                    f"parameter {key!r}."
                )

        if action == "edit_file":
            append_val = params.get("append")
            append = (
                append_val
                if isinstance(append_val, bool)
                else str(append_val or "").strip().lower() in {"true", "1", "yes"}
            )
            target_val = params.get("target")
            if not append and (target_val is None or not str(target_val).strip()):
                return (
                    f"Tool call #{index} (edit_file) requires either 'target' "
                    "or append=true."
                )

    return None


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    """Normalized outcome of executing one dispatched tool call."""

    tool_name: str
    arguments: dict[str, Any]
    success: bool
    raw_json: str
    payload: dict[str, Any] = field(default_factory=dict)
    modified_path: str | None = None
    infra_error: bool = False


def _as_clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _error_result(
    tool_name: str,
    arguments: dict[str, Any],
    message: str,
    **details: Any,
) -> ToolExecutionResult:
    payload: dict[str, Any] = {"success": False, "error": message}
    payload.update(details)
    return ToolExecutionResult(
        tool_name=tool_name,
        arguments=arguments,
        success=False,
        raw_json=json.dumps(payload, ensure_ascii=False),
        payload=payload,
        infra_error=True,
    )


def _parse_json_payload(raw_json: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"success": False, "error": f"Invalid JSON output from tool: {raw_json[:200]}"}


def _coerce_optional_int(raw: Any, param_name: str) -> tuple[int | None, str | None]:
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return None, f"Parameter '{param_name}' must be an integer, got boolean."
    if isinstance(raw, int):
        return raw, None
    text = str(raw).strip()
    if not text or text.lower() == "none":
        return None, None
    try:
        return int(text), None
    except ValueError:
        return None, f"Parameter '{param_name}' must be an integer, got {raw!r}."


def _coerce_optional_float(raw: Any, param_name: str) -> tuple[float | None, str | None]:
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return None, f"Parameter '{param_name}' must be a number, got boolean."
    if isinstance(raw, (int, float)):
        return float(raw), None
    text = str(raw).strip()
    if not text or text.lower() == "none":
        return None, None
    try:
        return float(text), None
    except ValueError:
        return None, f"Parameter '{param_name}' must be a number, got {raw!r}."


def _coerce_bool(raw: Any, param_name: str, *, default: bool) -> tuple[bool, str | None]:
    if raw is None:
        return default, None
    if isinstance(raw, bool):
        return raw, None
    text = str(raw).strip().lower()
    if not text:
        return default, None
    if text in {"true", "1", "yes"}:
        return True, None
    if text in {"false", "0", "no"}:
        return False, None
    return default, f"Parameter '{param_name}' must be 'true' or 'false', got {raw!r}."


def _reject_unexpected_params(
    params: dict[str, Any],
    allowed: frozenset[str],
    tool_name: str,
) -> ToolExecutionResult | None:
    extra = sorted(set(params) - allowed)
    if extra:
        return _error_result(
            tool_name,
            dict(params),
            f"Unexpected parameter(s) for {tool_name}: {', '.join(extra)}.",
        )
    return None


class ToolDispatcher:
    """Validates and executes tool calls relative to a workspace root."""

    def __init__(
        self,
        workspace_root: str | Path = ".",
        *,
        model_client: ModelClientLike | None = None,
        stop_event: threading.Event | None = None,
        web_search_fn: Any | None = None,
        process_manager: BackgroundProcessManager | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.model_client = model_client
        self.stop_event = stop_event
        self._web_search_fn = web_search_fn
        self.process_manager = process_manager or BackgroundProcessManager(
            default_cwd=self.workspace_root
        )

    def cleanup_processes(self) -> list[dict[str, Any]]:
        """Stop all active background processes started during this run/step."""
        return self.process_manager.stop_all()

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths against ``workspace_root``."""
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        return candidate.resolve()

    def execute(
        self,
        role: ToolRole,
        tool_name: str,
        raw_params: dict[str, Any],
    ) -> ToolExecutionResult:
        """Validate role access + arguments and execute the requested tool."""
        allowed_tools = _ROLE_ALLOWLISTS.get(role)
        if allowed_tools is None:
            return _error_result(tool_name, dict(raw_params), f"Unknown tool role: {role!r}.")

        if tool_name not in allowed_tools:
            return _error_result(
                tool_name,
                dict(raw_params),
                f"Tool '{tool_name}' is not available for role '{role}'. "
                f"Allowed tools: {', '.join(sorted(allowed_tools))}.",
            )

        handler = getattr(self, f"_run_{tool_name}", None)
        if handler is None:
            return _error_result(
                tool_name,
                dict(raw_params),
                f"No dispatcher handler implemented for tool '{tool_name}'.",
            )
        return handler(dict(raw_params))

    def _run_read_file(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(params, _ALLOWED_PARAMS["read_file"], "read_file")
        if err:
            return err

        raw_path = _as_clean_str(params.get("file_path"))
        if not raw_path:
            return _error_result("read_file", params, "Parameter 'file_path' is required.")

        start_line, start_err = _coerce_optional_int(params.get("start_line"), "start_line")
        if start_err:
            return _error_result("read_file", params, start_err)

        end_line, end_err = _coerce_optional_int(params.get("end_line"), "end_line")
        if end_err:
            return _error_result("read_file", params, end_err)

        resolved = str(self.resolve_path(raw_path))
        raw_json = read_file(file_path=resolved, start_line=start_line, end_line=end_line)
        payload = _parse_json_payload(raw_json)
        success = payload.get("success", True) is not False and "error" not in payload
        return ToolExecutionResult(
            tool_name="read_file",
            arguments={"file_path": resolved, "start_line": start_line, "end_line": end_line},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_get_symbol_code(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["get_symbol_code"],
            "get_symbol_code",
        )
        if err:
            return err

        raw_path = _as_clean_str(params.get("file_path"))
        symbol_name = _as_clean_str(params.get("symbol_name"))
        if not raw_path:
            return _error_result("get_symbol_code", params, "Parameter 'file_path' is required.")
        if not symbol_name:
            return _error_result("get_symbol_code", params, "Parameter 'symbol_name' is required.")

        include_decorators, bool_err = _coerce_bool(
            params.get("include_decorators"),
            "include_decorators",
            default=True,
        )
        if bool_err:
            return _error_result("get_symbol_code", params, bool_err)

        resolved = str(self.resolve_path(raw_path))
        args = {
            "file_path": resolved,
            "symbol_name": symbol_name,
            "include_decorators": include_decorators,
        }
        try:
            code = get_symbol_code(
                resolved,
                symbol_name,
                include_decorators=include_decorators,
            )
            payload: dict[str, Any] = {
                "success": True,
                "file_path": resolved,
                "symbol_name": symbol_name,
                "content": code,
            }
            return ToolExecutionResult(
                tool_name="get_symbol_code",
                arguments=args,
                success=True,
                raw_json=json.dumps(payload, ensure_ascii=False),
                payload=payload,
            )
        except (SymbolExtractorError, FileNotFoundError, IsADirectoryError, OSError) as exc:
            return _error_result("get_symbol_code", args, str(exc), file_path=resolved)

    def _run_list_directory(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["list_directory"],
            "list_directory",
        )
        if err:
            return err

        raw_dir = _as_clean_str(params.get("directory_path")) or "."
        if "max_depth" in params:
            max_depth, depth_err = _coerce_optional_int(params.get("max_depth"), "max_depth")
            if depth_err:
                return _error_result("list_directory", params, depth_err)
        else:
            max_depth = DEFAULT_LIST_MAX_DEPTH

        resolved_dir = str(self.resolve_path(raw_dir))
        raw_json = list_directory(directory_path=resolved_dir, max_depth=max_depth)
        payload = _parse_json_payload(raw_json)
        success = payload.get("success", True) is not False and "error" not in payload
        return ToolExecutionResult(
            tool_name="list_directory",
            arguments={"directory_path": resolved_dir, "max_depth": max_depth},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_search_directory(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["search_directory"],
            "search_directory",
        )
        if err:
            return err

        pattern = "" if params.get("pattern") is None else str(params.get("pattern"))
        if not pattern:
            return _error_result("search_directory", params, "Parameter 'pattern' is required.")

        raw_dir = _as_clean_str(params.get("directory_path")) or "."
        max_depth, depth_err = _coerce_optional_int(params.get("max_depth"), "max_depth")
        if depth_err:
            return _error_result("search_directory", params, depth_err)

        resolved_dir = str(self.resolve_path(raw_dir))
        raw_json = search_directory(
            pattern=pattern,
            directory_path=resolved_dir,
            max_depth=max_depth,
        )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success", True) is not False and "error" not in payload
        return ToolExecutionResult(
            tool_name="search_directory",
            arguments={
                "pattern": pattern,
                "directory_path": resolved_dir,
                "max_depth": max_depth,
            },
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_create_file(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(params, _ALLOWED_PARAMS["create_file"], "create_file")
        if err:
            return err

        raw_path = _as_clean_str(params.get("file_path"))
        if not raw_path:
            return _error_result("create_file", params, "Parameter 'file_path' is required.")
        if "content" not in params or params.get("content") is None:
            return _error_result(
                "create_file",
                params,
                "Parameter 'content' is required (pass empty string for an empty file).",
            )

        content = str(params["content"])
        resolved = str(self.resolve_path(raw_path))
        raw_json = create_file(file_path=resolved, content=content)
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="create_file",
            arguments={"file_path": resolved, "content": content},
            success=success,
            raw_json=raw_json,
            payload=payload,
            modified_path=resolved if success else None,
            infra_error=not success,
        )

    def _run_edit_file(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["edit_file"],
            "edit_file",
        )
        if err:
            return err

        raw_path = _as_clean_str(params.get("file_path"))
        if not raw_path:
            return _error_result("edit_file", params, "Parameter 'file_path' is required.")

        append, bool_err = _coerce_bool(params.get("append"), "append", default=False)
        if bool_err:
            return _error_result("edit_file", params, bool_err)

        target = params.get("target")
        if target is not None:
            target = str(target)
        raw_replacement = params.get("replacement")
        replacement = "" if raw_replacement is None else str(raw_replacement)

        resolved = str(self.resolve_path(raw_path))
        raw_json = edit_file(
            file_path=resolved,
            target=target,
            replacement=replacement,
            append=append,
        )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="edit_file",
            arguments={
                "file_path": resolved,
                "target": target,
                "replacement": replacement,
                "append": append,
            },
            success=success,
            raw_json=raw_json,
            payload=payload,
            modified_path=resolved if success else None,
            infra_error=not success,
        )

    def _run_execute_command(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["execute_command"],
            "execute_command",
        )
        if err:
            return err

        command = _as_clean_str(params.get("command"))
        if not command:
            return _error_result("execute_command", params, "Parameter 'command' is required.")

        timeout, timeout_err = _coerce_optional_float(params.get("timeout"), "timeout")
        if timeout_err:
            return _error_result("execute_command", params, timeout_err)

        raw_cwd = _as_clean_str(params.get("cwd"))
        resolved_cwd = str(self.resolve_path(raw_cwd)) if raw_cwd else str(self.workspace_root)

        raw_json = execute_command(
            command=command,
            timeout=timeout,
            cwd=resolved_cwd,
            stop_event=self.stop_event,
        )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        exit_code = payload.get("exit_code")
        command_ran = "exit_code" in payload
        infra_error = (not command_ran) or exit_code in {124, 130}
        return ToolExecutionResult(
            tool_name="execute_command",
            arguments={"command": command, "timeout": timeout, "cwd": resolved_cwd},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=infra_error,
        )

    def _run_start_background_process(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["start_background_process"],
            "start_background_process",
        )
        if err:
            return err

        command = _as_clean_str(params.get("command"))
        if not command:
            return _error_result(
                "start_background_process",
                params,
                "Parameter 'command' is required.",
            )

        wait_seconds, wait_err = _coerce_optional_float(
            params.get("wait_seconds"),
            "wait_seconds",
        )
        if wait_err:
            return _error_result("start_background_process", params, wait_err)

        raw_cwd = _as_clean_str(params.get("cwd"))
        resolved_cwd = str(self.resolve_path(raw_cwd)) if raw_cwd else str(self.workspace_root)

        raw_json = self.process_manager.start(
            command=command,
            cwd=resolved_cwd,
            wait_seconds=wait_seconds,
            stop_event=self.stop_event,
        )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="start_background_process",
            arguments={
                "command": command,
                "cwd": resolved_cwd,
                "wait_seconds": wait_seconds,
            },
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_read_background_process(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["read_background_process"],
            "read_background_process",
        )
        if err:
            return err

        process_id = _as_clean_str(params.get("process_id"))
        if not process_id:
            return _error_result(
                "read_background_process",
                params,
                "Parameter 'process_id' is required.",
            )

        tail_lines, tail_err = _coerce_optional_int(params.get("tail_lines"), "tail_lines")
        if tail_err:
            return _error_result("read_background_process", params, tail_err)

        raw_json = self.process_manager.read(
            process_id=process_id,
            tail_lines=tail_lines if tail_lines is not None else 120,
        )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="read_background_process",
            arguments={"process_id": process_id, "tail_lines": tail_lines},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_stop_background_process(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(
            params,
            _ALLOWED_PARAMS["stop_background_process"],
            "stop_background_process",
        )
        if err:
            return err

        process_id = _as_clean_str(params.get("process_id")) or None
        raw_json = self.process_manager.stop(process_id=process_id)
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="stop_background_process",
            arguments={"process_id": process_id},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )

    def _run_web_search(self, params: dict[str, Any]) -> ToolExecutionResult:
        err = _reject_unexpected_params(params, _ALLOWED_PARAMS["web_search"], "web_search")
        if err:
            return err

        query = _as_clean_str(params.get("query"))
        if not query:
            return _error_result("web_search", params, "Parameter 'query' is required.")

        if self._web_search_fn is not None:
            raw_json = self._web_search_fn(query)
        else:
            raw_json = web_search(
                query,
                model_client=self.model_client,
                stop_event=self.stop_event,
            )
        payload = _parse_json_payload(raw_json)
        success = payload.get("success") is True
        return ToolExecutionResult(
            tool_name="web_search",
            arguments={"query": query},
            success=success,
            raw_json=raw_json,
            payload=payload,
            infra_error=not success,
        )