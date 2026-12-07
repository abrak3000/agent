"""OpenAI-compatible function definitions for the Executor's API tool calls."""

from __future__ import annotations

from typing import Any


def _function(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


EXECUTOR_API_TOOLS: list[dict[str, Any]] = [
    _function(
        "read_file",
        "Read 1-based numbered lines from a file (up to 2500 lines per call).",
        {
            "file_path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["file_path"],
    ),
    _function(
        "get_symbol_code",
        "Extract exact source code for a named class, function, method, or selector.",
        {
            "file_path": {"type": "string"},
            "symbol_name": {"type": "string"},
            "include_decorators": {"type": "boolean"},
        },
        ["file_path", "symbol_name"],
    ),
    _function(
        "list_directory",
        "List files and subdirectories in a directory up to max_depth (default 2).",
        {
            "directory_path": {"type": "string"},
            "max_depth": {"type": "integer"},
        },
        [],
    ),
    _function(
        "search_directory",
        "Search file names and contents using a regular expression.",
        {
            "pattern": {"type": "string"},
            "directory_path": {"type": "string"},
            "max_depth": {"type": "integer"},
        },
        ["pattern"],
    ),
    _function(
        "create_file",
        "Create or completely overwrite a file with the supplied content.",
        {
            "file_path": {"type": "string"},
            "content": {"type": "string"},
        },
        ["file_path", "content"],
    ),
    _function(
        "edit_file",
        "Replace an exact unique target block in a file, or append when append is true.",
        {
            "file_path": {"type": "string"},
            "target": {"type": "string"},
            "replacement": {"type": "string"},
            "append": {"type": "boolean"},
        },
        ["file_path"],
    ),
    _function(
        "execute_command",
        "Run a finite shell command in the workspace (child processes are terminated when the command exits).",
        {
            "command": {"type": "string"},
            "timeout": {"type": "number"},
            "cwd": {"type": "string"},
        },
        ["command"],
    ),
    _function(
        "start_background_process",
        "Start a managed background server or long-running process (automatically cleaned up when step ends).",
        {
            "command": {"type": "string"},
            "cwd": {"type": "string"},
            "wait_seconds": {"type": "number"},
        },
        ["command"],
    ),
    _function(
        "read_background_process",
        "Check liveness and read recent output logs from a managed background process.",
        {
            "process_id": {"type": "string"},
            "tail_lines": {"type": "integer"},
        },
        ["process_id"],
    ),
    _function(
        "stop_background_process",
        "Stop a managed background process by process_id, or all active processes if omitted.",
        {
            "process_id": {"type": "string"},
        },
        [],
    ),
    _function(
        "web_search",
        "Search the web for documentation or current information.",
        {
            "query": {"type": "string"},
        },
        ["query"],
    ),
]