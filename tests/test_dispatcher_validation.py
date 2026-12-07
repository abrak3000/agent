"""Tests for pre-dispatch Executor tool-call validation."""

from __future__ import annotations

from dataclasses import dataclass, field

from tools.dispatcher import validate_tool_calls


@dataclass
class _Call:
    action: str
    params: dict[str, str] = field(default_factory=dict)


def test_valid_calls_pass() -> None:
    calls = [
        _Call("read_file", {"file_path": "a.py"}),
        _Call("create_file", {"file_path": "b.py", "content": ""}),
        _Call("edit_file", {"file_path": "b.py", "target": "x", "replacement": "y"}),
        _Call("edit_file", {"file_path": "b.py", "append": "true", "replacement": "z"}),
        _Call("execute_command", {"command": "pytest -q"}),
        _Call("finish_task", {"summary": "done"}),
    ]
    assert validate_tool_calls(calls) is None


def test_unknown_action_is_rejected() -> None:
    error = validate_tool_calls([_Call("rm_rf", {"file_path": "x"})])
    assert error is not None
    assert "unknown action" in error


def test_missing_required_parameter_is_rejected() -> None:
    error = validate_tool_calls([_Call("read_file", {})])
    assert error is not None
    assert "file_path" in error


def test_create_file_requires_explicit_content_key() -> None:
    error = validate_tool_calls([_Call("create_file", {"file_path": "empty.py"})])
    assert error is not None
    assert "content" in error

    assert validate_tool_calls(
        [_Call("create_file", {"file_path": "empty.py", "content": ""})]
    ) is None


def test_edit_file_requires_target_or_append() -> None:
    error = validate_tool_calls(
        [_Call("edit_file", {"file_path": "a.py", "replacement": "x"})]
    )
    assert error is not None
    assert "target" in error

    assert validate_tool_calls(
        [_Call("edit_file", {"file_path": "a.py", "append": "true", "replacement": "x"})]
    ) is None


def test_empty_required_value_is_rejected() -> None:
    error = validate_tool_calls([_Call("execute_command", {"command": "   "})])
    assert error is not None
    assert "empty value" in error


def test_no_tool_calls_is_rejected() -> None:
    assert validate_tool_calls([]) is not None
