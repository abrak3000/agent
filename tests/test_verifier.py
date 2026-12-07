"""Tests for WorkspaceVerifier full-suite gating and honest summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.verifier import VerifierConfig, WorkspaceVerifier


class _FakeDecider:
    def distill_terminal_output(
        self,
        *,
        stdout: str,
        stderr: str,
        exit_code: Any,
    ) -> str:
        text = (stderr or stdout).strip()
        return text or f"exit_code={exit_code}"


def _make_verifier(workspace: Path, **config: Any) -> WorkspaceVerifier:
    return WorkspaceVerifier(
        workspace,
        _FakeDecider(),  # type: ignore[arg-type]
        config=VerifierConfig(**config),
    )


def _make_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    tests = workspace / "tests"
    tests.mkdir()
    (tests / "test_app.py").write_text(
        "from app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    venv_bin = workspace / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").write_text("", encoding="utf-8")
    (venv_bin / "pytest").write_text("", encoding="utf-8")
    return workspace


def test_full_suite_uses_workspace_venv_and_all_tests(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    workspace = _make_workspace(tmp_path)
    commands: list[str] = []

    def fake_execute(*, command: str, timeout: float, cwd: str) -> str:
        commands.append(command)
        return json.dumps({"success": True, "exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr("agent.verifier.execute_command", fake_execute)
    verifier = _make_verifier(workspace)
    result = verifier.verify([str(workspace / "app.py")], full_suite=True)

    assert result.passed is True
    pytest_commands = [cmd for cmd in commands if "pytest" in cmd]
    assert pytest_commands
    command = pytest_commands[0]
    assert str(workspace / ".venv" / "bin" / "python") in command
    assert "-m pytest -q" in command
    assert "test_app.py" not in command
    assert "full test suite" in result.summary


def test_targeted_verification_only_runs_related_tests(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    workspace = _make_workspace(tmp_path)
    commands: list[str] = []

    def fake_execute(*, command: str, timeout: float, cwd: str) -> str:
        commands.append(command)
        return json.dumps({"success": True, "exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr("agent.verifier.execute_command", fake_execute)
    verifier = _make_verifier(workspace)
    result = verifier.verify([str(workspace / "app.py")])

    assert result.passed is True
    pytest_commands = [cmd for cmd in commands if "pytest" in cmd]
    assert pytest_commands
    assert "test_app.py" in pytest_commands[0]
    assert "targeted tests" in result.summary


def test_pytest_exit_five_is_not_a_failure(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    workspace = _make_workspace(tmp_path)

    def fake_execute(*, command: str, timeout: float, cwd: str) -> str:
        if "pytest" in command:
            return json.dumps(
                {
                    "success": False,
                    "exit_code": 5,
                    "stdout": "",
                    "stderr": "no tests ran",
                }
            )
        return json.dumps({"success": True, "exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr("agent.verifier.execute_command", fake_execute)
    verifier = _make_verifier(workspace)
    result = verifier.verify([str(workspace / "app.py")], full_suite=True)

    assert result.passed is True
    assert "no tests collected" in result.summary


def test_failing_full_suite_blocks_completion(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    workspace = _make_workspace(tmp_path)

    def fake_execute(*, command: str, timeout: float, cwd: str) -> str:
        if "pytest" in command:
            return json.dumps(
                {
                    "success": False,
                    "exit_code": 1,
                    "stdout": "FAILED tests/test_app.py::test_add",
                    "stderr": "",
                }
            )
        return json.dumps({"success": True, "exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr("agent.verifier.execute_command", fake_execute)
    verifier = _make_verifier(workspace)
    result = verifier.verify([str(workspace / "app.py")], full_suite=True)

    assert result.passed is False
    assert "full test suite" in result.summary
    assert "test_add" in result.diagnostics


def test_syntax_error_is_reported_and_skips_tests(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    broken = workspace / "broken.py"
    broken.write_text("def nope(:\n", encoding="utf-8")
    commands: list[str] = []

    def fake_execute(*, command: str, timeout: float, cwd: str) -> str:
        commands.append(command)
        return json.dumps({"success": True, "exit_code": 0, "stdout": "", "stderr": ""})

    monkeypatch.setattr("agent.verifier.execute_command", fake_execute)
    verifier = _make_verifier(workspace)
    result = verifier.verify([str(broken)])

    assert result.passed is False
    assert result.syntax_errors
    assert commands == []
    assert "syntax" in result.summary
