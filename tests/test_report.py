"""Tests for the Markdown diagnostic report writer."""

from __future__ import annotations

from pathlib import Path

from agent.events import AgentEvent
from agent.report import RunReportWriter


def test_report_captures_prompts_thoughts_answers_and_harness_anomalies(tmp_path: Path) -> None:
    report_path = tmp_path / "run" / "report.md"
    trace_path = tmp_path / "run" / "trace.jsonl"
    writer = RunReportWriter(
        report_path,
        workspace_root=tmp_path / "ws",
        user_goal="Fix calculator division bug",
        provider="laguna",
        model="poolside/laguna-xs-2.1",
        trace_path=trace_path,
    )

    events = [
        AgentEvent(
            timestamp="2026-12-07T10:00:00+00:00",
            kind="run_started",
            step_index=0,
            role="orchestrator",
            message="Agent run started",
            data={
                "workspace_root": str(tmp_path / "ws"),
                "user_goal": "Fix calculator division bug",
                "max_steps": 10,
                "max_executor_turns": 24,
                "model": "poolside/laguna-xs-2.1",
                "base_url": "https://integrate.api.nvidia.com/v1",
                "snapshots_available": True,
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:02+00:00",
            kind="llm_response",
            step_index=0,
            role="step_planner",
            message="Response validation error in step_planner: Missing <notes_ab12>",
            data={
                "attempt": 1,
                "duration_ms": 450,
                "total_tokens": 9200,
                "block_tokens": {"system_env": 5400, "active_task": 300},
                "selected_symbol_paths": ["calc.py"],
                "decider_info": {"selection_backend": "decider_score", "candidate_count": 3},
                "thoughts": "I need to plan the fix first.",
                "answer": "<status_ab12>continue</status_ab12>",
                "system_instruction": "SECRET_SYSTEM_PROMPT",
                "question": "## Active Step Task\n```python\nprint('hi')\n```",
                "parse_ok": False,
                "parse_error": "Missing required <notes_ab12> tag.",
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:05+00:00",
            kind="step_planner_decision",
            step_index=0,
            role="step_planner",
            message="status=continue",
            data={
                "status": "continue",
                "executor_task": "Edit calc.py to guard division by zero.",
                "summary": "Delegated division guard.",
                "todo_updated": True,
                "notes_mode": "replace",
                "notes_chars": 120,
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:07+00:00",
            kind="harness_action",
            step_index=0,
            role="orchestrator",
            message="Executor context compacted on turn 2: 26000 -> 18500 tokens (summarized_older_turns)",
            data={
                "category": "context_compacted",
                "executor_turn": 2,
                "tokens_before": 26000,
                "tokens_after": 18500,
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:10+00:00",
            kind="llm_response",
            step_index=0,
            role="executor",
            message="executor responded in 310ms",
            data={
                "attempt": 1,
                "executor_turn": 2,
                "max_executor_turns": 24,
                "duration_ms": 310,
                "total_tokens": 18500,
                "block_tokens": {"system_env": 5600, "read_files": 2100},
                "thoughts": "Checking calc.py before editing.",
                "answer": "",
                "native_tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "edit_file", "arguments": {"file_path": "calc.py"}},
                    }
                ],
                "system_instruction": "SECRET_SYSTEM_PROMPT",
                "question": "[Turn Message #1 | user]\nEdit calc.py",
                "parse_ok": True,
                "parse_error": "",
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:11+00:00",
            kind="tool_executed",
            step_index=0,
            role="executor",
            message="",
            data={
                "tool": "edit_file",
                "success": True,
                "args": {"file_path": "calc.py"},
                "result_preview": '{"success": true}',
                "executor_turn": 2,
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:12+00:00",
            kind="verification",
            step_index=0,
            role="verifier",
            message="ruff failed on calc.py",
            data={
                "passed": False,
                "diagnostics": "calc.py:4:1: F821 undefined name 'ZeroDivisionErrorX'",
            },
        ),
        AgentEvent(
            timestamp="2026-12-07T10:00:15+00:00",
            kind="terminated",
            step_index=1,
            role="step_planner",
            message="Completed successfully.",
            data={"status": "COMPLETED"},
        ),
    ]

    for ev in events:
        writer(ev)
    writer.close()

    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8")

    # System prompt must NOT be leaked into the non-system prompt blocks
    assert "SECRET_SYSTEM_PROMPT" not in content
    assert "## Active Step Task" in content
    assert "[Turn Message #1 | user]" in content
    # Thoughts and answers preserved
    assert "I need to plan the fix first." in content
    assert "<status_ab12>continue</status_ab12>" in content
    assert "Checking calc.py before editing." in content
    # Anomalies index highlights parse error, compaction, and verifier failure
    assert "PARSE / VALIDATION ERROR" in content
    assert "HARNESS (context_compacted)" in content
    assert "VERIFIER FAIL" in content
    assert "F821 undefined name" in content
    # Fence safety for triple backticks inside prompt
    assert "````markdown" in content
