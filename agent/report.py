"""Human-readable Markdown diagnostic report writer for agent runs."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from agent.events import AgentEvent


def _safe_fence(text: str, lang: str = "text") -> tuple[str, str]:
    """Return opening and closing backtick fences longer than any run in ``text``."""
    max_run = 2
    cur = 0
    for ch in text:
        if ch == "`":
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    ticks = "`" * (max_run + 1)
    return f"{ticks}{lang}", ticks


def _fenced_block(text: str, lang: str = "text") -> str:
    body = text.rstrip("\n")
    if not body:
        body = "(empty)"
    open_f, close_f = _safe_fence(body, lang)
    return f"{open_f}\n{body}\n{close_f}"


def _details_block(summary: str, body_markdown: str, *, open_by_default: bool = False) -> str:
    attr = " open" if open_by_default else ""
    return f"<details{attr}>\n<summary>{summary}</summary>\n\n{body_markdown}\n\n</details>"


def _fmt_json(data: Any) -> str:
    try:
        return json.dumps(data, ensure_ascii=False, indent=2)
    except TypeError:
        return str(data)


def _compact_args_line(args: dict[str, Any], max_val_len: int = 90) -> str:
    parts: list[str] = []
    for key, val in args.items():
        if val is None:
            continue
        text = str(val).replace("\n", "\\n")
        if len(text) > max_val_len:
            text = text[: max_val_len - 3] + "..."
        parts.append(f"{key}={text!r}")
    return ", ".join(parts)


def _format_block_tokens(blocks: dict[str, Any]) -> str:
    if not blocks:
        return ""
    keys = (
        ("sys", "system_env"),
        ("hist", "dialog_history"),
        ("notes", "agent_notes"),
        ("sym", "symbol_tables"),
        ("read", "read_files"),
        ("tools", "tool_results"),
        ("task", "active_task"),
    )
    parts = [f"{label}={blocks.get(k, 0)}" for label, k in keys if k in blocks]
    return " ".join(parts)


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class RunReportWriter:
    """Event sink that maintains a rich Markdown diagnostic report (``report.md``).

    Captures every prompt sent to the model (without system prompt), model thoughts,
    raw answers, native tool calls, tool outcomes, and internal harness actions
    (Decider ranking, terminal distillation, 30k-ceiling trims, context compactions,
    duplicate-call loop breaking, snapshots, verification, and history compression).
    """

    def __init__(
        self,
        report_path: str | Path,
        *,
        workspace_root: str | Path | None = None,
        user_goal: str = "",
        provider: str = "",
        model: str = "",
        trace_path: str | Path | None = None,
    ) -> None:
        self.report_path = Path(report_path).expanduser().resolve()
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace_root = str(Path(workspace_root).expanduser().resolve()) if workspace_root else ""
        self.user_goal = user_goal
        self.provider = provider
        self.model = model
        self.trace_path = str(Path(trace_path).expanduser().resolve()) if trace_path else ""
        self._events: list[AgentEvent] = []
        self._dirty = False

    def __call__(self, event: AgentEvent) -> None:
        self._events.append(event)
        self._dirty = True
        if event.kind in {
            "run_started",
            "step_planner_decision",
            "llm_response",
            "llm_error",
            "tool_executed",
            "verification",
            "harness_action",
            "step_completed",
            "blocked",
            "terminated",
        }:
            self.flush()

    def flush(self) -> None:
        """Render and atomically write the current report to ``report_path``."""
        if not self._dirty and self.report_path.exists():
            return
        rendered = self.render_markdown()
        _atomic_write_text(self.report_path, rendered)
        self._dirty = False

    def close(self) -> None:
        self._dirty = True
        self.flush()

    def __enter__(self) -> RunReportWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def render_markdown(self) -> str:
        """Render the complete diagnostic Markdown report from collected events."""
        run_meta = self._extract_run_metadata()
        anomalies = self._collect_anomalies()
        stats = self._collect_stats()

        lines: list[str] = []
        lines.append("# Agent Run Diagnostic Report")
        lines.append("")

        # 1. Summary Table
        lines.append("## 1. Run Summary")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| :--- | :--- |")
        lines.append(f"| **Status** | `{run_meta['status']}` |")
        lines.append(f"| **Workspace** | `{run_meta['workspace_root'] or '(unknown)'}` |")
        if run_meta["provider"]:
            lines.append(f"| **Provider** | `{run_meta['provider']}` |")
        if run_meta["model"]:
            lines.append(f"| **Model** | `{run_meta['model']}` |")
        if run_meta["base_url"]:
            lines.append(f"| **Base URL** | `{run_meta['base_url']}` |")
        lines.append(f"| **Started (UTC)** | `{run_meta['started_at']}` |")
        if run_meta["duration_str"]:
            lines.append(f"| **Duration** | `{run_meta['duration_str']}` |")
        lines.append(
            f"| **Steps** | `{stats['steps_seen']} / {run_meta['max_steps']}` "
            f"(max executor turns/step: `{run_meta['max_executor_turns']}`) |"
        )
        lines.append(
            f"| **LLM Calls** | `{stats['llm_calls']}` "
            f"(step_planner={stats['planner_calls']}, executor={stats['executor_calls']}, "
            f"parse_errors={stats['parse_errors']}, llm_errors={stats['llm_errors']}) |"
        )
        lines.append(
            f"| **Tool Calls** | `{stats['tool_calls']}` "
            f"(ok={stats['tool_ok']}, err={stats['tool_err']}, duplicate_blocked={stats['duplicate_blocked']}) |"
        )
        lines.append(
            f"| **Verifications** | `pass={stats['verif_pass']}, fail={stats['verif_fail']}` |"
        )
        lines.append(
            f"| **Harness Interventions** | `compactions={stats['compactions']}, "
            f"overflow_trims={stats['overflow_trims']}, "
            f"history_compressed={stats['history_compressed']}, "
            f"loop_aborts={stats['loop_aborts']}` |"
        )
        lines.append(
            f"| **Shadow-Git Snapshots** | `{run_meta['snapshots_status']}` |"
        )
        if self.trace_path:
            lines.append(f"| **JSONL Trace** | `{self.trace_path}` |")
        lines.append(f"| **Report File** | `{self.report_path}` |")
        lines.append("")

        lines.append("### User Goal")
        lines.append("")
        lines.append(_fenced_block(run_meta["user_goal"] or "(not recorded)", "text"))
        lines.append("")

        if run_meta["final_message"]:
            lines.append(f"### Final Outcome (`{run_meta['status']}`)")
            lines.append("")
            lines.append(_fenced_block(run_meta["final_message"], "text"))
            lines.append("")

        # 2. Anomalies / Errors Index
        lines.append("## 2. Errors & Harness Anomalies Index")
        lines.append("")
        if not anomalies:
            lines.append("No errors, parse failures, duplicate blocks, or compactions recorded.")
        else:
            for item in anomalies:
                lines.append(f"- {item}")
        lines.append("")

        # 3. Step-by-step timeline
        lines.append("## 3. Chronological Step-by-Step Execution")
        lines.append("")
        steps = self._group_events_by_step()
        if not steps:
            lines.append("_No step events recorded yet._")
            lines.append("")
            return "\n".join(lines)

        for step_index, step_events in steps:
            lines.extend(self._render_step(step_index, step_events))

        return "\n".join(lines).rstrip() + "\n"

    def _extract_run_metadata(self) -> dict[str, Any]:
        workspace = self.workspace_root
        goal = self.user_goal
        model = self.model
        base_url = ""
        max_steps: Any = "?"
        max_exec_turns: Any = "?"
        snapshots_status = "unknown"
        status = "RUNNING"
        final_message = ""

        first_ts = self._events[0].timestamp if self._events else ""
        last_ts = self._events[-1].timestamp if self._events else ""

        for ev in self._events:
            d = ev.data
            if ev.kind == "run_started":
                workspace = str(d.get("workspace_root") or workspace)
                goal = str(d.get("user_goal") or goal)
                model = str(d.get("model") or model)
                base_url = str(d.get("base_url") or base_url)
                max_steps = d.get("max_steps", max_steps)
                max_exec_turns = d.get("max_executor_turns", max_exec_turns)
                if d.get("snapshots_available"):
                    snapshots_status = "enabled"
                else:
                    reason = str(d.get("snapshot_disabled_reason") or "disabled")
                    snapshots_status = f"disabled ({reason})"
            elif ev.kind == "blocked":
                status = "BLOCKED"
                final_message = ev.message
            elif ev.kind == "terminated":
                status = str(d.get("status") or "TERMINATED")
                final_message = ev.message

        duration_str = ""
        t0, t1 = _parse_iso(first_ts), _parse_iso(last_ts)
        if t0 is not None and t1 is not None:
            secs = max(0.0, (t1 - t0).total_seconds())
            duration_str = f"{secs:.1f}s"

        return {
            "workspace_root": workspace,
            "user_goal": goal,
            "provider": self.provider,
            "model": model,
            "base_url": base_url,
            "max_steps": max_steps,
            "max_executor_turns": max_exec_turns,
            "snapshots_status": snapshots_status,
            "status": status,
            "final_message": final_message,
            "started_at": first_ts or "(not started)",
            "duration_str": duration_str,
        }

    def _collect_stats(self) -> dict[str, int]:
        stats = {
            "steps_seen": 0,
            "llm_calls": 0,
            "planner_calls": 0,
            "executor_calls": 0,
            "parse_errors": 0,
            "llm_errors": 0,
            "tool_calls": 0,
            "tool_ok": 0,
            "tool_err": 0,
            "duplicate_blocked": 0,
            "verif_pass": 0,
            "verif_fail": 0,
            "compactions": 0,
            "overflow_trims": 0,
            "history_compressed": 0,
            "loop_aborts": 0,
        }
        step_indices: set[int] = set()
        for ev in self._events:
            d = ev.data
            if ev.kind not in {"run_started", "state_snapshot"}:
                step_indices.add(ev.step_index)
            if ev.kind == "llm_response":
                stats["llm_calls"] += 1
                if ev.role == "step_planner":
                    stats["planner_calls"] += 1
                elif ev.role == "executor":
                    stats["executor_calls"] += 1
                if not d.get("parse_ok", True):
                    stats["parse_errors"] += 1
            elif ev.kind == "llm_error":
                stats["llm_calls"] += 1
                stats["llm_errors"] += 1
            elif ev.kind == "tool_executed":
                stats["tool_calls"] += 1
                if d.get("duplicate_blocked"):
                    stats["duplicate_blocked"] += 1
                elif d.get("success"):
                    stats["tool_ok"] += 1
                else:
                    stats["tool_err"] += 1
            elif ev.kind == "verification":
                if d.get("passed"):
                    stats["verif_pass"] += 1
                else:
                    stats["verif_fail"] += 1
            elif ev.kind == "harness_action":
                cat = d.get("category")
                if cat == "context_compacted":
                    stats["compactions"] += 1
                elif cat == "prompt_overflow_trim":
                    stats["overflow_trims"] += 1
                elif cat == "history_compressed":
                    stats["history_compressed"] += 1
                elif cat == "loop_aborted":
                    stats["loop_aborted"] += 1
        stats["steps_seen"] = len(step_indices)
        return stats

    def _collect_anomalies(self) -> list[str]:
        items: list[str] = []
        for ev in self._events:
            d = ev.data
            step_num = ev.step_index + 1
            turn = d.get("executor_turn")
            loc = f"[Step {step_num}" + (f" / Turn {turn}]" if turn else "]")
            anchor = f"#step-{step_num}"

            if ev.kind == "llm_error":
                items.append(
                    f"**LLM ERROR** [{loc}]({anchor}) `{ev.role}` (attempt {d.get('attempt', 1)}): `{ev.message}`"
                )
            elif ev.kind == "llm_response" and not d.get("parse_ok", True):
                items.append(
                    f"**PARSE / VALIDATION ERROR** [{loc}]({anchor}) `{ev.role}` (attempt {d.get('attempt', 1)}): `{d.get('parse_error', '')}`"
                )
            elif ev.kind == "llm_response":
                dec = d.get("decider_info") or {}
                if dec.get("decider_error"):
                    items.append(
                        f"**DECIDER FALLBACK** [{loc}]({anchor}) `{ev.role}` fell back to `{dec.get('selection_backend')}`: `{dec.get('decider_error')}`"
                    )
            elif ev.kind == "tool_executed" and not d.get("success", False):
                tool_name = d.get("tool", "?")
                if d.get("duplicate_blocked"):
                    items.append(
                        f"**DUPLICATE BLOCKED** [{loc}]({anchor}) `{tool_name}({_compact_args_line(d.get('args') or {}, 50)})`"
                    )
                else:
                    items.append(
                        f"**TOOL ERROR** [{loc}]({anchor}) `{tool_name}({_compact_args_line(d.get('args') or {}, 50)})`"
                    )
            elif ev.kind == "verification" and not d.get("passed", False):
                items.append(f"**VERIFIER FAIL** [{loc}]({anchor}): {ev.message}")
            elif ev.kind == "harness_action":
                cat = d.get("category")
                if cat in {
                    "loop_aborted",
                    "prompt_overflow_trim",
                    "context_compacted",
                    "snapshot_error",
                    "turn_budget_notice",
                    "history_compressed",
                    "read_files_evicted",
                }:
                    items.append(f"**HARNESS ({cat})** [{loc}]({anchor}): {ev.message}")
                elif cat == "executor_exit" and d.get("reason") != "finished_by_model":
                    items.append(f"**HARNESS (executor_exit)** [{loc}]({anchor}): {ev.message}")
                elif cat == "terminal_distill" and (d.get("locate_error") or d.get("mode") == "tail_fallback"):
                    items.append(
                        f"**HARNESS (terminal_distill/{d.get('mode')})** [{loc}]({anchor}): {ev.message}"
                    )
            elif ev.kind == "blocked":
                items.append(f"**BLOCKED** [{loc}]({anchor}): {ev.message}")
            elif ev.kind == "terminated" and d.get("status") != "COMPLETED":
                items.append(f"**TERMINATED ({d.get('status')})** [{loc}]({anchor}): {ev.message}")
        return items

    def _group_events_by_step(self) -> list[tuple[int, list[AgentEvent]]]:
        grouped: dict[int, list[AgentEvent]] = {}
        order: list[int] = []
        for ev in self._events:
            if ev.kind == "run_started":
                continue
            if ev.kind == "state_snapshot" and ev.step_index not in grouped and ev.step_index == 0:
                # Initial pre-step snapshot before any real step started; keep once step 0 exists.
                grouped.setdefault(ev.step_index, []).append(ev)
                order.append(ev.step_index)
                continue
            if ev.step_index not in grouped:
                grouped[ev.step_index] = []
                order.append(ev.step_index)
            grouped[ev.step_index].append(ev)
        return [(idx, grouped[idx]) for idx in order]

    def _render_step(self, step_index: int, step_events: list[AgentEvent]) -> list[str]:
        step_num = step_index + 1
        lines: list[str] = []
        lines.append(f'<a id="step-{step_num}"></a>')
        lines.append(f"### Step {step_num} (`step_index={step_index}`)")
        lines.append("")

        last_snapshot: AgentEvent | None = None
        last_turn_seen: int | None = None

        for ev in step_events:
            d = ev.data
            if ev.kind == "state_snapshot":
                last_snapshot = ev
                continue

            if ev.kind == "prompt_compiled":
                # Metadata from prompt_compiled is already shown on llm_response / harness_action.
                continue

            if ev.kind == "llm_request":
                # Wait for matching llm_response or llm_error which holds full prompt+response.
                continue

            if ev.kind == "harness_action":
                turn = d.get("executor_turn")
                if turn and turn != last_turn_seen:
                    lines.append(f"#### Executor Turn {turn}/{d.get('max_executor_turns', '?')}")
                    lines.append("")
                    last_turn_seen = turn
                cat = d.get("category", "action")
                lines.append(f"> **[Harness · `{cat}`]** ({ev.timestamp}) {ev.message}")
                lines.append("")
                continue

            if ev.kind == "llm_error":
                turn = d.get("executor_turn")
                header = (
                    f"#### Executor Turn {turn}/{d.get('max_executor_turns', '?')} — LLM Error (Attempt {d.get('attempt', 1)})"
                    if ev.role == "executor" and turn
                    else f"#### {ev.role} — LLM Error (Attempt {d.get('attempt', 1)})"
                )
                lines.append(header)
                lines.append("")
                lines.append(f"- **Error:** `{ev.message}`")
                lines.append(f"- **Duration:** `{d.get('duration_ms', 0)} ms`")
                q_text = str(d.get("question") or "")
                if q_text:
                    lines.append("")
                    lines.append(
                        _details_block(
                            "Prompt sent to model (without system prompt)",
                            _fenced_block(q_text, "markdown"),
                        )
                    )
                lines.append("")
                continue

            if ev.kind == "llm_response":
                turn = d.get("executor_turn")
                attempt = d.get("attempt", 1)
                parse_ok = bool(d.get("parse_ok", True))
                badge = "OK" if parse_ok else "PARSE_ERROR"

                if ev.role == "step_planner":
                    lines.append(f"#### Step Planner (Attempt {attempt}) — `{badge}`")
                elif ev.role == "executor" and turn:
                    if turn != last_turn_seen or attempt > 1:
                        lines.append(
                            f"#### Executor Turn {turn}/{d.get('max_executor_turns', '?')} "
                            f"(Attempt {attempt}) — `{badge}`"
                        )
                    else:
                        lines.append(f"**Executor LLM Response (Attempt {attempt}) — `{badge}`**")
                    last_turn_seen = turn
                else:
                    lines.append(f"#### {ev.role} (Attempt {attempt}) — `{badge}`")
                lines.append("")

                total_tokens = d.get("total_tokens", 0)
                blocks_str = _format_block_tokens(d.get("block_tokens") or {})
                lines.append(
                    f"- **Tokens:** `{total_tokens}/30000`"
                    + (f" ({blocks_str})" if blocks_str else "")
                    + f" | **Latency:** `{d.get('duration_ms', 0)} ms`"
                )

                syms = d.get("selected_symbol_paths") or []
                dec_info = d.get("decider_info") or {}
                if syms or dec_info:
                    backend = dec_info.get("selection_backend") or "?"
                    cand_cnt = dec_info.get("candidate_count", "?")
                    pre_lex = " (lexical pre-ranked >255)" if dec_info.get("pre_ranked_by_lexical") else ""
                    sym_list = ", ".join(f"`{p}`" for p in syms) if syms else "(none)"
                    lines.append(
                        f"- **Symbol Tables (`{backend}`, {cand_cnt} candidates{pre_lex}):** {sym_list}"
                    )
                    if dec_info.get("decider_error"):
                        lines.append(f"- **Decider Error:** `{dec_info['decider_error']}`")

                trims = d.get("overflow_trims") or []
                if trims:
                    lines.append(f"- **30k Overflow Trims:** `{'; '.join(trims)}`")

                if not parse_ok:
                    lines.append(f"- **Validation / Parse Error:** `{d.get('parse_error', '')}`")
                lines.append("")

                q_text = str(d.get("question") or "")
                if q_text:
                    q_label = (
                        f"Prompt sent to model without system prompt (Turn {turn}, Attempt {attempt})"
                        if turn
                        else f"Prompt sent to model without system prompt (Attempt {attempt})"
                    )
                    lines.append(_details_block(q_label, _fenced_block(q_text, "markdown")))
                    lines.append("")

                thoughts = str(d.get("thoughts") or "").strip()
                if thoughts:
                    lines.append("**Model Thoughts:**")
                    lines.append("")
                    lines.append(_fenced_block(thoughts, "text"))
                    lines.append("")

                answer = str(d.get("answer") or "").strip()
                if answer:
                    lines.append("**Model Answer:**")
                    lines.append("")
                    lines.append(_fenced_block(answer, "text"))
                    lines.append("")

                tool_calls = d.get("native_tool_calls") or []
                if tool_calls:
                    lines.append("**Native Tool Calls Requested:**")
                    lines.append("")
                    for idx, tc in enumerate(tool_calls, start=1):
                        fn = tc.get("function") or {}
                        tname = fn.get("name", "?")
                        targs = fn.get("arguments", {})
                        lines.append(f"{idx}. `{tname}` (`id={tc.get('id', '')}`):")
                        lines.append("")
                        lines.append(_fenced_block(_fmt_json(targs), "json"))
                    lines.append("")
                continue

            if ev.kind == "step_planner_decision":
                lines.append("**Step Planner Decision (Parsed by Harness):**")
                lines.append("")
                lines.append(
                    f"- **Status:** `{d.get('status')}` | "
                    f"**Todo Updated:** `{d.get('todo_updated')}` | "
                    f"**Notes Mode:** `{d.get('notes_mode')}` (`{d.get('notes_chars', 0)}` chars)"
                )
                if d.get("summary"):
                    lines.append(f"- **Summary:** {d['summary']}")
                if d.get("executor_task"):
                    lines.append("")
                    lines.append("**Assigned `executor_task`:**")
                    lines.append("")
                    lines.append(_fenced_block(str(d["executor_task"]), "markdown"))
                lines.append("")
                continue

            if ev.kind == "tool_executed":
                tool_name = str(d.get("tool", "?"))
                ok = bool(d.get("success", False))
                if d.get("duplicate_blocked"):
                    badge = "DUPLICATE BLOCKED"
                elif ok:
                    badge = "OK"
                else:
                    badge = "ERR"
                args_str = _compact_args_line(d.get("args") or {})
                lines.append(f"- **Tool `{tool_name}`({args_str}) -> `{badge}`**")
                preview = str(d.get("result_preview") or "").strip()
                if preview:
                    lines.append("")
                    lines.append(
                        _details_block(
                            f"Tool output preview ({tool_name})",
                            _fenced_block(preview, "json"),
                            open_by_default=(not ok),
                        )
                    )
                lines.append("")
                continue

            if ev.kind == "verification":
                passed = bool(d.get("passed", False))
                badge = "PASS" if passed else "FAIL"
                lines.append(f"#### Verifier — `{badge}`")
                lines.append("")
                lines.append(f"- **Summary:** {ev.message}")
                diag = str(d.get("diagnostics") or "").strip()
                if diag:
                    lines.append("")
                    lines.append(
                        _details_block(
                            "Verifier diagnostics",
                            _fenced_block(diag, "text"),
                            open_by_default=(not passed),
                        )
                    )
                lines.append("")
                continue

            if ev.kind == "blocked":
                lines.append(f"> **[BLOCKED]** {ev.message}")
                lines.append("")
                continue

            if ev.kind == "step_completed":
                failed = bool(d.get("step_failed", False))
                lines.append(
                    f"**Step {step_num} Completed:** `{'FAILED' if failed else 'OK'}`"
                    + (f" — {ev.message}" if ev.message else "")
                )
                lines.append("")
                continue

            if ev.kind == "terminated":
                lines.append(f"> **[Terminated: `{d.get('status')}`]** {ev.message}")
                lines.append("")

        if last_snapshot is not None:
            sd = last_snapshot.data
            snap_parts: list[str] = []
            todo_state = str(sd.get("todo_state") or "").strip()
            if todo_state:
                snap_parts.append("**`todo_state`:**\n\n" + _fenced_block(todo_state, "markdown"))
            notes = str(sd.get("agent_notes") or "").strip()
            if notes:
                snap_parts.append("**`Agent Notes`:**\n\n" + _fenced_block(notes, "markdown"))
            read_files = sd.get("read_files") or []
            if read_files:
                rf_lines = [
                    f"- `{rf.get('path')}` (lines={rf.get('total_lines')}, full={rf.get('full')}, modified={rf.get('modified')}, slices={rf.get('slices')})"
                    for rf in read_files
                ]
                snap_parts.append("**Tracked `Read Files`:**\n\n" + "\n".join(rf_lines))
            if snap_parts:
                lines.append(
                    _details_block(
                        f"End-of-Step {step_num} State Snapshot (todo / notes / read_files)",
                        "\n\n".join(snap_parts),
                    )
                )
                lines.append("")

        lines.append("---")
        lines.append("")
        return lines
