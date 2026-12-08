"""Local Decider integration for Top-K Symbol Table selection and terminal distillation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Protocol, Sequence

from models.decider_models import ChoiceResult, LocateResult, LocateSpan
from runtime.protocol import RoleName
from runtime.snapshots import AgentState
from runtime.symbol_cache import ProjectFileMap, SymbolTableCache
from runtime.tokenizer import count_tokens

MAX_DECIDER_OPTIONS = 255
DEFAULT_MIN_RELEVANCE_SCORE = 0.25
VERBATIM_COMMAND_TOKEN_LIMIT = 350
DISTILLED_COMMAND_TOKEN_LIMIT = 1_500
LOCATE_INPUT_CHAR_LIMIT = 20_000
TAIL_FALLBACK_LINES = 15

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_SCORE_CRITERIA = ["irrelevant", "related", "essential"]


class DeciderLike(Protocol):
    """Minimal structural protocol satisfied by ``DeciderClient`` and test mocks."""

    def choice(
        self,
        state: object,
        options: list[str] | tuple[str, ...],
        question: str | None = None,
        *,
        temperature: float | None = None,
    ) -> ChoiceResult: ...

    def locate(
        self,
        state: str,
        queries: str,
    ) -> LocateResult: ...


@dataclass(frozen=True, slots=True)
class SymbolSelectionResult:
    """Selected and rendered Symbol Tables block with token accounting."""

    selected_paths: tuple[str, ...]
    rendered_text: str
    total_tokens: int
    ranked_paths: tuple[str, ...] = ()
    candidate_count: int = 0
    pre_ranked_by_lexical: bool = False
    selection_backend: str = ""
    decider_error: str = ""


def _lexical_rank(
    candidates: list[str],
    query_text: str,
    *,
    boost_rel_paths: set[str] | None = None,
) -> list[str]:
    """Deterministic keyword-overlap and error-path pre-ranker."""
    query_tokens = {tok.lower() for tok in _WORD_RE.findall(query_text)}
    boosted = boost_rel_paths or set()
    if not query_tokens and not boosted:
        return list(candidates)

    def _score_path(rel_path: str) -> tuple[int, int, str]:
        is_boosted = 0 if rel_path in boosted else 1
        path_tokens = {tok.lower() for tok in _WORD_RE.findall(rel_path)}
        overlap = len(query_tokens & path_tokens)
        return (is_boosted, -overlap, rel_path)

    return sorted(candidates, key=_score_path)


def _expand_and_merge_line_windows(
    text: str,
    spans: list[LocateSpan],
    *,
    context_lines: int = 2,
    force_tail_lines: int = 0,
) -> str:
    """Expand character spans to full line windows, merge overlaps, and join gaps."""
    lines = text.splitlines()
    if not lines:
        return ""

    offsets: list[tuple[int, int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        line_len = len(line)
        offsets.append((pos, pos + line_len))
        pos += line_len

    intervals: list[tuple[int, int]] = []
    for span in spans:
        start_line = 0
        end_line = len(lines) - 1
        for idx, (_l_start, l_end) in enumerate(offsets):
            if l_end > span.start:
                start_line = idx
                break
        for idx in range(start_line, len(offsets)):
            l_start, _ = offsets[idx]
            if l_start <= span.end:
                end_line = idx
            else:
                break
        s = max(0, start_line - context_lines)
        e = min(len(lines) - 1, end_line + context_lines)
        intervals.append((s, e))

    if force_tail_lines > 0:
        tail_start = max(0, len(lines) - force_tail_lines)
        intervals.append((tail_start, len(lines) - 1))

    if not intervals:
        return ""

    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    chunks: list[str] = []
    prev_end = -1
    for s, e in merged:
        if prev_end >= 0 and s > prev_end + 1:
            omitted = s - prev_end - 1
            chunks.append(f"... [omitted {omitted} line(s)] ...")
        elif prev_end == -1 and s > 0:
            chunks.append(f"... [omitted {s} leading line(s)] ...")
        chunks.extend(lines[s : e + 1])
        prev_end = e

    if prev_end < len(lines) - 1:
        chunks.append(f"... [omitted {len(lines) - 1 - prev_end} trailing line(s)] ...")

    return "\n".join(chunks)


def _cap_distilled_output(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    for line in reversed(lines):
        candidate = "\n".join([line, *kept]) if kept else line
        if count_tokens(candidate) <= max_tokens - 16:
            kept.insert(0, line)
        else:
            break
    if kept:
        return "... [distilled output trimmed to token cap] ...\n" + "\n".join(kept)
    return text[: max_tokens * 3]


def _build_locate_instruction(command: str, exit_code: int | None) -> str:
    """Build a command- and status-aware ``locate`` query."""
    cmd_brief = " ".join(command.split())[:200] if command else ""
    is_failure = exit_code is not None and exit_code != 0

    if is_failure:
        prefix = (
            f"Command failed (exit_code={exit_code}): {cmd_brief}. "
            if cmd_brief
            else f"Command failed (exit_code={exit_code}). "
        )
        return (
            prefix
            + "Find errors, exceptions, stack traces, failing assertions, missing dependencies, "
            "and root-cause lines."
        )

    if cmd_brief:
        return (
            f"Command succeeded: {cmd_brief}. "
            "Extract the primary useful output, returned data, check/test summaries, "
            "warnings, and created or modified paths relevant to this command."
        )
    return (
        "Extract the primary useful output, check or test summaries, returned values, "
        "warnings, and errors."
    )


class DeciderPipeline:
    """Runs local Decider scoring for Symbol Tables and ``locate`` for terminal logs."""

    def __init__(
        self,
        decider_client: DeciderLike,
        symbol_cache: SymbolTableCache,
        *,
        min_relevance_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
    ) -> None:
        self.decider = decider_client
        self.symbol_cache = symbol_cache
        self.min_relevance_score = min_relevance_score

    def render_symbol_tables(
        self,
        ranked_paths: Sequence[str],
        *,
        max_tokens: int,
        candidate_count: int = 0,
        pre_ranked_by_lexical: bool = False,
        selection_backend: str = "",
        decider_error: str = "",
    ) -> SymbolSelectionResult:
        """Render pre-ranked symbol outlines strictly within ``max_tokens``."""
        if max_tokens <= 0 or not ranked_paths:
            return SymbolSelectionResult(
                selected_paths=(),
                rendered_text="",
                total_tokens=0,
                ranked_paths=tuple(ranked_paths),
                candidate_count=candidate_count,
                pre_ranked_by_lexical=pre_ranked_by_lexical,
                selection_backend=selection_backend,
                decider_error=decider_error,
            )

        selected_paths: list[str] = []
        blocks: list[str] = []
        used_tokens = 0

        for rel_path in ranked_paths:
            entry = self.symbol_cache.get_outline(rel_path, max_value_len=60)
            if entry is None:
                continue

            block = f"### {rel_path}\n{entry.outline}"
            block_tokens = count_tokens(block)

            if used_tokens + block_tokens > max_tokens:
                tighter = self.symbol_cache.get_outline(rel_path, max_value_len=20)
                if tighter is not None:
                    tighter_block = f"### {rel_path}\n{tighter.outline}"
                    tighter_tokens = count_tokens(tighter_block)
                    if used_tokens + tighter_tokens <= max_tokens:
                        selected_paths.append(rel_path)
                        blocks.append(tighter_block)
                        used_tokens += tighter_tokens
                        continue
                continue

            selected_paths.append(rel_path)
            blocks.append(block)
            used_tokens += block_tokens

        rendered = "\n\n".join(blocks)
        return SymbolSelectionResult(
            selected_paths=tuple(selected_paths),
            rendered_text=rendered,
            total_tokens=count_tokens(rendered) if rendered else 0,
            ranked_paths=tuple(ranked_paths),
            candidate_count=candidate_count,
            pre_ranked_by_lexical=pre_ranked_by_lexical,
            selection_backend=selection_backend,
            decider_error=decider_error,
        )

    def select_symbol_tables(
        self,
        *,
        role: RoleName,
        state: AgentState,
        file_map: ProjectFileMap,
        task_prompt: str,
        top_k: int,
        max_tokens: int,
    ) -> SymbolSelectionResult:
        """Rank supported files via independent Decider scoring within role caps."""
        if top_k <= 0 or max_tokens <= 0 or not file_map.supported_relative_paths:
            return SymbolSelectionResult(selected_paths=(), rendered_text="", total_tokens=0)

        full_read_paths = state.read_files.full_file_paths()
        candidates: list[str] = []
        for rel_path in file_map.supported_relative_paths:
            resolved = str((state.workspace_root / rel_path).resolve())
            if resolved not in full_read_paths:
                candidates.append(rel_path)

        if not candidates:
            return SymbolSelectionResult(selected_paths=(), rendered_text="", total_tokens=0)

        history_text, _ = state.dialog_history.render(max_tokens=1_500)
        notes_text, _ = state.agent_notes.render()

        pre_ranked = False
        if len(candidates) > MAX_DECIDER_OPTIONS:
            pre_ranked = True
            boost_rel: set[str] = set()
            for abs_err in state.tool_results.active_error_paths():
                try:
                    boost_rel.add(Path(abs_err).relative_to(state.workspace_root).as_posix())
                except ValueError:
                    pass
            pre_query = f"{task_prompt}\n{notes_text}\n{history_text}"
            candidates = _lexical_rank(
                candidates,
                pre_query,
                boost_rel_paths=boost_rel,
            )[:MAX_DECIDER_OPTIONS]

        decider_state = (
            f"[Role]\n{role}\n\n"
            f"[Active Task]\n{task_prompt}\n\n"
            f"[Agent Notes]\n{notes_text}\n\n"
            f"[Dialog History]\n{history_text}\n\n"
            f"[Supported Project Files]\n" + "\n".join(candidates)
        )

        ranked_paths, backend, decider_err = self._rank_candidates_with_info(candidates, decider_state)
        return self.render_symbol_tables(
            ranked_paths[:top_k],
            max_tokens=max_tokens,
            candidate_count=len(candidates),
            pre_ranked_by_lexical=pre_ranked,
            selection_backend=backend,
            decider_error=decider_err,
        )

    def _rank_candidates(self, candidates: list[str], decider_state: str) -> list[str]:
        ranked, _, _ = self._rank_candidates_with_info(candidates, decider_state)
        return ranked

    def _rank_candidates_with_info(
        self,
        candidates: list[str],
        decider_state: str,
    ) -> tuple[list[str], str, str]:
        if not candidates:
            return [], "none", ""

        decide_fn: Any = getattr(self.decider, "decide", None)
        if callable(decide_fn):
            try:
                questions = {
                    path: {
                        "type": "score",
                        "instructions": f"How relevant is '{path}' to completing this task?",
                        "criteria": _SCORE_CRITERIA,
                    }
                    for path in candidates
                }
                resp = decide_fn({"state": decider_state, "questions": questions})
                answers = resp.get("answers", {}) if isinstance(resp, dict) else {}
                scored: list[tuple[float, str]] = []
                for path in candidates:
                    ans = answers.get(path, {})
                    raw_score = float(ans.get("score", 0.0)) if isinstance(ans, dict) else 0.0
                    if raw_score >= self.min_relevance_score:
                        scored.append((raw_score, path))
                scored.sort(key=lambda item: (-item[0], item[1]))
                return [path for _, path in scored], "decider_score", ""
            except Exception as exc:  # noqa: BLE001
                return _lexical_rank(candidates, decider_state), "lexical_fallback", str(exc)

        if len(candidates) <= 1:
            return list(candidates), "single_candidate", ""

        try:
            choice_result = self.decider.choice(
                decider_state,
                candidates,
                "Select the file most relevant to completing the active task.",
            )
            probs = choice_result.probabilities
            return (
                sorted(
                    candidates,
                    key=lambda p: (-float(probs.get(p, 0.0)), p),
                ),
                "decider_choice",
                "",
            )
        except Exception as exc:  # noqa: BLE001
            return _lexical_rank(candidates, decider_state), "lexical_fallback", str(exc)

    def distill_terminal_output(
        self,
        *,
        stdout: str,
        stderr: str,
        exit_code: int | None,
        command: str = "",
    ) -> str:
        """Keep short command output verbatim and distill >350-token logs via ``locate``."""
        text, _ = self.distill_terminal_output_with_info(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            command=command,
        )
        return text

    def distill_terminal_output_with_info(
        self,
        *,
        stdout: str,
        stderr: str,
        exit_code: int | None,
        command: str = "",
    ) -> tuple[str, dict[str, Any]]:
        """Distill terminal output and return diagnostic metadata for the run report."""
        sections: list[str] = []
        if stdout.strip():
            sections.append(f"[stdout]\n{stdout.strip()}")
        if stderr.strip():
            sections.append(f"[stderr]\n{stderr.strip()}")
        combined = "\n\n".join(sections)
        if not combined:
            return "", {"mode": "empty", "raw_tokens": 0, "distilled_tokens": 0, "spans_count": 0}

        raw_tokens = count_tokens(combined)
        if raw_tokens <= VERBATIM_COMMAND_TOKEN_LIMIT:
            return combined, {
                "mode": "verbatim",
                "raw_tokens": raw_tokens,
                "distilled_tokens": raw_tokens,
                "spans_count": 0,
            }

        locate_input = combined
        if len(combined) > LOCATE_INPUT_CHAR_LIMIT:
            head_len = LOCATE_INPUT_CHAR_LIMIT // 3
            tail_len = LOCATE_INPUT_CHAR_LIMIT - head_len
            locate_input = (
                combined[:head_len]
                + "\n... [middle log omitted before locate] ...\n"
                + combined[-tail_len:]
            )

        query = _build_locate_instruction(command, exit_code)
        spans: list[LocateSpan] = []
        locate_error = ""
        try:
            locate_res = self.decider.locate(locate_input, query)
            spans = list(locate_res.spans)
        except Exception as exc:  # noqa: BLE001
            spans = []
            locate_error = str(exc)

        is_failure = exit_code is not None and exit_code != 0
        context_lines = 2 if is_failure else 3
        force_tail = TAIL_FALLBACK_LINES if (is_failure or not spans) else 0
        distilled = _expand_and_merge_line_windows(
            locate_input,
            spans,
            context_lines=context_lines,
            force_tail_lines=force_tail,
        )
        mode = "decider_locate" if spans else "tail_fallback"
        if not distilled:
            distilled = "\n".join(locate_input.splitlines()[-TAIL_FALLBACK_LINES:])
            mode = "tail_fallback"

        final_text = _cap_distilled_output(distilled, DISTILLED_COMMAND_TOKEN_LIMIT)
        return final_text, {
            "mode": mode,
            "raw_tokens": raw_tokens,
            "distilled_tokens": count_tokens(final_text),
            "spans_count": len(spans),
            "locate_error": locate_error,
        }