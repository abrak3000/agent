"""Nonce-tagged XML protocol parser for Step Planner and plain-text Executor summaries."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import secrets
import string
from typing import Any, Literal

RoleName = Literal["step_planner", "executor"]

_UNCHANGED_MARKERS = frozenset({"unchanged", "(unchanged)", "no changes", "no change", "none"})


class XmlProtocolError(ValueError):
    """Raised when a model response violates the expected response contract."""


@dataclass(frozen=True, slots=True)
class NotesUpdate:
    """Agent Notes update emitted by Step Planner."""

    content: str
    mode: Literal["append", "replace", "clear"] = "replace"


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Single normalized tool invocation emitted by Executor."""

    action: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StepPlannerOutput:
    """Validated output of the Step Planner role."""

    status: Literal["continue", "project_completed", "blocked"]
    executor_task: str
    summary: str
    todo_state: str | None = None
    notes: NotesUpdate | None = None


@dataclass(frozen=True, slots=True)
class ExecutorOutput:
    """Validated output for one Executor turn."""

    tool_calls: list[ParsedToolCall]
    summary: str
    notes: NotesUpdate | None = None


@dataclass(frozen=True, slots=True)
class _TagMatch:
    name: str
    attrs: str
    inner: str
    start: int
    end: int


def generate_nonce() -> str:
    """Generate a per-request 2-letter + 2-digit nonce suffix (e.g. ``km92``)."""
    letters = "".join(secrets.choice(string.ascii_lowercase) for _ in range(2))
    digits = "".join(secrets.choice(string.digits) for _ in range(2))
    return f"{letters}{digits}"


def _parse_attrs(attr_text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    if not attr_text:
        return attrs
    for match in re.finditer(
        r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')',
        attr_text,
    ):
        key = match.group(1)
        val = match.group(2) if match.group(2) is not None else (match.group(3) or "")
        attrs[key] = val
    return attrs


def _find_tag_matches(text: str, tag_name: str, nonce: str) -> list[_TagMatch]:
    """Find balanced top-level occurrences of ``<{tag_name}_{nonce}>...</{tag_name}_{nonce}>``."""
    pattern = re.compile(
        rf"<(/?)({re.escape(tag_name)})_{re.escape(nonce)}(?:\s+([^>]*))?>",
    )
    matches: list[_TagMatch] = []
    depth = 0
    open_start = 0
    open_end = 0
    open_attrs = ""

    for m in pattern.finditer(text):
        is_close = m.group(1) == "/"
        if not is_close:
            if depth == 0:
                open_start = m.start()
                open_end = m.end()
                open_attrs = m.group(3) or ""
            depth += 1
        else:
            if depth == 0:
                continue
            depth -= 1
            if depth == 0:
                matches.append(
                    _TagMatch(
                        name=tag_name,
                        attrs=open_attrs,
                        inner=text[open_end : m.start()],
                        start=open_start,
                        end=m.end(),
                    )
                )
    return matches


def _find_first_tag(text: str, tag_name: str, nonce: str) -> _TagMatch | None:
    found = _find_tag_matches(text, tag_name, nonce)
    return found[0] if found else None


def _strip_tags(text: str, tag_names: tuple[str, ...], nonce: str) -> str:
    """Remove matched nonce-tagged blocks from ``text``."""
    spans: list[tuple[int, int]] = []
    for tag_name in tag_names:
        for match in _find_tag_matches(text, tag_name, nonce):
            spans.append((match.start, match.end))
    if not spans:
        return text

    spans.sort()
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def _extract_notes(
    text: str,
    nonce: str,
    *,
    default_mode: Literal["append", "replace"] = "replace",
) -> tuple[bool, NotesUpdate | None]:
    """Return ``(tag_present_and_nonempty, NotesUpdate | None)``."""
    match = _find_first_tag(text, "notes", nonce)
    if match is None:
        return False, None

    raw_content = match.inner.strip()
    attrs = _parse_attrs(match.attrs)
    raw_mode = attrs.get("mode", default_mode).strip().lower()

    if raw_mode == "clear":
        return True, NotesUpdate(content="", mode="clear")
    if not raw_content:
        return False, None
    if raw_content.lower() in _UNCHANGED_MARKERS:
        return True, None

    mode: Literal["append", "replace", "clear"] = "append" if raw_mode == "append" else "replace"
    return True, NotesUpdate(content=raw_content, mode=mode)


def parse_step_planner_response(
    text: str,
    nonce: str,
    *,
    require_todo_state: bool = False,
    require_notes: bool = False,
) -> StepPlannerOutput:
    """Parse and validate Step Planner XML output."""
    status_match = _find_first_tag(text, "status", nonce)
    if status_match is None:
        raise XmlProtocolError(f"Missing required <status_{nonce}>...</status_{nonce}> tag.")

    status_raw = status_match.inner.strip().lower()
    if status_raw not in {"continue", "project_completed", "blocked"}:
        raise XmlProtocolError(
            f"Invalid <status_{nonce}> value {status_raw!r}. "
            "Must be 'continue', 'project_completed', or 'blocked'."
        )
    status: Literal["continue", "project_completed", "blocked"] = status_raw  # type: ignore[assignment]

    todo_match = _find_first_tag(text, "todo_state", nonce)
    todo_state = (
        todo_match.inner.strip()
        if todo_match is not None and todo_match.inner.strip()
        else None
    )
    if require_todo_state and todo_state is None:
        raise XmlProtocolError(
            f"Missing or empty required <todo_state_{nonce}>...</todo_state_{nonce}> tag "
            "while the milestone checklist is still empty."
        )

    notes_present, notes = _extract_notes(text, nonce, default_mode="replace")
    if require_notes and not notes_present:
        raise XmlProtocolError(
            f"Missing or empty required <notes_{nonce}>...</notes_{nonce}> tag. "
            "Update the project map/notes (or write UNCHANGED if nothing changed)."
        )

    task_match = _find_first_tag(text, "executor_task", nonce)
    executor_task = task_match.inner.strip() if task_match else ""

    summary_match = _find_first_tag(text, "summary", nonce)
    if summary_match is None or not summary_match.inner.strip():
        raise XmlProtocolError(
            f"Missing or empty required <summary_{nonce}>...</summary_{nonce}> tag."
        )

    if status == "continue" and not executor_task:
        raise XmlProtocolError(
            f"When <status_{nonce}> is 'continue', <executor_task_{nonce}> must be non-empty."
        )

    return StepPlannerOutput(
        status=status,
        executor_task=executor_task,
        summary=summary_match.inner.strip(),
        todo_state=todo_state,
        notes=notes,
    )


def parse_executor_metadata(text: str, nonce: str = "") -> tuple[str, NotesUpdate | None]:
    """Extract clean plain-text completion report from Executor output."""
    if not text or not text.strip():
        return "", None

    cleaned = text
    if nonce:
        summary_match = _find_first_tag(cleaned, "summary", nonce)
        if summary_match is not None and summary_match.inner.strip():
            cleaned = summary_match.inner
        else:
            cleaned = _strip_tags(cleaned, ("notes", "summary"), nonce)

    cleaned = re.sub(r"</?tool_call>\s*$", "", cleaned.strip()).strip()
    return cleaned, None