"""Managed cache of line-numbered file slices with interval merging and disk sync."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from runtime.tokenizer import count_tokens

_NUMBERED_LINE_RE = re.compile(r"^(\d+): (.*)$")
_SMALL_FILE_FULL_READ_LINES = 2_500
_LARGE_FILE_DEFAULT_READ_LINES = 1_200
_EDIT_CONTEXT_PADDING = 40


@dataclass(slots=True)
class LineSlice:
    """Inclusive 1-based line interval with cached line contents."""

    start_line: int
    end_line: int
    lines: list[str]

    def clone(self) -> LineSlice:
        return LineSlice(
            start_line=self.start_line,
            end_line=self.end_line,
            lines=list(self.lines),
        )


@dataclass(slots=True)
class FileReadEntry:
    """All cached slices and access metadata for one file path."""

    file_path: str
    total_lines: int
    slices: list[LineSlice] = field(default_factory=list)
    last_accessed_seq: int = 0
    modified_in_step: bool = False

    def clone(self) -> FileReadEntry:
        return FileReadEntry(
            file_path=self.file_path,
            total_lines=self.total_lines,
            slices=[s.clone() for s in self.slices],
            last_accessed_seq=self.last_accessed_seq,
            modified_in_step=self.modified_in_step,
        )

    @property
    def is_full_file(self) -> bool:
        if self.total_lines == 0:
            return True
        if len(self.slices) != 1:
            return False
        only = self.slices[0]
        return only.start_line == 1 and only.end_line >= self.total_lines


def _normalize_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def _merge_slices(slices: list[LineSlice]) -> list[LineSlice]:
    """Merge overlapping or directly adjacent 1-based line slices."""
    if not slices:
        return []
    ordered = sorted(slices, key=lambda s: (s.start_line, s.end_line))
    merged: list[LineSlice] = [ordered[0].clone()]

    for nxt in ordered[1:]:
        cur = merged[-1]
        if nxt.start_line <= cur.end_line + 1:
            if nxt.end_line > cur.end_line:
                overlap = cur.end_line - nxt.start_line + 1
                cur.lines.extend(nxt.lines[overlap:])
                cur.end_line = nxt.end_line
        else:
            merged.append(nxt.clone())
    return merged


def _read_disk_lines(path: Path) -> list[str] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            if b"\x00" in f.read(8192):
                return None
        with path.open("r", encoding="utf-8") as f:
            return [line.rstrip("\r\n") for line in f]
    except (OSError, UnicodeDecodeError):
        return None


def _parse_numbered_content(content: str) -> tuple[int, int, list[str]] | None:
    if not content:
        return None
    line_nos: list[int] = []
    texts: list[str] = []
    for raw_line in content.splitlines():
        match = _NUMBERED_LINE_RE.match(raw_line)
        if match is None:
            return None
        line_nos.append(int(match.group(1)))
        texts.append(match.group(2))
    if not line_nos:
        return None
    return line_nos[0], line_nos[-1], texts


def _locate_snippet_line_span(disk_lines: list[str], snippet: str) -> tuple[int, int] | None:
    """Find 1-based inclusive line span matching ``snippet`` inside ``disk_lines``."""
    snippet_lines = snippet.splitlines()
    if not snippet_lines or not disk_lines:
        return None

    first_needle = snippet_lines[0]
    needle_len = len(snippet_lines)
    for idx in range(0, len(disk_lines) - needle_len + 1):
        if disk_lines[idx] == first_needle and disk_lines[idx : idx + needle_len] == snippet_lines:
            return idx + 1, idx + needle_len

    stripped_needle = [line.strip() for line in snippet_lines]
    for idx in range(0, len(disk_lines) - needle_len + 1):
        if [line.strip() for line in disk_lines[idx : idx + needle_len]] == stripped_needle:
            return idx + 1, idx + needle_len
    return None


def _render_entry(entry: FileReadEntry, display_root: Path | None = None) -> str:
    display_path = entry.file_path
    if display_root is not None:
        try:
            display_path = Path(entry.file_path).relative_to(display_root).as_posix()
        except ValueError:
            display_path = entry.file_path

    if entry.total_lines == 0:
        return f"### {display_path} (empty file, 0 lines)"

    parts: list[str] = []
    for sl in entry.slices:
        if sl.start_line == 1 and sl.end_line >= entry.total_lines:
            header = f"### {display_path} (full file, {entry.total_lines} lines)"
        else:
            header = f"### {display_path} (L{sl.start_line}-L{sl.end_line} of {entry.total_lines})"
        numbered = "\n".join(
            f"{line_no}: {text}"
            for line_no, text in enumerate(sl.lines, start=sl.start_line)
        )
        parts.append(f"{header}\n{numbered}")
    return "\n\n".join(parts)


class ReadFilesStore:
    """In-memory store of active line-numbered file slices."""

    def __init__(self, workspace_root: str | Path | None = None) -> None:
        self.workspace_root = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else None
        )
        self._entries: dict[str, FileReadEntry] = {}
        self._access_seq: int = 0

    def _next_seq(self) -> int:
        self._access_seq += 1
        return self._access_seq

    def clone(self) -> ReadFilesStore:
        copied = ReadFilesStore(self.workspace_root)
        copied._access_seq = self._access_seq
        copied._entries = {k: v.clone() for k, v in self._entries.items()}
        return copied

    def clear_step_flags(self) -> None:
        """Reset per-step modification markers at the start of a new step."""
        for entry in self._entries.values():
            entry.modified_in_step = False

    def full_file_paths(self) -> set[str]:
        """Return resolved paths currently loaded in full (excluded from Symbol Tables)."""
        return {path for path, entry in self._entries.items() if entry.is_full_file}

    def tracked_paths(self) -> list[str]:
        return list(self._entries.keys())

    def get_entry(self, file_path: str | Path) -> FileReadEntry | None:
        return self._entries.get(_normalize_path(file_path))

    def evict_path(self, file_path: str | Path) -> None:
        self._entries.pop(_normalize_path(file_path), None)

    def add_slice(
        self,
        file_path: str | Path,
        start_line: int,
        end_line: int,
        lines: list[str],
        total_lines: int,
        *,
        modified_in_step: bool = False,
    ) -> None:
        norm_path = _normalize_path(file_path)
        seq = self._next_seq()
        existing = self._entries.get(norm_path)
        if existing is None:
            entry = FileReadEntry(
                file_path=norm_path,
                total_lines=total_lines,
                slices=[],
                last_accessed_seq=seq,
                modified_in_step=modified_in_step,
            )
            self._entries[norm_path] = entry
        else:
            entry = existing
            entry.total_lines = total_lines
            entry.last_accessed_seq = seq
            if modified_in_step:
                entry.modified_in_step = True

        if total_lines > 0 and lines:
            new_slice = LineSlice(
                start_line=start_line,
                end_line=end_line,
                lines=list(lines),
            )
            entry.slices = _merge_slices([*entry.slices, new_slice])
        else:
            entry.slices = []

    def ingest_read_file_payload(self, payload: dict[str, object]) -> bool:
        """Ingest a successful ``read_file`` JSON payload into the store."""
        raw_path = payload.get("file_path")
        raw_total = payload.get("total_lines")
        raw_content = payload.get("content")
        if not isinstance(raw_path, str) or not isinstance(raw_total, int):
            return False

        if raw_total == 0:
            self.add_slice(raw_path, 1, 0, [], total_lines=0)
            return True

        if not isinstance(raw_content, str):
            return False
        parsed = _parse_numbered_content(raw_content)
        if parsed is None:
            return False
        start_line, end_line, lines = parsed
        self.add_slice(raw_path, start_line, end_line, lines, total_lines=raw_total)
        return True

    def ingest_symbol_code_payload(self, payload: dict[str, object]) -> bool:
        """Ingest a ``get_symbol_code`` JSON payload by resolving exact disk line spans."""
        raw_path = payload.get("file_path")
        raw_content = payload.get("content")
        if not isinstance(raw_path, str) or not isinstance(raw_content, str):
            return False

        path = Path(raw_path).expanduser().resolve()
        disk_lines = _read_disk_lines(path)
        if disk_lines is None:
            return False

        total_lines = len(disk_lines)
        matched_any = False

        raw_spans = payload.get("spans")
        if isinstance(raw_spans, list):
            for sp in raw_spans:
                if not isinstance(sp, dict):
                    continue
                s = sp.get("start_line")
                e = sp.get("end_line")
                if isinstance(s, int) and isinstance(e, int) and 1 <= s <= e <= total_lines:
                    self.add_slice(
                        path,
                        s,
                        e,
                        disk_lines[s - 1 : e],
                        total_lines=total_lines,
                    )
                    matched_any = True
            if matched_any:
                return True

        chunks = re.split(r"^--- Match \d+/\d+: .*? ---\n", raw_content, flags=re.MULTILINE)
        for chunk in chunks:
            cleaned = chunk.strip("\n")
            if not cleaned:
                continue
            span = _locate_snippet_line_span(disk_lines, cleaned)
            if span is not None:
                start_line, end_line = span
                self.add_slice(
                    path,
                    start_line,
                    end_line,
                    disk_lines[start_line - 1 : end_line],
                    total_lines=total_lines,
                )
                matched_any = True

        if not matched_any and total_lines <= _SMALL_FILE_FULL_READ_LINES:
            self.add_slice(path, 1, total_lines, disk_lines, total_lines=total_lines)
            matched_any = True
        return matched_any

    def sync_after_write(
        self,
        file_path: str | Path,
        *,
        edited_snippet: str | None = None,
        full_overwrite: bool = False,
        edited_start_line: int | None = None,
        edited_end_line: int | None = None,
        old_total_lines: int | None = None,
    ) -> None:
        """Enforce disk-sync invariant immediately after ``create_file`` or ``edit_file``."""
        path = Path(file_path).expanduser().resolve()
        norm_path = str(path)
        disk_lines = _read_disk_lines(path)
        if disk_lines is None:
            self._entries.pop(norm_path, None)
            return

        total_lines = len(disk_lines)
        existing = self._entries.get(norm_path)
        seq = self._next_seq()

        if total_lines == 0:
            self._entries[norm_path] = FileReadEntry(
                file_path=norm_path,
                total_lines=0,
                slices=[],
                last_accessed_seq=seq,
                modified_in_step=True,
            )
            return

        if total_lines <= _SMALL_FILE_FULL_READ_LINES:
            self._entries[norm_path] = FileReadEntry(
                file_path=norm_path,
                total_lines=total_lines,
                slices=[LineSlice(start_line=1, end_line=total_lines, lines=list(disk_lines))],
                last_accessed_seq=seq,
                modified_in_step=True,
            )
            return

        refreshed_slices: list[LineSlice] = []
        if existing is not None and not full_overwrite:
            if edited_start_line is not None and old_total_lines is not None:
                delta = total_lines - old_total_lines
                new_end = edited_end_line if edited_end_line is not None else edited_start_line
                old_edited_end = max(edited_start_line, new_end - delta)

                for sl in existing.slices:
                    if sl.end_line < edited_start_line:
                        s = max(1, min(sl.start_line, total_lines))
                        e = max(s, min(sl.end_line, total_lines))
                        refreshed_slices.append(
                            LineSlice(start_line=s, end_line=e, lines=list(disk_lines[s - 1 : e]))
                        )
                    elif sl.start_line > old_edited_end:
                        shifted_s = sl.start_line + delta
                        shifted_e = sl.end_line + delta
                        if shifted_s <= total_lines and shifted_e >= 1:
                            s = max(1, shifted_s)
                            e = min(total_lines, shifted_e)
                            if s <= e:
                                refreshed_slices.append(
                                    LineSlice(
                                        start_line=s,
                                        end_line=e,
                                        lines=list(disk_lines[s - 1 : e]),
                                    )
                                )
            elif existing.total_lines == total_lines:
                for sl in existing.slices:
                    s = max(1, min(sl.start_line, total_lines))
                    e = max(s, min(sl.end_line, total_lines))
                    refreshed_slices.append(
                        LineSlice(start_line=s, end_line=e, lines=list(disk_lines[s - 1 : e]))
                    )

        if edited_start_line is not None:
            end_anchor = edited_end_line if edited_end_line is not None else edited_start_line
            s = max(1, edited_start_line - _EDIT_CONTEXT_PADDING)
            e = min(total_lines, max(edited_start_line, end_anchor) + _EDIT_CONTEXT_PADDING)
            refreshed_slices.append(
                LineSlice(start_line=s, end_line=e, lines=list(disk_lines[s - 1 : e]))
            )
        elif edited_snippet:
            span = _locate_snippet_line_span(disk_lines, edited_snippet)
            if span is not None:
                s = max(1, span[0] - _EDIT_CONTEXT_PADDING)
                e = min(total_lines, span[1] + _EDIT_CONTEXT_PADDING)
                refreshed_slices.append(
                    LineSlice(start_line=s, end_line=e, lines=list(disk_lines[s - 1 : e]))
                )

        if not refreshed_slices:
            end_default = min(total_lines, _LARGE_FILE_DEFAULT_READ_LINES)
            refreshed_slices.append(
                LineSlice(start_line=1, end_line=end_default, lines=list(disk_lines[:end_default]))
            )

        self._entries[norm_path] = FileReadEntry(
            file_path=norm_path,
            total_lines=total_lines,
            slices=_merge_slices(refreshed_slices),
            last_accessed_seq=seq,
            modified_in_step=True,
        )

    def reconcile_against_disk(self) -> None:
        """Refresh all cached slices from disk and evict files that were deleted."""
        for norm_path in list(self._entries.keys()):
            path = Path(norm_path)
            disk_lines = _read_disk_lines(path)
            if disk_lines is None:
                del self._entries[norm_path]
                continue

            entry = self._entries[norm_path]
            total_lines = len(disk_lines)
            entry.total_lines = total_lines

            if total_lines == 0:
                entry.slices = []
                continue

            if total_lines <= _SMALL_FILE_FULL_READ_LINES and entry.is_full_file:
                entry.slices = [
                    LineSlice(start_line=1, end_line=total_lines, lines=list(disk_lines))
                ]
                continue

            updated: list[LineSlice] = []
            for sl in entry.slices:
                if sl.start_line > total_lines:
                    s = max(1, total_lines - _EDIT_CONTEXT_PADDING)
                    e = total_lines
                else:
                    s = max(1, sl.start_line)
                    e = min(total_lines, sl.end_line)
                updated.append(
                    LineSlice(start_line=s, end_line=e, lines=list(disk_lines[s - 1 : e]))
                )
            entry.slices = _merge_slices(updated)

    def _prioritized_eviction_keys(self, active_error_paths: set[str]) -> list[str]:
        """Order entries from first-to-evict to last-to-evict."""
        return sorted(
            self._entries.keys(),
            key=lambda p: (
                self._entries[p].modified_in_step,
                p in active_error_paths,
                self._entries[p].last_accessed_seq,
            ),
        )

    def evict_to_budget(
        self,
        max_tokens: int,
        *,
        active_error_paths: set[str] | None = None,
    ) -> None:
        """Persistently evict lowest-priority entries while keeping at least the highest-priority entry."""
        error_paths = {_normalize_path(p) for p in (active_error_paths or set())}
        while len(self._entries) > 1:
            rendered = self._render_entries(list(self._entries.values()))
            if count_tokens(rendered) <= max_tokens:
                return
            victim = self._prioritized_eviction_keys(error_paths)[0]
            del self._entries[victim]

    def render(
        self,
        max_tokens: int,
        *,
        active_error_paths: set[str] | None = None,
    ) -> tuple[str, int]:
        """Render a non-destructive view of ``Read Files`` strictly within ``max_tokens``."""
        if not self._entries or max_tokens <= 0:
            return "", 0

        error_paths = {_normalize_path(p) for p in (active_error_paths or set())}
        eviction_order = self._prioritized_eviction_keys(error_paths)
        kept = set(self._entries.keys())

        for victim in eviction_order:
            ordered_entries = [
                entry
                for path, entry in sorted(
                    self._entries.items(),
                    key=lambda item: item[1].last_accessed_seq,
                )
                if path in kept
            ]
            rendered = self._render_entries(ordered_entries)
            tokens = count_tokens(rendered)
            if tokens <= max_tokens:
                return rendered, tokens
            if len(kept) > 1:
                kept.remove(victim)
            else:
                truncated = _truncate_to_token_budget(rendered, max_tokens)
                return truncated, count_tokens(truncated)

        return "", 0

    def _render_entries(self, entries: list[FileReadEntry]) -> str:
        return "\n\n".join(
            _render_entry(entry, display_root=self.workspace_root)
            for entry in entries
        )


def _truncate_to_token_budget(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    marker = "\n... [truncated to fit Read Files token budget]"
    lines = text.splitlines()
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

    low_c, high_c = 0, len(text)
    best_c = ""
    while low_c <= high_c:
        mid_c = (low_c + high_c) // 2
        candidate = text[:mid_c]
        if count_tokens(candidate) <= max_tokens:
            best_c = candidate
            low_c = mid_c + 1
        else:
            high_c = mid_c - 1
    return best_c