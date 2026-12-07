"""File reading, writing, directory listing, and directory search tools returning JSON responses."""

from __future__ import annotations

import difflib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Optional

MAX_FILE_LINES = 2500
MAX_SEARCH_OCCURRENCES = 8
CONTEXT_LINES_BEFORE = 20
CONTEXT_LINES_AFTER = 20
DEFAULT_LIST_MAX_DEPTH = 2
EDIT_RESULT_CONTEXT_LINES = 5
MAX_EDIT_SNIPPET_LINES = 45
MAX_CLOSEST_MATCH_LINES = 25
MIN_CLOSEST_MATCH_RATIO = 0.45

IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".env",
        "dist",
        "build",
        "target",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        ".cache",
        ".idea",
    }
)
IGNORED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db", ".coverage"})
IGNORED_FILE_SUFFIXES = (".pyc", ".pyo")


def _json_error(message: str, **details: Any) -> str:
    """Serialize an error payload to a JSON string."""
    payload: dict[str, Any] = {"success": False, "error": message}
    payload.update(details)
    return json.dumps(payload, ensure_ascii=False)


def _is_ignored_dir(name: str) -> bool:
    """Return True if a directory is VCS, dependency, venv, or build noise."""
    return name in IGNORED_DIR_NAMES or name.endswith(".egg-info")


def _is_ignored_file(name: str) -> bool:
    """Return True if a file is OS metadata or compiled bytecode noise."""
    return name in IGNORED_FILE_NAMES or name.endswith(IGNORED_FILE_SUFFIXES)


def _is_binary_file(path: Path) -> bool:
    """Check whether a file appears to be binary by looking for null bytes."""
    with path.open("rb") as file_obj:
        sample = file_obj.read(8192)
    return b"\x00" in sample


def _existing_mode(path: Path) -> int | None:
    """Return the permission bits of an existing regular file, if any."""
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return stat.S_IMODE(info.st_mode)


def _default_file_mode() -> int:
    """Return the usual mode for a newly created file, taking the umask into account."""
    current_umask = os.umask(0)
    os.umask(current_umask)
    return 0o666 & ~current_umask


def _atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write content to path atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = _existing_mode(path)
    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding=encoding,
        dir=path.parent,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    try:
        temp_file.write(content)
        temp_file.flush()
        os.fsync(temp_file.fileno())
        temp_file.close()
        os.chmod(temp_path, existing_mode if existing_mode is not None else _default_file_mode())
        temp_path.replace(path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def _read_text_lines(path: Path) -> Optional[list[str]]:
    """Read UTF-8 text lines from a file, returning None if binary or unreadable."""
    try:
        if _is_binary_file(path):
            return None
        with path.open("r", encoding="utf-8") as file_obj:
            return [line.rstrip("\r\n") for line in file_obj]
    except (OSError, UnicodeDecodeError):
        return None


def _build_merged_snippets(
    lines: list[str],
    matched_line_numbers: list[int],
) -> list[dict[str, Any]]:
    """Create context windows around matched lines and merge overlapping ranges."""
    total_lines = len(lines)
    merged: list[dict[str, Any]] = []

    for line_no in matched_line_numbers:
        window_start = max(1, line_no - CONTEXT_LINES_BEFORE)
        window_end = min(total_lines, line_no + CONTEXT_LINES_AFTER)

        if not merged or window_start > merged[-1]["end_line"] + 1:
            merged.append(
                {
                    "start_line": window_start,
                    "end_line": window_end,
                    "matched_lines": [line_no],
                }
            )
        else:
            merged[-1]["end_line"] = max(merged[-1]["end_line"], window_end)
            merged[-1]["matched_lines"].append(line_no)

    for snippet in merged:
        start = snippet["start_line"]
        end = snippet["end_line"]
        selected_lines = lines[start - 1 : end]
        snippet["content"] = "\n".join(
            f"{idx}: {text}" for idx, text in enumerate(selected_lines, start=start)
        )

    return merged


def _format_numbered_window(lines: list[str], start_line: int, end_line: int) -> str:
    """Format 1-based inclusive slice [start_line..end_line] with line numbers."""
    selected = lines[start_line - 1 : end_line]
    return "\n".join(f"{idx}: {text}" for idx, text in enumerate(selected, start=start_line))


def _build_edit_snippet(
    lines: list[str],
    edited_start_line: int,
    edited_end_line: int,
) -> tuple[int, int, str]:
    """Build a bounded numbered snippet around the modified 1-based line interval."""
    total_lines = len(lines)
    if total_lines == 0:
        return 1, 0, ""

    clamped_start = max(1, min(edited_start_line, total_lines))
    clamped_end = max(clamped_start, min(edited_end_line, total_lines))
    window_start = max(1, clamped_start - EDIT_RESULT_CONTEXT_LINES)
    window_end = min(total_lines, clamped_end + EDIT_RESULT_CONTEXT_LINES)

    span_len = window_end - window_start + 1
    if span_len <= MAX_EDIT_SNIPPET_LINES:
        return window_start, window_end, _format_numbered_window(lines, window_start, window_end)

    head_count = MAX_EDIT_SNIPPET_LINES // 2
    tail_count = MAX_EDIT_SNIPPET_LINES - head_count
    head_end = window_start + head_count - 1
    tail_start = window_end - tail_count + 1
    omitted = tail_start - head_end - 1
    head_text = _format_numbered_window(lines, window_start, head_end)
    tail_text = _format_numbered_window(lines, tail_start, window_end)
    return (
        window_start,
        window_end,
        f"{head_text}\n... [omitted {omitted} edited line(s)] ...\n{tail_text}",
    )


def _find_closest_match_hint(current_content: str, target: str) -> str:
    """Locate the closest-matching line block in ``current_content`` when ``target`` misses."""
    content_lines = current_content.splitlines()
    target_lines = target.splitlines()
    if not content_lines or not target_lines:
        return ""

    window_len = min(len(target_lines), len(content_lines))
    target_stripped = [line.strip() for line in target_lines]
    non_empty_needles = {line for line in target_stripped if line}

    if len(content_lines) <= 600 or not non_empty_needles:
        candidate_starts = list(range(0, len(content_lines) - window_len + 1))
    else:
        seen_starts: set[int] = set()
        for idx, line in enumerate(content_lines):
            if line.strip() in non_empty_needles:
                low = max(0, idx - window_len + 1)
                high = min(len(content_lines) - window_len, idx)
                for s in range(low, high + 1):
                    seen_starts.add(s)
        candidate_starts = sorted(seen_starts)
        if not candidate_starts:
            return ""

    target_block = "\n".join(target_lines)
    best_ratio = 0.0
    best_start = 0

    for start in candidate_starts:
        window = content_lines[start : start + window_len]
        quick = difflib.SequenceMatcher(None, target_stripped, [w.strip() for w in window]).quick_ratio()
        if quick < best_ratio * 0.85:
            continue
        ratio = difflib.SequenceMatcher(None, target_block, "\n".join(window)).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_start = start

    if best_ratio < MIN_CLOSEST_MATCH_RATIO:
        return ""

    ctx_start = max(1, best_start + 1 - 2)
    ctx_end = min(len(content_lines), best_start + window_len + 2)
    if ctx_end - ctx_start + 1 > MAX_CLOSEST_MATCH_LINES:
        ctx_end = ctx_start + MAX_CLOSEST_MATCH_LINES - 1

    preview = _format_numbered_window(content_lines, ctx_start, ctx_end)
    return f" Closest section in file (L{ctx_start}-L{ctx_end}):\n{preview}"


def _find_match_lines(current_content: str, target: str) -> list[int]:
    """Return 1-based starting line numbers for all non-overlapping matches of ``target``."""
    lines: list[int] = []
    pos = 0
    step = max(1, len(target))
    while True:
        idx = current_content.find(target, pos)
        if idx == -1:
            break
        lines.append(current_content[:idx].count("\n") + 1)
        pos = idx + step
    return lines


def read_file(
    file_path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> str:
    """Read a text file or a specific 1-based inclusive line slice.

    Allows reading slices of up to 2500 lines from files of any size. Rejects
    requests whose returned slice would exceed 2500 lines.
    """
    path = Path(file_path)

    if not path.exists():
        return _json_error("File does not exist.", file_path=file_path)
    if not path.is_file():
        return _json_error("Path is not a regular file.", file_path=file_path)

    if start_line is not None and start_line < 1:
        return _json_error("start_line must be greater than or equal to 1.", file_path=file_path)
    if end_line is not None and end_line < 1:
        return _json_error("end_line must be greater than or equal to 1.", file_path=file_path)
    if start_line is not None and end_line is not None and start_line > end_line:
        return _json_error(
            "start_line cannot be greater than end_line.",
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
        )

    effective_start = 1 if start_line is None else start_line
    selected_lines: list[str] = []
    total_lines = 0

    try:
        if _is_binary_file(path):
            return _json_error("Binary files are not supported.", file_path=file_path)

        with path.open("r", encoding="utf-8") as file_obj:
            for line_no, raw_line in enumerate(file_obj, start=1):
                total_lines = line_no
                if line_no >= effective_start and (end_line is None or line_no <= end_line):
                    selected_lines.append(raw_line.rstrip("\r\n"))
                    if len(selected_lines) > MAX_FILE_LINES:
                        suggested_end = effective_start + MAX_FILE_LINES - 1
                        return _json_error(
                            f"Requested slice exceeds the maximum allowed limit of {MAX_FILE_LINES} lines. "
                            f"Use start_line={effective_start} and end_line={suggested_end} (or smaller chunks).",
                            file_path=file_path,
                            max_lines=MAX_FILE_LINES,
                        )
    except UnicodeDecodeError:
        return _json_error("File is not valid UTF-8 text.", file_path=file_path)
    except OSError as exc:
        return _json_error(f"Failed to read file: {exc}", file_path=file_path)

    if total_lines == 0:
        return json.dumps(
            {
                "file_path": str(path),
                "total_lines": 0,
                "content": "",
            },
            ensure_ascii=False,
        )

    if effective_start > total_lines:
        return _json_error(
            f"start_line ({effective_start}) exceeds total lines ({total_lines}).",
            file_path=file_path,
            total_lines=total_lines,
        )

    formatted_content = "\n".join(
        f"{idx}: {line}" for idx, line in enumerate(selected_lines, start=effective_start)
    )

    return json.dumps(
        {
            "file_path": str(path),
            "total_lines": total_lines,
            "content": formatted_content,
        },
        ensure_ascii=False,
    )


def list_directory(
    directory_path: str = ".",
    max_depth: Optional[int] = DEFAULT_LIST_MAX_DEPTH,
) -> str:
    """List directory contents up to max_depth.

    Skips VCS, cache, dependency, and virtualenv directories while keeping
    configuration dotfiles (such as ``.gitignore``, ``.ruff.toml``, ``.github/``)
    visible.
    """
    root = Path(directory_path)

    if not root.exists():
        return _json_error("Directory does not exist.", directory_path=directory_path)
    if not root.is_dir():
        return _json_error("Path is not a directory.", directory_path=directory_path)
    if max_depth is not None and max_depth < 0:
        return _json_error(
            "max_depth must be greater than or equal to 0.",
            directory_path=directory_path,
            max_depth=max_depth,
        )

    entries: list[dict[str, Any]] = []

    def _walk(current_dir: Path, rel_dir: Path, current_depth: int) -> None:
        try:
            children = list(current_dir.iterdir())
        except OSError:
            return

        visible_dirs: list[Path] = []
        visible_files: list[Path] = []

        for child in children:
            if child.is_symlink():
                continue
            name = child.name
            try:
                is_dir = child.is_dir()
            except OSError:
                continue

            if is_dir:
                if not _is_ignored_dir(name):
                    visible_dirs.append(child)
            else:
                if not _is_ignored_file(name):
                    visible_files.append(child)

        visible_dirs.sort(key=lambda p: p.name.lower())
        visible_files.sort(key=lambda p: p.name.lower())

        for dir_path in visible_dirs:
            rel_entry = (
                dir_path.name
                if rel_dir == Path(".")
                else (rel_dir / dir_path.name).as_posix()
            )
            can_descend = max_depth is None or current_depth < max_depth
            entry_data: dict[str, Any] = {
                "path": rel_entry,
                "type": "directory",
            }
            if not can_descend:
                entry_data["truncated"] = True
            entries.append(entry_data)

            if can_descend:
                _walk(
                    dir_path,
                    Path(dir_path.name) if rel_dir == Path(".") else rel_dir / dir_path.name,
                    current_depth + 1,
                )

        for file_path in visible_files:
            rel_entry = (
                file_path.name
                if rel_dir == Path(".")
                else (rel_dir / file_path.name).as_posix()
            )
            entries.append(
                {
                    "path": rel_entry,
                    "type": "file",
                }
            )

    _walk(root, Path("."), 0)

    return json.dumps(
        {
            "directory": str(root),
            "entries": entries,
        },
        ensure_ascii=False,
    )


def search_directory(
    pattern: str,
    directory_path: str = ".",
    max_depth: Optional[int] = None,
) -> str:
    """Search a directory for up to 8 regex matches in entry names and file contents."""
    root = Path(directory_path)

    if not root.exists():
        return _json_error("Directory does not exist.", directory_path=directory_path)
    if not root.is_dir():
        return _json_error("Path is not a directory.", directory_path=directory_path)
    if max_depth is not None and max_depth < 0:
        return _json_error(
            "max_depth must be greater than or equal to 0.",
            directory_path=directory_path,
            max_depth=max_depth,
        )

    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return _json_error(
            f"Invalid regular expression: {exc}",
            directory_path=directory_path,
            pattern=pattern,
        )

    results: list[dict[str, Any]] = []
    occurrences_count = 0
    limit_reached = False

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root)
        current_depth = 0 if rel_dir == Path(".") else len(rel_dir.parts)

        dirnames[:] = sorted(name for name in dirnames if not _is_ignored_dir(name))
        visible_files = sorted(name for name in filenames if not _is_ignored_file(name))

        for dir_name in dirnames:
            if regex.search(dir_name):
                if occurrences_count >= MAX_SEARCH_OCCURRENCES:
                    limit_reached = True
                    break
                rel_entry = dir_name if rel_dir == Path(".") else (rel_dir / dir_name).as_posix()
                results.append(
                    {
                        "type": "directory_name",
                        "path": rel_entry,
                    }
                )
                occurrences_count += 1

        if limit_reached:
            break

        for file_name in visible_files:
            rel_entry = file_name if rel_dir == Path(".") else (rel_dir / file_name).as_posix()

            if regex.search(file_name):
                if occurrences_count >= MAX_SEARCH_OCCURRENCES:
                    limit_reached = True
                    break
                results.append(
                    {
                        "type": "file_name",
                        "path": rel_entry,
                    }
                )
                occurrences_count += 1

            full_file_path = Path(dirpath) / file_name
            lines = _read_text_lines(full_file_path)
            if lines is None:
                continue

            matched_line_numbers: list[int] = []
            for line_no, line_text in enumerate(lines, start=1):
                if regex.search(line_text):
                    if occurrences_count >= MAX_SEARCH_OCCURRENCES:
                        limit_reached = True
                        break
                    matched_line_numbers.append(line_no)
                    occurrences_count += 1

            if matched_line_numbers:
                results.append(
                    {
                        "type": "file_content",
                        "path": rel_entry,
                        "snippets": _build_merged_snippets(lines, matched_line_numbers),
                    }
                )

            if limit_reached:
                break

        if limit_reached:
            break

        if max_depth is not None and current_depth >= max_depth:
            dirnames[:] = []

    payload: dict[str, Any] = {"results": results}
    if limit_reached:
        payload["limit_reached"] = True

    return json.dumps(payload, ensure_ascii=False)


def create_file(file_path: str, content: str = "") -> str:
    """Create a new file or completely overwrite an existing file."""
    path = Path(file_path)

    if path.exists() and not path.is_file():
        return _json_error("Target path exists and is not a regular file.", file_path=file_path)

    try:
        _atomic_write_text(path, content)
    except OSError as exc:
        return _json_error(f"Failed to write file: {exc}", file_path=file_path)

    return json.dumps(
        {
            "success": True,
            "file_path": str(path),
        },
        ensure_ascii=False,
    )


def edit_file(
    file_path: str,
    target: Optional[str] = None,
    replacement: str = "",
    append: bool = False,
) -> str:
    """Edit an existing file via unique search-and-replace or by appending content."""
    path = Path(file_path)

    if append:
        try:
            if path.exists():
                if not path.is_file():
                    return _json_error("Target path exists and is not a regular file.", file_path=file_path)
                with path.open("r", encoding="utf-8") as f:
                    current_content = f.read()
            else:
                current_content = ""

            old_total_lines = len(current_content.splitlines())
            if current_content and not current_content.endswith(("\n", "\r")):
                edited_start_line = max(1, old_total_lines)
            else:
                edited_start_line = old_total_lines + 1

            new_content = current_content + replacement
            _atomic_write_text(path, new_content)
            new_lines = new_content.splitlines()
            total_lines = len(new_lines)
            win_start, win_end, snippet = _build_edit_snippet(
                new_lines,
                edited_start_line,
                total_lines,
            )
            return json.dumps(
                {
                    "success": True,
                    "file_path": str(path),
                    "start_line": win_start,
                    "end_line": win_end,
                    "edited_start_line": edited_start_line,
                    "edited_end_line": max(edited_start_line, total_lines),
                    "old_total_lines": old_total_lines,
                    "total_lines": total_lines,
                    "snippet": snippet,
                },
                ensure_ascii=False,
            )
        except OSError as exc:
            return _json_error(f"Failed to append to file: {exc}", file_path=file_path)

    if not target:
        return _json_error(
            "Specify 'target' to replace a block of code, or set 'append=True' to append to the file.",
            file_path=file_path,
        )

    if not path.exists():
        return _json_error("File does not exist.", file_path=file_path)
    if not path.is_file():
        return _json_error("Target path is not a regular file.", file_path=file_path)

    if _is_binary_file(path):
        return _json_error("Binary files are not supported for editing.", file_path=file_path)

    try:
        with path.open("r", encoding="utf-8") as f:
            current_content = f.read()
    except UnicodeDecodeError:
        return _json_error("File is not valid UTF-8 text.", file_path=file_path)
    except OSError as exc:
        return _json_error(f"Failed to read file: {exc}", file_path=file_path)

    occurrences = current_content.count(target)

    if occurrences == 0:
        norm_content = current_content.replace("\r\n", "\n")
        norm_target = target.replace("\r\n", "\n")
        norm_replacement = replacement.replace("\r\n", "\n")
        norm_occurrences = norm_content.count(norm_target)
        if norm_occurrences > 0:
            occurrences = norm_occurrences
            current_content = norm_content
            target = norm_target
            replacement = norm_replacement

    if occurrences == 0:
        if not current_content:
            return _json_error(
                "Target string was not found because the file is empty.",
                file_path=file_path,
            )
        hint = _find_closest_match_hint(current_content, target)
        return _json_error(
            "Target string was not found in the file. Ensure indentation and exact characters match."
            + hint,
            file_path=file_path,
        )

    if occurrences > 1:
        match_lines = _find_match_lines(current_content, target)
        lines_desc = ", ".join(str(line) for line in match_lines)
        return _json_error(
            f"Target string was found {occurrences} times in the file (at lines {lines_desc}). "
            "Provide more surrounding context lines to make the match unique.",
            file_path=file_path,
            match_lines=match_lines,
        )

    old_total_lines = len(current_content.splitlines())
    match_offset = current_content.find(target)
    edited_start_line = current_content[:match_offset].count("\n") + 1
    new_content = (
        current_content[:match_offset]
        + replacement
        + current_content[match_offset + len(target) :]
    )

    try:
        _atomic_write_text(path, new_content)
    except OSError as exc:
        return _json_error(f"Failed to write file: {exc}", file_path=file_path)

    new_lines = new_content.splitlines()
    total_lines = len(new_lines)
    rep_lines = max(1, len(replacement.splitlines()))
    edited_end_line = edited_start_line + rep_lines - 1
    win_start, win_end, snippet = _build_edit_snippet(
        new_lines,
        edited_start_line,
        edited_end_line,
    )

    return json.dumps(
        {
            "success": True,
            "file_path": str(path),
            "start_line": win_start,
            "end_line": win_end,
            "edited_start_line": edited_start_line,
            "edited_end_line": edited_end_line,
            "old_total_lines": old_total_lines,
            "total_lines": total_lines,
            "snippet": snippet,
        },
        ensure_ascii=False,
    )