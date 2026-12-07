"""Per-iteration Tool Results store with automatic collapsing, command hints, and token limits."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import sys

from runtime.tokenizer import count_tokens
from tools.dispatcher import ToolExecutionResult

DEFAULT_MAX_TOOL_RESULTS_TOKENS = 3_500
_PATH_TOKEN_RE = re.compile(
    r"([A-Za-z0-9_./-]+\.(?:py|pyi|js|mjs|cjs|jsx|ts|mts|cts|tsx|c|cc|cpp|cxx|h|hh|hpp|hxx|java|rs|css|html|htm))"
)
_VENV_NAMES = (".venv", "venv", ".env")


@dataclass(slots=True)
class ToolResultItem:
    """Single formatted tool result or diagnostic message."""

    tool_name: str
    full_text: str
    collapsed_text: str | None = None
    is_error: bool = False
    iteration_added: int = 0
    collapsed: bool = False

    def clone(self) -> ToolResultItem:
        return ToolResultItem(
            tool_name=self.tool_name,
            full_text=self.full_text,
            collapsed_text=self.collapsed_text,
            is_error=self.is_error,
            iteration_added=self.iteration_added,
            collapsed=self.collapsed,
        )

    @property
    def active_text(self) -> str:
        if self.collapsed and self.collapsed_text is not None:
            return self.collapsed_text
        return self.full_text


def _display_path(raw_path: str, workspace_root: Path | None) -> str:
    if workspace_root is None:
        return raw_path
    try:
        return Path(raw_path).resolve().relative_to(workspace_root).as_posix()
    except ValueError:
        return raw_path


def _find_workspace_venv(workspace_root: Path | None) -> Path | None:
    if workspace_root is None:
        return None
    for name in _VENV_NAMES:
        candidate = workspace_root / name
        if (candidate / "bin" / "python").is_file() or (candidate / "Scripts" / "python.exe").is_file():
            return candidate
    return None


def _system_path_without_agent_venv() -> str:
    raw_path = os.environ.get("PATH", "")
    if sys.prefix == sys.base_prefix or not raw_path:
        return raw_path
    bin_dirname = "Scripts" if os.name == "nt" else "bin"
    agent_raw = Path(sys.prefix)
    agent_resolved = agent_raw.resolve()
    excluded = {
        os.path.normpath(str(agent_raw / bin_dirname)),
        os.path.normpath(str(agent_resolved / bin_dirname)),
        os.path.normpath(str(Path(sys.executable).parent)),
    }
    return os.pathsep.join(
        entry
        for entry in raw_path.split(os.pathsep)
        if entry and os.path.normpath(entry) not in excluded
    )


def _command_failure_hint(
    *,
    command: str,
    combined_output: str,
    workspace_root: Path | None,
) -> str:
    """Provide a factual environment hint on common Python/package setup failures."""
    lower = combined_output.lower()
    venv_dir = _find_workspace_venv(workspace_root)
    clean_path = _system_path_without_agent_venv()
    has_uv = shutil.which("uv", path=clean_path) is not None
    has_python3 = shutil.which("python3", path=clean_path) is not None

    if "pip: command not found" in lower or "no module named pip" in lower:
        if has_uv:
            if venv_dir is not None:
                return (
                    f"[Hint] 'pip' is unavailable, but 'uv' is installed. "
                    f"Use 'uv pip install <package>' to install into '{venv_dir.name}/'."
                )
            return (
                "[Hint] 'pip' is unavailable and no workspace virtualenv exists. "
                "Create one with 'uv venv' and install packages with 'uv pip install <package>'."
            )
        if venv_dir is not None:
            return (
                f"[Hint] 'pip' is missing inside '{venv_dir.name}/'. "
                f"Try '{venv_dir.name}/bin/python -m ensurepip' or use standard library modules."
            )
        return "[Hint] 'pip' is unavailable and no workspace virtualenv exists."

    if "modulenotfounderror: no module named" in lower or "importerror: no module named" in lower:
        if venv_dir is not None:
            if venv_dir.name not in command:
                return (
                    f"[Hint] A workspace virtualenv exists at '{venv_dir.name}/'. "
                    f"Run with '{venv_dir.name}/bin/python ...' or install the missing dependency into '{venv_dir.name}/'."
                )
            install_cmd = "uv pip install <package>" if has_uv else f"{venv_dir.name}/bin/pip install <package>"
            return f"[Hint] Package is not installed in '{venv_dir.name}/'. Install it via '{install_cmd}'."
        if has_uv:
            return (
                "[Hint] No workspace virtualenv exists, so third-party packages are not installed. "
                "Either use Python standard library modules or create '.venv' first ('uv venv && uv pip install <package>')."
            )
        if has_python3:
            return (
                "[Hint] No workspace virtualenv exists, so third-party packages are not installed. "
                "Either use Python standard library modules or create '.venv' ('python3 -m venv .venv')."
            )

    if "python: command not found" in lower:
        if venv_dir is not None:
            return f"[Hint] 'python' is not on PATH. Use '{venv_dir.name}/bin/python' or 'python3'."
        if has_python3:
            return "[Hint] 'python' is not on PATH; use 'python3'."

    return ""


def _format_list_directory_result(
    result: ToolExecutionResult,
    workspace_root: Path | None,
) -> tuple[str, str]:
    disp = _display_path(str(result.arguments.get("directory_path", ".")), workspace_root)
    if not result.success:
        err = result.payload.get("error", "List failed.")
        text = f"list_directory({disp}) -> ERROR: {err}"
        return text, text

    entries = result.payload.get("entries", [])
    if not isinstance(entries, list):
        entries = []
    collapsed = f"list_directory({disp}) -> {len(entries)} item(s)"
    preview_lines = [
        f"{item.get('path', '')}{'/' if item.get('type') == 'directory' else ''}"
        for item in entries[:60]
        if isinstance(item, dict)
    ]
    if len(entries) > 60:
        preview_lines.append(f"... (+{len(entries) - 60} more)")
    full = collapsed + ("\n" + "\n".join(preview_lines) if preview_lines else "")
    return full, collapsed


def _format_search_result(
    result: ToolExecutionResult,
) -> tuple[str, str]:
    pattern = str(result.arguments.get("pattern", ""))
    if not result.success:
        err = result.payload.get("error", "Search failed.")
        text = f"search_directory({pattern!r}) -> ERROR: {err}"
        return text, text

    hits = result.payload.get("results", [])
    if not isinstance(hits, list) or not hits:
        text = f"search_directory({pattern!r}) -> 0 matches"
        return text, text

    paths: list[str] = []
    seen: set[str] = set()
    snippet_blocks: list[str] = []

    for item in hits:
        if not isinstance(item, dict):
            continue
        p = str(item.get("path", ""))
        if p and p not in seen:
            seen.add(p)
            paths.append(p)
        hit_type = item.get("type")
        if hit_type == "file_content":
            snippets = item.get("snippets", [])
            for snip in snippets:
                if isinstance(snip, dict):
                    s_line = snip.get("start_line")
                    e_line = snip.get("end_line")
                    content = str(snip.get("content", ""))
                    snippet_blocks.append(f"[{p} L{s_line}-L{e_line}]\n{content}")
        else:
            snippet_blocks.append(f"[{hit_type}] {p}")

    collapsed = f"search_directory({pattern!r}) -> {len(hits)} match(es) in [{', '.join(paths)}]"
    if result.payload.get("limit_reached"):
        collapsed += " (limit reached)"

    full = collapsed + ("\n" + "\n\n".join(snippet_blocks) if snippet_blocks else "")
    return full, collapsed


def _format_command_result(
    result: ToolExecutionResult,
    *,
    distilled_output: str | None = None,
    workspace_root: Path | None = None,
) -> str:
    command = str(result.arguments.get("command", ""))
    exit_code = result.payload.get("exit_code")
    if result.payload.get("cancelled"):
        header = f"execute_command({command!r}) -> CANCELLED"
    else:
        header = f"execute_command({command!r}) -> exit_code={exit_code}"
    if result.payload.get("error"):
        header += f" ({result.payload['error']})"

    if distilled_output is not None:
        body = distilled_output.strip()
        parts = [header, body] if body else [header]
    else:
        stdout = str(result.payload.get("stdout", "")).strip()
        stderr = str(result.payload.get("stderr", "")).strip()
        parts = [header]
        if stdout:
            parts.append(f"[stdout]\n{stdout}")
        if stderr:
            parts.append(f"[stderr]\n{stderr}")

    if not result.success and not result.payload.get("cancelled"):
        raw_combined = "\n".join(
            [
                str(result.payload.get("error", "")),
                str(result.payload.get("stdout", "")),
                str(result.payload.get("stderr", "")),
                distilled_output or "",
            ]
        )
        hint = _command_failure_hint(
            command=command,
            combined_output=raw_combined,
            workspace_root=workspace_root,
        )
        if hint:
            parts.append(hint)

    return "\n".join(parts)


def _format_background_result(result: ToolExecutionResult) -> tuple[str, str | None]:
    name = result.tool_name
    p = result.payload
    if name == "start_background_process":
        cmd = str(result.arguments.get("command", ""))
        if not result.success:
            err = p.get("error", "Failed to start background process.")
            out = str(p.get("output", "")).strip()
            text = f"start_background_process({cmd!r}) -> ERROR: {err}"
            if out:
                text += f"\n{out}"
            return text, None
        pid = p.get("process_id", "?")
        running = p.get("running", False)
        collapsed = f"start_background_process({cmd!r}) -> {pid} (running={running})"
        out = str(p.get("output", "")).strip()
        full = f"{collapsed}\n{out}" if out else collapsed
        return full, collapsed

    if name == "read_background_process":
        pid = str(result.arguments.get("process_id", ""))
        if not result.success:
            text = f"read_background_process({pid!r}) -> ERROR: {p.get('error', 'Failed.')}"
            return text, None
        running = p.get("running", False)
        collapsed = f"read_background_process({pid!r}) -> running={running}"
        body = str(p.get("new_output") or p.get("tail_output") or "").strip()
        full = f"{collapsed}\n{body}" if body else collapsed
        return full, collapsed

    if name == "stop_background_process":
        pid = result.arguments.get("process_id") or "all"
        if not result.success:
            text = f"stop_background_process({pid!r}) -> ERROR: {p.get('error', 'Failed.')}"
            return text, None
        text = f"stop_background_process({pid!r}) -> stopped"
        return text, text

    return f"{name} -> {result.raw_json}", None


def _format_web_search_result(result: ToolExecutionResult) -> str:
    query = str(result.arguments.get("query", ""))
    if not result.success:
        return f"web_search({query!r}) -> ERROR: {result.payload.get('error', 'Search failed.')}"

    backend = result.payload.get("backend", "web")
    summary = str(result.payload.get("summary", "")).strip()
    sources = result.payload.get("sources", [])
    lines = [f"web_search({query!r}) [{backend}]"]
    if summary:
        lines.append(summary)
    if isinstance(sources, list) and sources:
        src_lines = []
        for s in sources[:5]:
            if isinstance(s, dict):
                title = str(s.get("title", "")).strip()
                url = str(s.get("url", "")).strip()
                snippet = str(s.get("snippet", "")).strip()
                line = f"- {title}: {url}"
                if snippet and not summary:
                    line += f" — {snippet}"
                src_lines.append(line)
        if src_lines:
            lines.append("Sources:\n" + "\n".join(src_lines))
    return "\n".join(lines)


def _truncate_tail_to_tokens(text: str, max_tokens: int) -> str:
    """Preserve header line and the trailing tail (errors/tracebacks/hints) within max_tokens."""
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    lines = text.splitlines()
    marker = "... [earlier output truncated to fit Tool Results budget] ..."
    header = lines[0] if lines else ""
    header_toks = count_tokens(header) if header else 0
    keep_header = bool(header and len(lines) > 1 and header_toks <= max(32, max_tokens // 4))

    body_lines = lines[1:] if keep_header else lines
    kept_tail: list[str] = []
    prefix = f"{header}\n{marker}" if keep_header else marker

    for line in reversed(body_lines):
        candidate_lines = [prefix, line, *kept_tail] if kept_tail else [prefix, line]
        candidate = "\n".join(candidate_lines)
        if count_tokens(candidate) <= max_tokens:
            kept_tail.insert(0, line)
        else:
            break

    if kept_tail:
        return "\n".join([prefix, *kept_tail])

    # Single huge line fallback: preserve the trailing characters.
    marker_short = "... [truncated] ...\n"
    budget_for_slice = max(1, max_tokens - count_tokens(marker_short))
    low_c, high_c = 0, len(text)
    best_c = ""
    while low_c <= high_c:
        mid_c = (low_c + high_c) // 2
        candidate = text[-mid_c:] if mid_c > 0 else ""
        if count_tokens(candidate) <= budget_for_slice:
            best_c = candidate
            low_c = mid_c + 1
        else:
            high_c = mid_c - 1
    return (marker_short + best_c).strip() if best_c else ""


class ToolResultsStore:
    """Stores recent tool outputs with per-tool collapsing rules."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        max_items: int = 24,
    ) -> None:
        self.workspace_root = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else None
        )
        self.max_items = max_items
        self._iteration: int = 0
        self._items: list[ToolResultItem] = []

    def clone(self) -> ToolResultsStore:
        copied = ToolResultsStore(self.workspace_root, max_items=self.max_items)
        copied._iteration = self._iteration
        copied._items = [item.clone() for item in self._items]
        return copied

    def clear(self) -> None:
        self._items.clear()

    def advance_iteration(self) -> None:
        """Collapse search snippets, directory listings, and edit diffs from prior steps."""
        self._iteration += 1
        for item in self._items:
            if item.collapsed_text is not None and item.iteration_added < self._iteration:
                item.collapsed = True

    def record_raw(
        self,
        tool_name: str,
        text: str,
        *,
        is_error: bool = False,
    ) -> None:
        """Append a pre-formatted diagnostic or validation error block."""
        cleaned = text.strip()
        if not cleaned:
            return
        self._append_item(
            ToolResultItem(
                tool_name=tool_name,
                full_text=cleaned,
                is_error=is_error,
                iteration_added=self._iteration,
            )
        )

    def record_execution(
        self,
        result: ToolExecutionResult,
        *,
        distilled_command_output: str | None = None,
    ) -> None:
        """Format and record a ``ToolExecutionResult``."""
        name = result.tool_name
        is_error = not result.success

        if name == "read_file":
            disp = _display_path(str(result.arguments.get("file_path", "")), self.workspace_root)
            if not result.success:
                text = f"read_file({disp}) -> ERROR: {result.payload.get('error', 'Read failed.')}"
            else:
                start = result.arguments.get("start_line")
                end = result.arguments.get("end_line")
                total = result.payload.get("total_lines")
                if start is None and end is None:
                    span_label = f"L1-L{total}" if total is not None else "full"
                else:
                    span_label = f"L{start or 1}-L{end or total}"
                text = f"read_file({disp}, {span_label}) -> loaded into Read Files"
            self._append_item(
                ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
            )
            return

        if name == "get_symbol_code":
            disp = _display_path(str(result.arguments.get("file_path", "")), self.workspace_root)
            sym = result.arguments.get("symbol_name", "")
            if not result.success:
                text = f"get_symbol_code({disp}, {sym!r}) -> ERROR: {result.payload.get('error', 'Not found.')}"
            else:
                text = f"get_symbol_code({disp}, {sym!r}) -> loaded into Read Files"
            self._append_item(
                ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
            )
            return

        if name == "list_directory":
            full, collapsed = _format_list_directory_result(result, self.workspace_root)
            self._append_item(
                ToolResultItem(
                    tool_name=name,
                    full_text=full,
                    collapsed_text=collapsed,
                    is_error=is_error,
                    iteration_added=self._iteration,
                )
            )
            return

        if name == "create_file":
            disp = _display_path(str(result.arguments.get("file_path", "")), self.workspace_root)
            if result.success:
                text = f"create_file({disp}) -> OK"
            else:
                text = f"create_file({disp}) -> ERROR: {result.payload.get('error', 'Write failed.')}"
            self._append_item(
                ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
            )
            return

        if name == "edit_file":
            disp = _display_path(str(result.arguments.get("file_path", "")), self.workspace_root)
            if not result.success:
                text = f"edit_file({disp}) -> ERROR: {result.payload.get('error', 'Edit failed.')}"
                self._append_item(
                    ToolResultItem(name, text, is_error=True, iteration_added=self._iteration)
                )
                return

            start_line = result.payload.get("start_line")
            end_line = result.payload.get("end_line")
            total_lines = result.payload.get("total_lines")
            snippet = str(result.payload.get("snippet") or "").strip()
            if (
                isinstance(start_line, int)
                and isinstance(end_line, int)
                and isinstance(total_lines, int)
                and snippet
            ):
                collapsed = f"edit_file({disp}) -> OK (updated L{start_line}-L{end_line} of {total_lines})"
                full = f"{collapsed}\n{snippet}"
                self._append_item(
                    ToolResultItem(
                        tool_name=name,
                        full_text=full,
                        collapsed_text=collapsed,
                        is_error=False,
                        iteration_added=self._iteration,
                    )
                )
            else:
                self._append_item(
                    ToolResultItem(name, f"edit_file({disp}) -> OK", is_error=False, iteration_added=self._iteration)
                )
            return

        if name == "search_directory":
            full, collapsed = _format_search_result(result)
            self._append_item(
                ToolResultItem(
                    tool_name=name,
                    full_text=full,
                    collapsed_text=collapsed,
                    is_error=is_error,
                    iteration_added=self._iteration,
                )
            )
            return

        if name == "execute_command":
            text = _format_command_result(
                result,
                distilled_output=distilled_command_output,
                workspace_root=self.workspace_root,
            )
            self._append_item(
                ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
            )
            return

        if name in {
            "start_background_process",
            "read_background_process",
            "stop_background_process",
        }:
            full, collapsed = _format_background_result(result)
            self._append_item(
                ToolResultItem(
                    tool_name=name,
                    full_text=full,
                    collapsed_text=collapsed,
                    is_error=is_error,
                    iteration_added=self._iteration,
                )
            )
            return

        if name == "web_search":
            text = _format_web_search_result(result)
            self._append_item(
                ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
            )
            return

        text = f"{name} -> {result.raw_json}"
        self._append_item(
            ToolResultItem(name, text, is_error=is_error, iteration_added=self._iteration)
        )

    def _append_item(self, item: ToolResultItem) -> None:
        self._items.append(item)
        if len(self._items) > self.max_items:
            self._items = self._items[-self.max_items :]

    def active_error_paths(self) -> set[str]:
        """Extract file paths mentioned in error entries to protect them from eviction."""
        found: set[str] = set()
        for item in self._items:
            if not item.is_error:
                continue
            for match in _PATH_TOKEN_RE.findall(item.active_text):
                candidate = Path(match)
                if not candidate.is_absolute() and self.workspace_root is not None:
                    resolved = (self.workspace_root / candidate).resolve()
                else:
                    resolved = candidate.expanduser().resolve()
                found.add(str(resolved))
        return found

    def render(self, max_tokens: int = DEFAULT_MAX_TOOL_RESULTS_TOKENS) -> tuple[str, int]:
        """Render the newest tool results within ``max_tokens``."""
        if not self._items or max_tokens <= 0:
            return "", 0

        kept: list[str] = []
        for item in reversed(self._items):
            text = item.active_text
            candidate = "\n\n".join([text, *kept]) if kept else text
            if count_tokens(candidate) <= max_tokens:
                kept.insert(0, text)
            elif not kept:
                trimmed = _truncate_tail_to_tokens(text, max_tokens)
                return trimmed, count_tokens(trimmed)
            else:
                break

        rendered = "\n\n".join(kept)
        return rendered, count_tokens(rendered)