"""Workspace file map builder and stat-keyed Tree-sitter symbol table cache."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from runtime.tokenizer import count_tokens
from symbols import SymbolExtractorError, get_supported_extensions, get_symbol_table
from tools.file_tools import list_directory


@dataclass(frozen=True, slots=True)
class ProjectFileMap:
    """Workspace file inventory derived from ``list_directory``."""

    all_relative_paths: tuple[str, ...]
    supported_relative_paths: tuple[str, ...]
    compact_tree: str


@dataclass(frozen=True, slots=True)
class CachedSymbolEntry:
    """Cached formatted symbol table outline and exact token cost."""

    relative_path: str
    resolved_path: str
    mtime_ns: int
    file_size: int
    max_value_len: int
    outline: str
    token_count: int


def _format_indented_tree(entries: list[dict[str, Any]]) -> str:
    """Render directory/file entries into a compact indented path tree."""
    lines: list[str] = []
    for item in entries:
        rel_path = str(item.get("path", "")).strip()
        if not rel_path:
            continue
        parts = rel_path.split("/")
        depth = len(parts) - 1
        indent = "  " * depth
        name = parts[-1]
        if item.get("type") == "directory":
            suffix = "/..." if item.get("truncated") else "/"
            lines.append(f"{indent}{name}{suffix}")
        else:
            lines.append(f"{indent}{name}")
    return "\n".join(lines) if lines else "(empty workspace)"


def build_project_file_map(
    workspace_root: str | Path,
    *,
    max_depth: int | None = None,
) -> ProjectFileMap:
    """Build a workspace file tree and supported-extension candidate list."""
    root = Path(workspace_root).expanduser().resolve()
    raw_json = list_directory(str(root), max_depth=max_depth)
    payload = json.loads(raw_json)
    entries = payload.get("entries", [])
    if not isinstance(entries, list):
        entries = []

    supported_exts = set(get_supported_extensions())
    all_files: list[str] = []
    supported_files: list[str] = []

    for item in entries:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        rel_path = str(item.get("path", "")).strip()
        if not rel_path:
            continue
        all_files.append(rel_path)
        if Path(rel_path).suffix.lower() in supported_exts:
            supported_files.append(rel_path)

    return ProjectFileMap(
        all_relative_paths=tuple(all_files),
        supported_relative_paths=tuple(supported_files),
        compact_tree=_format_indented_tree(entries),
    )


class SymbolTableCache:
    """In-memory cache of Tree-sitter symbol outlines keyed by file stat metadata."""

    def __init__(self, workspace_root: str | Path = ".") -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self._cache: dict[tuple[str, int], CachedSymbolEntry] = {}

    def invalidate(self, file_path: str | Path) -> None:
        resolved = str(Path(file_path).expanduser().resolve())
        for key in [k for k in self._cache if k[0] == resolved]:
            del self._cache[key]

    def clear(self) -> None:
        self._cache.clear()

    def get_outline(
        self,
        file_path: str | Path,
        *,
        max_value_len: int = 60,
    ) -> CachedSymbolEntry | None:
        """Return cached or freshly parsed symbol outline, or None if unparseable."""
        candidate = Path(file_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved_path = candidate.resolve()

        try:
            stat = resolved_path.stat()
        except OSError:
            self.invalidate(resolved_path)
            return None

        resolved_str = str(resolved_path)
        cache_key = (resolved_str, max_value_len)
        cached = self._cache.get(cache_key)
        if (
            cached is not None
            and cached.mtime_ns == stat.st_mtime_ns
            and cached.file_size == stat.st_size
        ):
            return cached

        try:
            outline = get_symbol_table(
                resolved_path,
                max_value_len=max_value_len,
                token_counter=count_tokens,
            )
        except (SymbolExtractorError, FileNotFoundError, IsADirectoryError, UnicodeDecodeError, OSError):
            return None

        try:
            rel_path = resolved_path.relative_to(self.workspace_root).as_posix()
        except ValueError:
            rel_path = resolved_str

        entry = CachedSymbolEntry(
            relative_path=rel_path,
            resolved_path=resolved_str,
            mtime_ns=stat.st_mtime_ns,
            file_size=stat.st_size,
            max_value_len=max_value_len,
            outline=outline,
            token_count=count_tokens(outline),
        )
        self._cache[cache_key] = entry
        return entry