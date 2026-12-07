"""Minimal local web UI for picking project files and copying them as text."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from runtime.tokenizer import count_tokens, get_tokenizer_backend
except Exception:
    count_tokens = None  # type: ignore[assignment]
    get_tokenizer_backend = None  # type: ignore[assignment]

STATE_FILE = Path.home() / ".context_picker_state.json"

DEFAULT_IGNORES = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".idea",
    ".vscode",
    "dist",
    "build",
    "target",
    ".DS_Store",
    "*.pyc",
    "*.pyo",
    "*.egg-info",
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".mp3",
        ".mp4",
        ".mov",
        ".wav",
        ".sqlite",
        ".db",
    }
)

EXT_TO_FENCE_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".h": "cpp",
    ".c": "c",
    ".java": "java",
    ".rs": "rust",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".css": "css",
    ".scss": "scss",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".sh": "bash",
    ".zsh": "bash",
    ".sql": "sql",
    ".xml": "xml",
    ".txt": "text",
}

MAX_TEXT_BYTES_PER_FILE = 2 * 1024 * 1024
_STATE_LOCK = threading.Lock()


def _load_saved_state(root_dir: Path) -> dict[str, Any]:
    """Load saved selection state for ``root_dir`` from disk."""
    key = str(root_dir.resolve())
    with _STATE_LOCK:
        if not STATE_FILE.is_file():
            return {"selected": [], "include_tree": True}
        try:
            raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"selected": [], "include_tree": True}

    if not isinstance(raw, dict):
        return {"selected": [], "include_tree": True}

    entry = raw.get(key)
    if not isinstance(entry, dict):
        return {"selected": [], "include_tree": True}

    selected = entry.get("selected")
    if not isinstance(selected, list):
        selected = []

    return {
        "selected": [str(item) for item in selected],
        "include_tree": bool(entry.get("include_tree", True)),
    }


def _save_state(root_dir: Path, selected: list[str], include_tree: bool) -> None:
    """Persist selection state for ``root_dir`` atomically."""
    key = str(root_dir.resolve())
    with _STATE_LOCK:
        data: dict[str, Any] = {}
        if STATE_FILE.is_file():
            try:
                loaded = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except (OSError, json.JSONDecodeError):
                data = {}

        data[key] = {
            "selected": sorted(set(selected)),
            "include_tree": bool(include_tree),
        }

        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=STATE_FILE.parent,
            delete=False,
        )
        tmp_path = Path(tmp.name)
        try:
            json.dump(data, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            tmp_path.replace(STATE_FILE)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
        return b"\x00" in chunk
    except OSError:
        return True


def _matches_ignore(name: str, rel_posix: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel_posix, pattern):
            return True
    return False


def _scan_directory(root_dir: Path, ignore_patterns: tuple[str, ...]) -> dict[str, Any]:
    """Build a nested JSON-serializable directory tree for ``root_dir``."""

    def _walk(current: Path, rel_prefix: str) -> dict[str, Any]:
        children_dirs: list[dict[str, Any]] = []
        children_files: list[dict[str, Any]] = []

        try:
            entries = sorted(
                current.iterdir(),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError:
            entries = []

        for entry in entries:
            name = entry.name
            rel_posix = f"{rel_prefix}/{name}" if rel_prefix else name

            if entry.is_symlink():
                continue
            if _matches_ignore(name, rel_posix, ignore_patterns):
                continue

            if entry.is_dir():
                sub_node = _walk(entry, rel_posix)
                if sub_node["children"]:
                    children_dirs.append(sub_node)
            elif entry.is_file():
                try:
                    size = entry.stat().st_size
                except OSError:
                    continue
                is_binary = size > MAX_TEXT_BYTES_PER_FILE or _is_binary_file(entry)
                children_files.append(
                    {
                        "type": "file",
                        "name": name,
                        "path": rel_posix,
                        "size": size,
                        "est_tokens": 0 if is_binary else (max(1, (size + 3) // 4) if size > 0 else 0),
                        "binary": is_binary,
                    }
                )

        return {
            "type": "dir",
            "name": current.name or str(current),
            "path": rel_prefix,
            "children": [*children_dirs, *children_files],
        }

    return _walk(root_dir, "")


def _render_ascii_tree(root_name: str, rel_paths: list[str]) -> str:
    """Render an ASCII directory tree covering only ``rel_paths``."""
    nested: dict[str, Any] = {}
    for rel in rel_paths:
        node = nested
        parts = rel.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = None

    lines = [f"{root_name}/"]

    def _emit(tree_dict: dict[str, Any], prefix: str) -> None:
        items = sorted(
            tree_dict.items(),
            key=lambda kv: (kv[1] is None, kv[0].lower()),
        )
        total = len(items)
        for idx, (name, sub) in enumerate(items):
            is_last = idx == total - 1
            connector = "└── " if is_last else "├── "
            if isinstance(sub, dict):
                lines.append(f"{prefix}{connector}{name}/")
                next_prefix = f"{prefix}{'    ' if is_last else '│   '}"
                _emit(sub, next_prefix)
            else:
                lines.append(f"{prefix}{connector}{name}")

    _emit(nested, "")
    return "\n".join(lines)


def _fence_pair(content: str, suffix: str) -> tuple[str, str]:
    """Choose opening and closing Markdown fences longer than any backtick run inside ``content``."""
    fence_len = 3
    run = 0
    for ch in content:
        if ch == "`":
            run += 1
            if run >= fence_len:
                fence_len = run + 1
        else:
            run = 0
    ticks = "`" * fence_len
    lang = EXT_TO_FENCE_LANG.get(suffix.lower(), "")
    return f"{ticks}{lang}", ticks


def _build_export_text(
    root_dir: Path,
    selected_paths: list[str],
    *,
    include_tree: bool,
) -> dict[str, Any]:
    """Assemble selected files into a single chat-ready text block."""
    safe_files: list[tuple[str, Path]] = []

    for rel in selected_paths:
        clean_rel = rel.strip().lstrip("/")
        if not clean_rel:
            continue
        candidate = (root_dir / clean_rel).resolve()
        try:
            if not candidate.is_relative_to(root_dir):
                continue
        except ValueError:
            continue

        if not candidate.is_file() or _is_binary_file(candidate):
            continue
        safe_files.append((candidate.relative_to(root_dir).as_posix(), candidate))

    safe_files.sort(key=lambda item: item[0].lower())
    sections: list[str] = []

    if include_tree and safe_files:
        tree_str = _render_ascii_tree(
            root_dir.name or str(root_dir),
            [rel for rel, _ in safe_files],
        )
        sections.append(f"PROJECT STRUCTURE ({len(safe_files)} files):\n{tree_str}")

    total_bytes = 0
    for rel, path in safe_files:
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            continue
        if len(raw_bytes) > MAX_TEXT_BYTES_PER_FILE:
            continue

        total_bytes += len(raw_bytes)
        body = raw_bytes.decode("utf-8", errors="replace").rstrip("\n")
        open_fence, close_fence = _fence_pair(body, path.suffix)
        sections.append(f"### File: {rel}\n{open_fence}\n{body}\n{close_fence}")

    final_text = "\n\n".join(sections)
    if count_tokens is not None and get_tokenizer_backend is not None:
        exact_tokens = count_tokens(final_text)
        backend_name = get_tokenizer_backend()
    else:
        exact_tokens = max(1, (len(final_text.encode("utf-8")) + 3) // 4) if final_text else 0
        backend_name = "heuristic"

    return {
        "text": final_text,
        "file_count": len(safe_files),
        "total_bytes": total_bytes,
        "exact_tokens": exact_tokens,
        "tokenizer_backend": backend_name,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Context Picker</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #162032;
      --border: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --ok: #16a34a;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
    }
    .topbar {
      padding: 10px 16px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
      min-width: 0;
    }
    .brand-title {
      font-size: 16px;
      font-weight: 700;
      white-space: nowrap;
    }
    .brand-root {
      font-size: 12px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .controls {
      padding: 10px 16px;
      background: var(--panel-alt);
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      justify-content: space-between;
    }
    .group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    input[type="text"] {
      width: 230px;
      padding: 6px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 13px;
    }
    input[type="text"]:focus {
      outline: none;
      border-color: var(--accent);
    }
    button {
      padding: 6px 12px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      font-size: 13px;
      cursor: pointer;
      white-space: nowrap;
    }
    button:hover:not(:disabled) { border-color: var(--accent); }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    button.primary:hover:not(:disabled) { background: var(--accent-hover); }
    button.primary.copied {
      background: var(--ok);
      border-color: var(--ok);
    }
    button.danger {
      color: #fca5a5;
      border-color: #7f1d1d;
    }
    .check-label {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 13px;
      color: var(--text);
      cursor: pointer;
      user-select: none;
    }
    .pill {
      font-size: 12px;
      color: var(--muted);
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--panel);
      border: 1px solid var(--border);
    }
    .error-banner {
      padding: 8px 16px;
      background: rgba(239, 68, 68, 0.16);
      color: #fecaca;
      border-bottom: 1px solid var(--danger);
      font-size: 13px;
      display: none;
    }
    .workspace {
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: column;
    }
    .tree-scroll {
      flex: 1;
      overflow: auto;
      padding: 10px 16px;
    }
    .tree-row {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 4px 6px;
      border-radius: 5px;
      font-size: 13px;
      user-select: none;
    }
    .tree-row:hover { background: rgba(59, 130, 246, 0.12); }
    .tree-row.hidden { display: none; }
    .caret {
      width: 16px;
      text-align: center;
      color: var(--muted);
      cursor: pointer;
      font-size: 11px;
      flex-shrink: 0;
    }
    .caret-spacer { width: 16px; flex-shrink: 0; }
    .node-name {
      flex: 1;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12.5px;
      cursor: pointer;
    }
    .dir-name { font-weight: 600; color: #93c5fd; }
    .file-meta {
      font-size: 11px;
      color: var(--muted);
      flex-shrink: 0;
    }
    .children-box { padding-left: 20px; }
    .children-box.collapsed { display: none; }
    .preview-drawer {
      border-top: 1px solid var(--border);
      background: var(--panel-alt);
      display: none;
      flex-direction: column;
      height: 38%;
      min-height: 180px;
    }
    .preview-drawer.open { display: flex; }
    .preview-head {
      padding: 6px 16px;
      font-size: 12px;
      color: var(--muted);
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
    }
    textarea#previewBox {
      flex: 1;
      width: 100%;
      border: none;
      resize: none;
      padding: 10px 16px;
      background: var(--bg);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      line-height: 1.45;
      outline: none;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="brand-title">Context Picker</span>
      <span id="rootLabel" class="brand-root"></span>
    </div>
    <button id="stopBtn" class="danger" type="button">Stop</button>
  </header>

  <div id="errorBanner" class="error-banner"></div>

  <div class="controls">
    <div class="group">
      <input id="searchInput" type="text" placeholder="Filter files...">
      <button id="allBtn" type="button">All</button>
      <button id="noneBtn" type="button">None</button>
      <label class="check-label">
        <input id="includeTreeChk" type="checkbox" checked>
        Include tree
      </label>
    </div>
    <div class="group">
      <span id="statsPill" class="pill">0 files</span>
      <button id="previewToggleBtn" type="button">Preview</button>
      <button id="copyBtn" class="primary" type="button">Copy Text</button>
    </div>
  </div>

  <main class="workspace">
    <div id="treeContainer" class="tree-scroll"></div>
    <section id="previewDrawer" class="preview-drawer">
      <div class="preview-head">
        <span>Preview</span>
        <span id="previewMeta"></span>
      </div>
      <textarea id="previewBox" readonly></textarea>
    </section>
  </main>

  <script>
    const state = {
      tree: null,
      allFiles: [],
      selected: new Set(),
      dirCheckboxes: new Map(),
      fileCheckboxes: new Map(),
      fileRows: new Map(),
      dirContainers: [],
      saveTimer: null,
    };

    const el = {
      rootLabel: document.getElementById("rootLabel"),
      stopBtn: document.getElementById("stopBtn"),
      errorBanner: document.getElementById("errorBanner"),
      searchInput: document.getElementById("searchInput"),
      allBtn: document.getElementById("allBtn"),
      noneBtn: document.getElementById("noneBtn"),
      includeTreeChk: document.getElementById("includeTreeChk"),
      statsPill: document.getElementById("statsPill"),
      previewToggleBtn: document.getElementById("previewToggleBtn"),
      copyBtn: document.getElementById("copyBtn"),
      treeContainer: document.getElementById("treeContainer"),
      previewDrawer: document.getElementById("previewDrawer"),
      previewMeta: document.getElementById("previewMeta"),
      previewBox: document.getElementById("previewBox"),
    };

    function showError(msg) {
      if (!msg) {
        el.errorBanner.style.display = "none";
        el.errorBanner.textContent = "";
      } else {
        el.errorBanner.textContent = msg;
        el.errorBanner.style.display = "block";
      }
    }

    function formatBytes(bytes) {
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function collectSubtreeFiles(node, out = []) {
      if (node.type === "file") {
        if (!node.binary) out.push(node.path);
        return out;
      }
      for (const child of node.children || []) {
        collectSubtreeFiles(child, out);
      }
      return out;
    }

    function renderTree(node, container) {
      if (node.type === "file") {
        const row = document.createElement("div");
        row.className = "tree-row";

        const spacer = document.createElement("span");
        spacer.className = "caret-spacer";
        row.appendChild(spacer);

        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.disabled = node.binary;
        chk.checked = !node.binary && state.selected.has(node.path);
        chk.addEventListener("change", () => {
          if (chk.checked) state.selected.add(node.path);
          else state.selected.delete(node.path);
          onSelectionChanged();
        });
        row.appendChild(chk);

        const nameSpan = document.createElement("span");
        nameSpan.className = "node-name";
        nameSpan.textContent = node.name;
        nameSpan.title = node.path;
        nameSpan.addEventListener("click", () => {
          if (!chk.disabled) {
            chk.checked = !chk.checked;
            chk.dispatchEvent(new Event("change"));
          }
        });
        row.appendChild(nameSpan);

        const meta = document.createElement("span");
        meta.className = "file-meta";
        meta.textContent = node.binary
          ? `binary · ${formatBytes(node.size)}`
          : `${formatBytes(node.size)} · ~${node.est_tokens}t`;
        row.appendChild(meta);

        container.appendChild(row);
        state.fileCheckboxes.set(node.path, chk);
        state.fileRows.set(node.path, row);
        return;
      }

      const row = document.createElement("div");
      row.className = "tree-row";

      const caret = document.createElement("span");
      caret.className = "caret";
      caret.textContent = "▾";
      row.appendChild(caret);

      const chk = document.createElement("input");
      chk.type = "checkbox";
      const subtreePaths = collectSubtreeFiles(node);
      chk.disabled = subtreePaths.length === 0;
      chk.addEventListener("change", () => {
        for (const p of collectSubtreeFiles(node)) {
          if (chk.checked) state.selected.add(p);
          else state.selected.delete(p);
        }
        onSelectionChanged();
      });
      row.appendChild(chk);

      const nameSpan = document.createElement("span");
      nameSpan.className = "node-name dir-name";
      nameSpan.textContent = `${node.name}/`;
      row.appendChild(nameSpan);

      const countSpan = document.createElement("span");
      countSpan.className = "file-meta";
      countSpan.textContent = `${subtreePaths.length}`;
      row.appendChild(countSpan);

      const childrenBox = document.createElement("div");
      childrenBox.className = "children-box";

      const toggleCollapse = () => {
        const collapsed = childrenBox.classList.toggle("collapsed");
        caret.textContent = collapsed ? "▸" : "▾";
      };
      caret.addEventListener("click", toggleCollapse);
      nameSpan.addEventListener("click", toggleCollapse);

      container.appendChild(row);
      container.appendChild(childrenBox);

      state.dirCheckboxes.set(node.path, chk);
      state.dirContainers.push({ row, box: childrenBox, caret, node });

      for (const child of node.children || []) {
        renderTree(child, childrenBox);
      }
    }

    function syncDirCheckbox(node) {
      if (node.type === "file") {
        const has = !node.binary && state.selected.has(node.path);
        return { total: node.binary ? 0 : 1, selected: has ? 1 : 0 };
      }
      let total = 0;
      let selected = 0;
      for (const child of node.children || []) {
        const res = syncDirCheckbox(child);
        total += res.total;
        selected += res.selected;
      }
      const chk = state.dirCheckboxes.get(node.path);
      if (chk) {
        chk.checked = total > 0 && selected === total;
        chk.indeterminate = selected > 0 && selected < total;
      }
      return { total, selected };
    }

    function syncCheckboxesAndStats() {
      for (const f of state.allFiles) {
        const chk = state.fileCheckboxes.get(f.path);
        if (chk && !f.binary) {
          chk.checked = state.selected.has(f.path);
        }
      }
      if (state.tree) syncDirCheckbox(state.tree);

      let selBytes = 0;
      let selTokens = 0;
      for (const f of state.allFiles) {
        if (!f.binary && state.selected.has(f.path)) {
          selBytes += f.size;
          selTokens += f.est_tokens;
        }
      }
      el.statsPill.textContent =
        `${state.selected.size} files · ${formatBytes(selBytes)} · ~${selTokens}t`;
    }

    function scheduleSave() {
      clearTimeout(state.saveTimer);
      state.saveTimer = setTimeout(async () => {
        try {
          await fetch("/api/selection", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              selected: Array.from(state.selected),
              include_tree: el.includeTreeChk.checked,
            }),
          });
        } catch (_) {}
      }, 150);
    }

    function onSelectionChanged() {
      syncCheckboxesAndStats();
      scheduleSave();
      if (el.previewDrawer.classList.contains("open")) {
        refreshPreview();
      }
    }

    function applyFilter() {
      const q = el.searchInput.value.trim().toLowerCase();
      if (!q) {
        for (const row of state.fileRows.values()) row.classList.remove("hidden");
        for (const d of state.dirContainers) d.row.classList.remove("hidden");
        return;
      }
      const matchingDirs = new Set([""]);
      for (const f of state.allFiles) {
        const row = state.fileRows.get(f.path);
        const match = f.path.toLowerCase().includes(q);
        if (row) row.classList.toggle("hidden", !match);
        if (match) {
          const parts = f.path.split("/");
          let acc = "";
          for (let i = 0; i < parts.length - 1; i++) {
            acc = acc ? `${acc}/${parts[i]}` : parts[i];
            matchingDirs.add(acc);
          }
        }
      }
      for (const d of state.dirContainers) {
        const show = matchingDirs.has(d.node.path);
        d.row.classList.toggle("hidden", !show);
        if (show) {
          d.box.classList.remove("collapsed");
          d.caret.textContent = "▾";
        }
      }
    }

    function indexFiles(node) {
      if (node.type === "file") {
        state.allFiles.push(node);
        return;
      }
      for (const child of node.children || []) indexFiles(child);
    }

    async function fetchExport() {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          paths: Array.from(state.selected),
          include_tree: el.includeTreeChk.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Export failed.");
      return data;
    }

    async function refreshPreview() {
      if (state.selected.size === 0) {
        el.previewBox.value = "";
        el.previewMeta.textContent = "0 files selected";
        return null;
      }
      el.previewMeta.textContent = "Building...";
      try {
        const data = await fetchExport();
        el.previewBox.value = data.text;
        el.previewMeta.textContent =
          `${data.file_count} files · ${formatBytes(data.total_bytes)} · ${data.exact_tokens} tokens (${data.tokenizer_backend})`;
        return data;
      } catch (err) {
        showError(String(err));
        el.previewMeta.textContent = "Error";
        return null;
      }
    }

    async function copySelected() {
      showError("");
      if (state.selected.size === 0) {
        showError("Select at least one file first.");
        return;
      }

      try {
        const data = await fetchExport();
        el.previewBox.value = data.text;
        el.previewMeta.textContent =
          `${data.file_count} files · ${formatBytes(data.total_bytes)} · ${data.exact_tokens} tokens (${data.tokenizer_backend})`;

        let copied = false;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          try {
            await navigator.clipboard.writeText(data.text);
            copied = true;
          } catch (_) {}
        }
        if (!copied) {
          el.previewDrawer.classList.add("open");
          el.previewBox.focus();
          el.previewBox.select();
          copied = document.execCommand("copy");
        }

        if (copied) {
          el.copyBtn.textContent = `Copied ${data.file_count} files (${data.exact_tokens}t)`;
          el.copyBtn.classList.add("copied");
          setTimeout(() => {
            el.copyBtn.textContent = "Copy Text";
            el.copyBtn.classList.remove("copied");
          }, 2000);
        } else {
          showError("Clipboard blocked; press Cmd+C / Ctrl+C in the preview box below.");
        }
      } catch (err) {
        showError(String(err));
      }
    }

    el.searchInput.addEventListener("input", applyFilter);
    el.includeTreeChk.addEventListener("change", onSelectionChanged);
    el.copyBtn.addEventListener("click", copySelected);

    el.previewToggleBtn.addEventListener("click", () => {
      const isOpen = el.previewDrawer.classList.toggle("open");
      el.previewToggleBtn.textContent = isOpen ? "Hide Preview" : "Preview";
      if (isOpen) refreshPreview();
    });

    el.allBtn.addEventListener("click", () => {
      for (const f of state.allFiles) {
        if (!f.binary) state.selected.add(f.path);
      }
      onSelectionChanged();
    });

    el.noneBtn.addEventListener("click", () => {
      state.selected.clear();
      onSelectionChanged();
    });

    el.stopBtn.addEventListener("click", async () => {
      try { await fetch("/api/shutdown", { method: "POST" }); } catch (_) {}
      document.body.innerHTML =
        "<div style='padding:32px;font-family:sans-serif;color:#e2e8f0;'>Server stopped. You can close this tab.</div>";
    });

    (async function init() {
      try {
        const resp = await fetch("/api/tree");
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error || "Failed to load project files.");
          return;
        }
        el.rootLabel.textContent = data.root;
        state.tree = data.tree;
        state.allFiles = [];
        indexFiles(state.tree);

        const existingPaths = new Set(
          state.allFiles.filter((f) => !f.binary).map((f) => f.path)
        );
        state.selected = new Set(
          (data.saved.selected || []).filter((p) => existingPaths.has(p))
        );
        el.includeTreeChk.checked = Boolean(data.saved.include_tree);

        el.treeContainer.innerHTML = "";
        renderTree(state.tree, el.treeContainer);
        syncCheckboxesAndStats();
      } catch (err) {
        showError(`Connection error: ${err}`);
      }
    })();
  </script>
</body>
</html>
"""


def _make_handler(
    root_dir: Path,
    ignore_patterns: tuple[str, ...],
) -> type[BaseHTTPRequestHandler]:
    class PickerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/tree":
                tree = _scan_directory(root_dir, ignore_patterns)
                saved = _load_saved_state(root_dir)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "root": str(root_dir),
                        "tree": tree,
                        "saved": saved,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/shutdown":
                self._send_json(HTTPStatus.OK, {"stopped": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            try:
                payload = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/api/selection":
                selected = payload.get("selected") or []
                if not isinstance(selected, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "`selected` must be a list"})
                    return
                include_tree = bool(payload.get("include_tree", True))
                _save_state(root_dir, [str(p) for p in selected], include_tree)
                self._send_json(HTTPStatus.OK, {"saved": True})
                return

            if self.path == "/api/export":
                paths = payload.get("paths") or []
                if not isinstance(paths, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "`paths` must be a list"})
                    return
                include_tree = bool(payload.get("include_tree", True))
                clean_paths = [str(p) for p in paths]
                _save_state(root_dir, clean_paths, include_tree)
                result = _build_export_text(root_dir, clean_paths, include_tree=include_tree)
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return PickerHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple local web UI for picking project files and remembering selections.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT if PROJECT_ROOT.is_dir() else Path(os.getcwd()),
        help="Project root directory to browse.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="TCP port on 127.0.0.1 (0 picks a free port automatically).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically.",
    )
    args = parser.parse_args()

    root_dir = args.root.expanduser().resolve()
    if not root_dir.is_dir():
        print(f"Error: directory does not exist: {root_dir}", file=sys.stderr)
        sys.exit(1)

    handler_cls = _make_handler(root_dir, DEFAULT_IGNORES)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"

    print(f"Context Picker running at: {url}", flush=True)
    print(f"Root: {root_dir}", flush=True)
    print(f"Saved state file: {STATE_FILE}", flush=True)

    if not args.no_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()