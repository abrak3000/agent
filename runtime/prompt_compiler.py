"""Stateless Markdown prompt compiler enforcing env isolation and the 30,000-token ceiling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

from runtime.decider_pipeline import DeciderPipeline, SymbolSelectionResult
from runtime.prompts import build_system_prompt
from runtime.protocol import RoleName, generate_nonce
from runtime.snapshots import AgentState
from runtime.symbol_cache import ProjectFileMap
from runtime.tokenizer import count_tokens

HARD_INPUT_TOKEN_CEILING = 30_000
_PROJECT_VENV_NAMES = (".venv", "venv", ".env")
_MANIFEST_NAMES = (
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "tsconfig.json",
    "biome.json",
    "biome.jsonc",
    "Cargo.toml",
    "pom.xml",
    "build.gradle",
    "CMakeLists.txt",
)


@dataclass(frozen=True, slots=True)
class RoleTokenBudget:
    """Per-block token limits for a specific agent role."""

    system_env: int = 8_500
    dialog_history: int = 4_000
    agent_notes: int = 2_000
    symbol_tables_k: int = 0
    symbol_tables_tokens: int = 0
    read_files: int = 0
    tool_results: int = 0


ROLE_BUDGETS: dict[RoleName, RoleTokenBudget] = {
    "step_planner": RoleTokenBudget(
        system_env=8_500,
        dialog_history=4_000,
        agent_notes=2_000,
        symbol_tables_k=12,
        symbol_tables_tokens=5_500,
        read_files=6_000,
        tool_results=3_000,
    ),
    "executor": RoleTokenBudget(
        system_env=8_500,
        dialog_history=3_500,
        agent_notes=2_000,
        symbol_tables_k=8,
        symbol_tables_tokens=4_000,
        read_files=7_500,
        tool_results=3_500,
    ),
}


@dataclass(frozen=True, slots=True)
class CompiledPrompt:
    """Compiled stateless prompt ready for ``ModelClientLike.ask``."""

    role: str
    nonce: str
    system_instruction: str
    question: str
    block_tokens: dict[str, int]
    total_tokens: int
    selected_symbol_paths: tuple[str, ...] = ()
    decider_info: dict[str, Any] = field(default_factory=dict)
    overflow_trims: tuple[str, ...] = ()


def _is_agent_venv_for_workspace(agent_venv: Path, workspace_root: Path) -> bool:
    """Return True only when ``workspace_root`` is inside the agent's own project."""
    project_root = agent_venv.parent
    home_dir = Path.home().resolve()
    if project_root == home_dir or project_root == project_root.parent:
        return False
    if agent_venv.name not in _PROJECT_VENV_NAMES:
        return False
    return workspace_root == project_root or workspace_root.is_relative_to(project_root)


def _clean_path_for_workspace(workspace_root: Path) -> str:
    """Return PATH stripped of the agent's virtualenv bin dir when running in another workspace."""
    raw_path = os.environ.get("PATH", "")
    if sys.prefix == sys.base_prefix or not raw_path:
        return raw_path

    agent_raw = Path(sys.prefix)
    agent_resolved = agent_raw.resolve()
    if _is_agent_venv_for_workspace(agent_resolved, workspace_root):
        return raw_path

    bin_dirname = "Scripts" if os.name == "nt" else "bin"
    excluded = {
        os.path.normpath(str(agent_raw / bin_dirname)),
        os.path.normpath(str(agent_resolved / bin_dirname)),
        os.path.normpath(str(Path(sys.executable).parent)),
    }
    kept = [
        entry
        for entry in raw_path.split(os.pathsep)
        if entry and os.path.normpath(entry) not in excluded
    ]
    return os.pathsep.join(kept)


def _find_workspace_venv(workspace_root: Path) -> tuple[str, Path] | None:
    """Return (venv_dirname, python_executable) if the workspace has its own virtualenv."""
    bin_dirname = "Scripts" if os.name == "nt" else "bin"
    py_name = "python.exe" if os.name == "nt" else "python"
    for name in _PROJECT_VENV_NAMES:
        py_bin = workspace_root / name / bin_dirname / py_name
        if py_bin.is_file():
            return name, py_bin
    return None


def _detect_environment_details(workspace_root: Path) -> tuple[str, str, str]:
    """Inspect workspace virtualenv, system runtimes, and dependency manifests."""
    clean_path = _clean_path_for_workspace(workspace_root)

    ws_venv = _find_workspace_venv(workspace_root)
    if ws_venv is not None:
        venv_name, py_bin = ws_venv
        venv_desc = f"`{venv_name}/` (`{py_bin}`)"
    else:
        venv_desc = (
            "none (no `.venv` in workspace; third-party Python packages are NOT pre-installed)"
        )

    tools_found: list[str] = []
    sys_py = shutil.which("python3", path=clean_path) or shutil.which("python", path=clean_path)
    if sys_py:
        tools_found.append(f"`python` (`{sys_py}`)")
    for tool in (
        "uv",
        "git",
        "node",
        "npm",
        "ruff",
        "pyright",
        "biome",
        "tsc",
        "rustc",
        "cargo",
        "clang",
        "gcc",
        "javac",
    ):
        if shutil.which(tool, path=clean_path):
            tools_found.append(f"`{tool}`")
    runtimes_desc = ", ".join(tools_found) if tools_found else "(none detected on PATH)"

    manifests = [f"`{name}`" for name in _MANIFEST_NAMES if (workspace_root / name).is_file()]
    manifests_desc = ", ".join(manifests) if manifests else "none"
    return venv_desc, runtimes_desc, manifests_desc


def _truncate_tree_to_fit(
    *,
    role: RoleName,
    nonce: str,
    header: str,
    tree_text: str,
    max_system_tokens: int,
) -> str:
    lines = tree_text.splitlines()
    low, high = 0, len(lines)
    map_intro = "## Project File Map\nCurrent workspace file tree on disk right now:"
    best_system = build_system_prompt(
        role,
        nonce,
        f"{header}\n{map_intro}\n(omitted due to token budget)",
    )

    while low <= high:
        mid = (low + high) // 2
        candidate_tree = "\n".join(lines[:mid])
        if mid < len(lines):
            candidate_tree += "\n... [file map truncated to fit System+Env budget]"
        env_block = f"{header}\n{map_intro}\n~~~text\n{candidate_tree}\n~~~"
        candidate_sys = build_system_prompt(role, nonce, env_block)
        if count_tokens(candidate_sys) <= max_system_tokens:
            best_system = candidate_sys
            low = mid + 1
        else:
            high = mid - 1
    return best_system


def _format_file_tree_block(file_map: ProjectFileMap) -> str:
    if file_map.all_relative_paths:
        return file_map.compact_tree
    if file_map.compact_tree == "(empty workspace)":
        return "NONE (0 files — workspace is empty)"
    return f"{file_map.compact_tree}\n(0 files on disk)"


def _build_system_with_env(
    *,
    role: RoleName,
    nonce: str,
    workspace_root: Path,
    file_map: ProjectFileMap,
    max_system_tokens: int,
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    venv_desc, runtimes_desc, manifests_desc = _detect_environment_details(workspace_root)
    env_header = (
        "## Environment\n"
        "Current runtime environment and workspace metadata:\n"
        f"- **OS:** {platform.system()} {platform.release()} ({platform.machine()})\n"
        f"- **Date/Time:** {now_str}\n"
        f"- **Working Directory:** `{workspace_root}`\n"
        f"- **Workspace Venv:** {venv_desc}\n"
        f"- **System Tools:** {runtimes_desc}\n"
        f"- **Project Manifests:** {manifests_desc}\n"
    )
    tree_text = _format_file_tree_block(file_map)
    env_block = (
        f"{env_header}\n"
        "## Project File Map\n"
        "Current workspace file tree on disk right now:\n"
        f"~~~text\n{tree_text}\n~~~"
    )

    system_text = build_system_prompt(role, nonce, env_block)
    if count_tokens(system_text) <= max_system_tokens:
        return system_text

    return _truncate_tree_to_fit(
        role=role,
        nonce=nonce,
        header=env_header,
        tree_text=tree_text,
        max_system_tokens=max_system_tokens,
    )


def _assemble_question(
    *,
    history_text: str,
    notes_text: str,
    symbols_text: str,
    read_files_text: str,
    tool_results_text: str,
    active_task_text: str,
) -> str:
    sections: list[str] = []
    if history_text.strip():
        sections.append(
            "## Dialog History\n"
            "Chronological record of the user's goal and completed iterations "
            "(before the current step started):\n\n"
            f"{history_text.strip()}"
        )
    if notes_text.strip():
        sections.append(
            "## Agent Notes\n"
            "Living project map (where functions/files live, verified progress, contracts, environment):\n\n"
            f"{notes_text.strip()}"
        )
    if symbols_text.strip():
        sections.append(
            "## Symbol Tables\n"
            "Structural outlines (classes, functions, selectors, line numbers) of relevant files "
            "not loaded in full under Read Files:\n\n"
            f"{symbols_text.strip()}"
        )
    if read_files_text.strip():
        sections.append(
            "## Read Files\n"
            "Live contents currently on disk (1-based line numbers) for files read or edited so far:\n\n"
            f"{read_files_text.strip()}"
        )
    if tool_results_text.strip():
        sections.append(
            "## Tool Results\n"
            "Chronological outputs from recent tool calls and static verification checks "
            "(older listings/search snippets/edit previews collapse to 1-line summaries across steps):\n\n"
            f"{tool_results_text.strip()}"
        )
    sections.append(
        "## Active Step Task & Constraints\n"
        f"{active_task_text.strip()}"
    )
    return "\n\n".join(sections)


class PromptCompiler:
    """Compiles bounded, Markdown-formatted stateless prompts for Step Planner and Executor."""

    def __init__(
        self,
        decider_pipeline: DeciderPipeline,
        *,
        hard_input_ceiling: int = HARD_INPUT_TOKEN_CEILING,
    ) -> None:
        self.decider_pipeline = decider_pipeline
        self.hard_input_ceiling = hard_input_ceiling

    def compile_role_prompt(
        self,
        *,
        role: RoleName,
        state: AgentState,
        file_map: ProjectFileMap,
        active_task_text: str,
        nonce: str | None = None,
    ) -> CompiledPrompt:
        """Assemble System+Env and dynamic context blocks within role and global caps."""
        req_nonce = nonce or generate_nonce()
        budget = ROLE_BUDGETS[role]

        system_instruction = _build_system_with_env(
            role=role,
            nonce=req_nonce,
            workspace_root=state.workspace_root,
            file_map=file_map,
            max_system_tokens=budget.system_env,
        )
        system_tokens = count_tokens(system_instruction)

        history_text, _ = state.dialog_history.render(max_tokens=budget.dialog_history)
        notes_text, _ = state.agent_notes.render(max_tokens=budget.agent_notes)

        sym_sel: SymbolSelectionResult | None = None
        decider_info: dict[str, Any] = {}
        if budget.symbol_tables_k > 0 and budget.symbol_tables_tokens > 0:
            sym_sel = self.decider_pipeline.select_symbol_tables(
                role=role,
                state=state,
                file_map=file_map,
                task_prompt=active_task_text,
                top_k=budget.symbol_tables_k,
                max_tokens=budget.symbol_tables_tokens,
            )
            symbols_text = sym_sel.rendered_text
            selected_paths = sym_sel.selected_paths
            decider_info = {
                "candidate_count": sym_sel.candidate_count,
                "pre_ranked_by_lexical": sym_sel.pre_ranked_by_lexical,
                "selection_backend": sym_sel.selection_backend,
                "decider_error": sym_sel.decider_error,
                "selected_count": len(selected_paths),
            }
        else:
            symbols_text = ""
            selected_paths = ()

        error_paths = state.tool_results.active_error_paths()
        if budget.read_files > 0:
            read_files_text, _ = state.read_files.render(
                max_tokens=budget.read_files,
                active_error_paths=error_paths,
            )
        else:
            read_files_text = ""

        if budget.tool_results > 0:
            tool_results_text, _ = state.tool_results.render(max_tokens=budget.tool_results)
        else:
            tool_results_text = ""

        question = _assemble_question(
            history_text=history_text,
            notes_text=notes_text,
            symbols_text=symbols_text,
            read_files_text=read_files_text,
            tool_results_text=tool_results_text,
            active_task_text=active_task_text,
        )
        total_tokens = system_tokens + count_tokens(question)
        overflow_trims: list[str] = []

        if total_tokens > self.hard_input_ceiling and symbols_text:
            before_sym = count_tokens(symbols_text)
            overflow = total_tokens - self.hard_input_ceiling
            reduced_cap = max(0, before_sym - overflow - 64)
            if reduced_cap == 0:
                symbols_text = ""
                selected_paths = ()
            elif sym_sel is not None and sym_sel.ranked_paths:
                sym_sel = self.decider_pipeline.render_symbol_tables(
                    sym_sel.ranked_paths,
                    max_tokens=reduced_cap,
                    candidate_count=sym_sel.candidate_count,
                    pre_ranked_by_lexical=sym_sel.pre_ranked_by_lexical,
                    selection_backend=sym_sel.selection_backend,
                    decider_error=sym_sel.decider_error,
                )
                symbols_text = sym_sel.rendered_text
                selected_paths = sym_sel.selected_paths
            else:
                sym_sel = self.decider_pipeline.select_symbol_tables(
                    role=role,
                    state=state,
                    file_map=file_map,
                    task_prompt=active_task_text,
                    top_k=budget.symbol_tables_k,
                    max_tokens=reduced_cap,
                )
                symbols_text = sym_sel.rendered_text
                selected_paths = sym_sel.selected_paths
            after_sym = count_tokens(symbols_text) if symbols_text else 0
            overflow_trims.append(f"symbol_tables: {before_sym} -> {after_sym}")
            question = _assemble_question(
                history_text=history_text,
                notes_text=notes_text,
                symbols_text=symbols_text,
                read_files_text=read_files_text,
                tool_results_text=tool_results_text,
                active_task_text=active_task_text,
            )
            total_tokens = system_tokens + count_tokens(question)

        if total_tokens > self.hard_input_ceiling and read_files_text:
            before_read = count_tokens(read_files_text)
            overflow = total_tokens - self.hard_input_ceiling
            reduced_read_cap = max(0, before_read - overflow - 64)
            read_files_text, _ = state.read_files.render(
                max_tokens=reduced_read_cap,
                active_error_paths=error_paths,
            )
            after_read = count_tokens(read_files_text) if read_files_text else 0
            overflow_trims.append(f"read_files: {before_read} -> {after_read}")
            question = _assemble_question(
                history_text=history_text,
                notes_text=notes_text,
                symbols_text=symbols_text,
                read_files_text=read_files_text,
                tool_results_text=tool_results_text,
                active_task_text=active_task_text,
            )
            total_tokens = system_tokens + count_tokens(question)

        if total_tokens > self.hard_input_ceiling and tool_results_text:
            before_tools = count_tokens(tool_results_text)
            overflow = total_tokens - self.hard_input_ceiling
            reduced_tool_cap = max(0, before_tools - overflow - 64)
            tool_results_text, _ = state.tool_results.render(max_tokens=reduced_tool_cap)
            after_tools = count_tokens(tool_results_text) if tool_results_text else 0
            overflow_trims.append(f"tool_results: {before_tools} -> {after_tools}")
            question = _assemble_question(
                history_text=history_text,
                notes_text=notes_text,
                symbols_text=symbols_text,
                read_files_text=read_files_text,
                tool_results_text=tool_results_text,
                active_task_text=active_task_text,
            )
            total_tokens = system_tokens + count_tokens(question)

        if total_tokens > self.hard_input_ceiling and history_text:
            before_hist = count_tokens(history_text)
            overflow = total_tokens - self.hard_input_ceiling
            reduced_hist_cap = max(256, before_hist - overflow - 64)
            history_text, _ = state.dialog_history.render(max_tokens=reduced_hist_cap)
            after_hist = count_tokens(history_text) if history_text else 0
            overflow_trims.append(f"dialog_history: {before_hist} -> {after_hist}")
            question = _assemble_question(
                history_text=history_text,
                notes_text=notes_text,
                symbols_text=symbols_text,
                read_files_text=read_files_text,
                tool_results_text=tool_results_text,
                active_task_text=active_task_text,
            )
            total_tokens = system_tokens + count_tokens(question)

        block_tokens = {
            "system_env": system_tokens,
            "dialog_history": count_tokens(history_text) if history_text else 0,
            "agent_notes": count_tokens(notes_text) if notes_text else 0,
            "symbol_tables": count_tokens(symbols_text) if symbols_text else 0,
            "read_files": count_tokens(read_files_text) if read_files_text else 0,
            "tool_results": count_tokens(tool_results_text) if tool_results_text else 0,
            "active_task": count_tokens(active_task_text),
        }

        return CompiledPrompt(
            role=role,
            nonce=req_nonce,
            system_instruction=system_instruction,
            question=question,
            block_tokens=block_tokens,
            total_tokens=total_tokens,
            selected_symbol_paths=selected_paths,
            decider_info=decider_info,
            overflow_trims=tuple(overflow_trims),
        )