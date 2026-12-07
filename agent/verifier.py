"""Per-turn syntax and static-analysis verifier across all supported languages."""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import threading
from typing import Sequence

from runtime.decider_pipeline import DeciderPipeline
from symbols import SymbolExtractorError, extract_symbol_table, get_supported_extensions
from tools.terminal_tools import execute_command

_PY_EXTENSIONS = frozenset({".py", ".pyi"})
_JS_EXTENSIONS = frozenset({".js", ".mjs", ".cjs"})
_JSX_EXTENSIONS = frozenset({".jsx"})
_TS_EXTENSIONS = frozenset({".ts", ".mts", ".cts", ".tsx"})
_CSS_EXTENSIONS = frozenset({".css"})
_HTML_EXTENSIONS = frozenset({".html", ".htm"})
_WEB_EXTENSIONS = _JS_EXTENSIONS | _JSX_EXTENSIONS | _TS_EXTENSIONS | _CSS_EXTENSIONS | _HTML_EXTENSIONS
_C_SOURCE_EXTENSIONS = frozenset({".c"})
_CPP_SOURCE_EXTENSIONS = frozenset({".cc", ".cpp", ".cxx"})
_C_CPP_HEADER_EXTENSIONS = frozenset({".h", ".hh", ".hpp", ".hxx"})
_C_CPP_EXTENSIONS = _C_SOURCE_EXTENSIONS | _CPP_SOURCE_EXTENSIONS | _C_CPP_HEADER_EXTENSIONS
_JAVA_EXTENSIONS = frozenset({".java"})
_RUST_EXTENSIONS = frozenset({".rs"})

_BUILTIN_NAMES = frozenset(dir(builtins)) | frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__cached__",
        "__annotations__",
        "__builtins__",
    }
)


@dataclass(frozen=True, slots=True)
class VerifierConfig:
    """Configuration controlling per-turn syntax and static analysis checks."""

    run_syntax: bool = True
    lint_command: str | None = None
    auto_detect: bool = True
    command_timeout: float = 60.0


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of per-turn code verification checks."""

    passed: bool
    summary: str
    diagnostics: str = ""
    syntax_errors: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()


def _system_path_excluding_agent_venv() -> str:
    """Return ``PATH`` without the agent process's own virtualenv bin directory."""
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
    kept = [
        entry
        for entry in raw_path.split(os.pathsep)
        if entry and os.path.normpath(entry) not in excluded
    ]
    return os.pathsep.join(kept)


def _find_tool(
    name: str,
    workspace_root: Path | None = None,
    *,
    allow_agent_venv_fallback: bool = True,
) -> str | None:
    """Locate a tool binary, preferring workspace bins over system PATH."""
    bin_dirname = "Scripts" if os.name == "nt" else "bin"
    if workspace_root is not None:
        for venv_name in (".venv", "venv", ".env"):
            venv_bin = workspace_root / venv_name / bin_dirname
            if venv_bin.is_dir():
                hit = shutil.which(name, path=str(venv_bin))
                if hit:
                    return hit
        node_bin = workspace_root / "node_modules" / ".bin"
        if node_bin.is_dir():
            hit = shutil.which(name, path=str(node_bin))
            if hit:
                return hit

    system_hit = shutil.which(name, path=_system_path_excluding_agent_venv())
    if system_hit:
        return system_hit

    if allow_agent_venv_fallback:
        agent_bin = Path(sys.executable).parent
        hit = shutil.which(name, path=str(agent_bin))
        if hit:
            return hit
    return None


def _has_ruff_config(workspace_root: Path) -> bool:
    if (workspace_root / "ruff.toml").is_file() or (workspace_root / ".ruff.toml").is_file():
        return True
    pyproject = workspace_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            return "[tool.ruff" in pyproject.read_text(encoding="utf-8")
        except OSError:
            return False
    return False


def _has_biome_config(workspace_root: Path) -> bool:
    return (workspace_root / "biome.json").is_file() or (workspace_root / "biome.jsonc").is_file()


def _has_eslint_config(workspace_root: Path) -> bool:
    for name in (
        "eslint.config.js",
        "eslint.config.mjs",
        "eslint.config.cjs",
        "eslint.config.ts",
        ".eslintrc",
        ".eslintrc.js",
        ".eslintrc.cjs",
        ".eslintrc.json",
        ".eslintrc.yml",
        ".eslintrc.yaml",
    ):
        if (workspace_root / name).is_file():
            return True
    return False


def _has_stylelint_config(workspace_root: Path) -> bool:
    for name in (
        "stylelint.config.js",
        "stylelint.config.mjs",
        "stylelint.config.cjs",
        ".stylelintrc",
        ".stylelintrc.json",
        ".stylelintrc.yml",
        ".stylelintrc.yaml",
        ".stylelintrc.js",
    ):
        if (workspace_root / name).is_file():
            return True
    return False


def _find_compile_commands_dir(workspace_root: Path) -> Path | None:
    for candidate in (workspace_root, workspace_root / "build", workspace_root / "out"):
        if (candidate / "compile_commands.json").is_file():
            return candidate
    return None


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_pattern_names(pattern: ast.AST, out: set[str]) -> None:
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            out.add(pattern.name)
        if pattern.pattern is not None:
            _collect_pattern_names(pattern.pattern, out)
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name:
            out.add(pattern.name)
    elif isinstance(pattern, ast.MatchSequence):
        for sub in pattern.patterns:
            _collect_pattern_names(sub, out)
    elif isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            out.add(pattern.rest)
        for sub in pattern.patterns:
            _collect_pattern_names(sub, out)
    elif isinstance(pattern, ast.MatchClass):
        for sub in pattern.patterns:
            _collect_pattern_names(sub, out)
        for sub in pattern.kwd_patterns:
            _collect_pattern_names(sub, out)
    elif isinstance(pattern, ast.MatchOr):
        for sub in pattern.patterns:
            _collect_pattern_names(sub, out)


def _collect_scope_bindings(stmts: Sequence[ast.stmt]) -> tuple[set[str], bool]:
    """Collect names bound directly in a scope without entering nested defs/classes."""
    bound: set[str] = set()
    has_star_import = False

    def _walk_stmt(node: ast.stmt) -> None:
        nonlocal has_star_import
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star_import = True
                else:
                    bound.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _collect_target_names(target, bound)
        elif isinstance(node, ast.AnnAssign):
            _collect_target_names(node.target, bound)
        elif isinstance(node, ast.AugAssign):
            _collect_target_names(node.target, bound)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_target_names(node.target, bound)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_target_names(item.optional_vars, bound)
        elif isinstance(node, ast.Try):
            for handler in node.handlers:
                if handler.name:
                    bound.add(handler.name)
        elif hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            for handler in node.handlers:
                if handler.name:
                    bound.add(handler.name)
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            if isinstance(node.name, ast.Name):
                bound.add(node.name.id)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            for case in node.cases:
                _collect_pattern_names(case.pattern, bound)

        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                _walk_stmt(child)
            elif isinstance(child, ast.ExceptHandler):
                if child.name:
                    bound.add(child.name)
                for sub in child.body:
                    _walk_stmt(sub)
            elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
                for sub in child.body:
                    _walk_stmt(sub)
            elif isinstance(child, ast.expr):
                _collect_walrus_in_expr(child, bound)

    def _collect_walrus_in_expr(expr: ast.expr, out: set[str]) -> None:
        if isinstance(expr, ast.NamedExpr):
            out.add(expr.target.id)
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, (ast.Lambda,)):
                continue
            if isinstance(child, ast.expr):
                _collect_walrus_in_expr(child, out)

    for stmt in stmts:
        _walk_stmt(stmt)
    return bound, has_star_import


def _arg_names(args: ast.arguments) -> set[str]:
    names: set[str] = set()
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.add(arg.arg)
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _type_param_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for tp in getattr(node, "type_params", ()) or ():
        name = getattr(tp, "name", None)
        if isinstance(name, str):
            names.add(name)
    return names


def _find_undefined_python_names(source: str, rel_display: str) -> list[str]:
    """Deterministic fallback check for undefined names (NameError / F821) without ruff."""
    tree = ast.parse(source, filename=rel_display)
    module_bindings, has_star_import = _collect_scope_bindings(tree.body)
    if has_star_import:
        return []

    errors: list[str] = []
    seen_errors: set[tuple[int, int, str]] = set()

    def _record(node: ast.Name) -> None:
        key = (node.lineno, node.col_offset + 1, node.id)
        if key in seen_errors:
            return
        seen_errors.add(key)
        errors.append(
            f"{rel_display}:{node.lineno}:{node.col_offset + 1}: "
            f"Undefined name '{node.id}' (F821)"
        )

    def _check_expr(expr: ast.AST, visible: set[str]) -> None:
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load) and expr.id not in visible:
                _record(expr)
            return

        if isinstance(expr, ast.Lambda):
            inner_visible = visible | _arg_names(expr.args)
            for d in (*expr.args.defaults, *expr.args.kw_defaults):
                if d is not None:
                    _check_expr(d, visible)
            _check_expr(expr.body, inner_visible)
            return

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_visible = set(visible)
            for gen in expr.generators:
                _check_expr(gen.iter, comp_visible)
                target_names: set[str] = set()
                _collect_target_names(gen.target, target_names)
                comp_visible |= target_names
                for cond in gen.ifs:
                    _check_expr(cond, comp_visible)
            if isinstance(expr, ast.DictComp):
                _check_expr(expr.key, comp_visible)
                _check_expr(expr.value, comp_visible)
            else:
                _check_expr(expr.elt, comp_visible)
            return

        for child in ast.iter_child_nodes(expr):
            _check_expr(child, visible)

    def _check_stmt_list(
        stmts: Sequence[ast.stmt],
        visible: set[str],
        lexical_enclosing: set[str],
    ) -> None:
        for stmt in stmts:
            _check_stmt(stmt, visible, lexical_enclosing)

    def _check_stmt(
        node: ast.stmt,
        visible: set[str],
        lexical_enclosing: set[str],
    ) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tp_names = _type_param_names(node)
            outer_with_tp = visible | tp_names
            for dec in node.decorator_list:
                _check_expr(dec, visible)
            for d in (*node.args.defaults, *node.args.kw_defaults):
                if d is not None:
                    _check_expr(d, visible)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                node.args.vararg,
                node.args.kwarg,
            ):
                if arg is not None and arg.annotation is not None:
                    _check_expr(arg.annotation, outer_with_tp)
            if node.returns is not None:
                _check_expr(node.returns, outer_with_tp)

            fn_bindings, fn_star = _collect_scope_bindings(node.body)
            if fn_star:
                return
            fn_visible = lexical_enclosing | tp_names | _arg_names(node.args) | fn_bindings
            _check_stmt_list(node.body, fn_visible, fn_visible)
            return

        if isinstance(node, ast.ClassDef):
            tp_names = _type_param_names(node)
            outer_with_tp = visible | tp_names
            for dec in node.decorator_list:
                _check_expr(dec, visible)
            for base in node.bases:
                _check_expr(base, outer_with_tp)
            for kw in node.keywords:
                _check_expr(kw.value, outer_with_tp)

            cls_bindings, cls_star = _collect_scope_bindings(node.body)
            if cls_star:
                return
            cls_body_visible = visible | tp_names | cls_bindings
            _check_stmt_list(node.body, cls_body_visible, lexical_enclosing | tp_names)
            return

        if isinstance(node, ast.Try):
            _check_stmt_list(node.body, visible, lexical_enclosing)
            for handler in node.handlers:
                if handler.type is not None:
                    _check_expr(handler.type, visible)
                _check_stmt_list(handler.body, visible, lexical_enclosing)
            _check_stmt_list(node.orelse, visible, lexical_enclosing)
            _check_stmt_list(node.finalbody, visible, lexical_enclosing)
            return

        if hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            _check_stmt_list(node.body, visible, lexical_enclosing)
            for handler in node.handlers:
                if handler.type is not None:
                    _check_expr(handler.type, visible)
                _check_stmt_list(handler.body, visible, lexical_enclosing)
            _check_stmt_list(node.orelse, visible, lexical_enclosing)
            _check_stmt_list(node.finalbody, visible, lexical_enclosing)
            return

        if hasattr(ast, "Match") and isinstance(node, ast.Match):
            _check_expr(node.subject, visible)
            for case in node.cases:
                if case.guard is not None:
                    _check_expr(case.guard, visible)
                _check_stmt_list(case.body, visible, lexical_enclosing)
            return

        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                _check_stmt(child, visible, lexical_enclosing)
            elif isinstance(child, ast.expr):
                _check_expr(child, visible)
            elif isinstance(child, ast.withitem):
                _check_expr(child.context_expr, visible)
                if child.optional_vars is not None:
                    _check_expr(child.optional_vars, visible)

    top_visible = _BUILTIN_NAMES | module_bindings
    _check_stmt_list(tree.body, top_visible, top_visible)
    return errors


class WorkspaceVerifier:
    """Runs per-turn syntax and static analysis checks on modified/created code files."""

    def __init__(
        self,
        workspace_root: str | Path,
        decider_pipeline: DeciderPipeline,
        *,
        config: VerifierConfig | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).expanduser().resolve()
        self.decider_pipeline = decider_pipeline
        self.config = config or VerifierConfig()
        self.stop_event = stop_event

    def _rel_display(self, path: Path) -> str:
        try:
            return path.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return str(path)

    def verify(self, touched_paths: Sequence[str]) -> VerificationResult:
        """Verify code files created or modified during the current step."""
        supported_exts = set(get_supported_extensions())
        code_paths: list[Path] = []
        seen: set[Path] = set()

        for raw in touched_paths:
            resolved = Path(raw).expanduser().resolve()
            if (
                resolved.is_file()
                and resolved.suffix.lower() in supported_exts
                and resolved not in seen
            ):
                seen.add(resolved)
                code_paths.append(resolved)

        if not code_paths:
            return VerificationResult(passed=True, summary="No modified code files to verify.")

        failures: list[str] = []
        failing_checks: list[str] = []
        syntax_errors: list[str] = []
        broken_paths: set[Path] = set()
        checks: list[str] = []
        skipped_notes: list[str] = []

        if self.config.run_syntax:
            syntax_errors, broken_paths = self._check_syntax(code_paths)
            checks.append(f"syntax ({len(code_paths)} file(s))")
            if syntax_errors:
                failures.append("[Syntax / Parse Errors]\n" + "\n".join(syntax_errors))
                failing_checks.append("syntax")

        with tempfile.TemporaryDirectory(prefix="agent_verify_") as tmp_dir:
            lint_cmds, skipped_notes = self._resolve_analysis_commands(
                code_paths,
                broken_paths=broken_paths,
                temp_dir=Path(tmp_dir),
            )
            for label, cmd in lint_cmds:
                checks.append(label)
                ok, out = self._run_distilled_command(
                    label,
                    cmd,
                    timeout=self.config.command_timeout,
                )
                if not ok:
                    failures.append(out)
                    if label not in failing_checks:
                        failing_checks.append(label)

        valid_py_files = [
            p for p in code_paths if p.suffix.lower() in _PY_EXTENSIONS and p not in broken_paths
        ]
        if (
            self.config.auto_detect
            and not self.config.lint_command
            and valid_py_files
            and _find_tool("ruff", self.workspace_root) is None
        ):
            checks.append("python ast (F821)")
            py_name_errors: list[str] = []
            for py_path in valid_py_files:
                try:
                    src = py_path.read_text(encoding="utf-8")
                    py_name_errors.extend(
                        _find_undefined_python_names(src, self._rel_display(py_path))
                    )
                except (SyntaxError, UnicodeDecodeError, OSError):
                    continue
            if py_name_errors:
                failures.append(
                    "[Static Analysis (Python Undefined Names)]\n" + "\n".join(py_name_errors)
                )
                if "python ast (F821)" not in failing_checks:
                    failing_checks.append("python ast (F821)")

        if failures:
            diagnostics = "\n\n".join(failures)
            return VerificationResult(
                passed=False,
                summary=(
                    "Verification failed ("
                    + ", ".join(failing_checks or ["unknown check"])
                    + ")."
                ),
                diagnostics=diagnostics,
                syntax_errors=tuple(syntax_errors),
                checks=tuple(checks),
            )

        check_text = ", ".join(checks) if checks else "no checks available"
        summary = f"Verification passed ({check_text})."
        if skipped_notes:
            summary = f"{summary} Skipped: {'; '.join(skipped_notes)}."
        return VerificationResult(
            passed=True,
            summary=summary,
            checks=tuple(checks),
        )

    def _check_syntax(self, paths: Sequence[Path]) -> tuple[list[str], set[Path]]:
        supported_exts = set(get_supported_extensions())
        errors: list[str] = []
        broken_paths: set[Path] = set()

        for path in paths:
            ext = path.suffix.lower()
            rel = self._rel_display(path)

            if ext in _PY_EXTENSIONS:
                try:
                    source = path.read_text(encoding="utf-8")
                    ast.parse(source, filename=rel)
                except SyntaxError as exc:
                    broken_paths.add(path)
                    msg = f"{rel}:{exc.lineno or 0}:{exc.offset or 0}: SyntaxError: {exc.msg}"
                    lines = source.splitlines()
                    if exc.lineno and 1 <= exc.lineno <= len(lines):
                        msg += f"\n  {exc.lineno}: {lines[exc.lineno - 1]}"
                    errors.append(msg)
                except (UnicodeDecodeError, OSError) as exc:
                    broken_paths.add(path)
                    errors.append(f"{rel}: Read/decode error: {exc}")
                continue

            if ext in supported_exts:
                try:
                    table = extract_symbol_table(path)
                    if table.parse_errors:
                        broken_paths.add(path)
                        errors.append(f"{rel}: Tree-sitter reported syntax parse errors.")
                except (SymbolExtractorError, UnicodeDecodeError, OSError) as exc:
                    broken_paths.add(path)
                    errors.append(f"{rel}: Parse error: {exc}")

        return errors, broken_paths

    def _resolve_analysis_commands(
        self,
        paths: Sequence[Path],
        *,
        broken_paths: set[Path],
        temp_dir: Path,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        if self.config.lint_command:
            return [("custom lint", self.config.lint_command)], []
        if not self.config.auto_detect:
            return [], []

        commands: list[tuple[str, str]] = []
        skipped: list[str] = []

        # 1. Python: ruff + typechecker (pyright / mypy).
        py_files = [p for p in paths if p.suffix.lower() in _PY_EXTENSIONS and p not in broken_paths]
        if py_files:
            quoted_py = " ".join(shlex.quote(str(p)) for p in py_files)
            ruff_bin = _find_tool("ruff", self.workspace_root)
            if ruff_bin:
                if _has_ruff_config(self.workspace_root):
                    commands.append(("ruff", f"{shlex.quote(ruff_bin)} check {quoted_py}"))
                else:
                    commands.append(
                        ("ruff", f"{shlex.quote(ruff_bin)} check --select E9,F,B {quoted_py}")
                    )

            pyright_bin = _find_tool("pyright", self.workspace_root)
            mypy_bin = _find_tool("mypy", self.workspace_root) if not pyright_bin else None
            if pyright_bin:
                commands.append(("pyright", f"{shlex.quote(pyright_bin)} {quoted_py}"))
            elif mypy_bin:
                commands.append(
                    (
                        "mypy",
                        f"{shlex.quote(mypy_bin)} --ignore-missing-imports --no-error-summary {quoted_py}",
                    )
                )
            else:
                skipped.append("Python typecheck (pyright/mypy not installed)")

        # 2. Web stack (JS, JSX, TS, TSX, CSS, HTML): Biome + fallbacks + tsc.
        web_files = [p for p in paths if p.suffix.lower() in _WEB_EXTENSIONS and p not in broken_paths]
        if web_files:
            biome_bin = _find_tool("biome", self.workspace_root)
            js_files = [p for p in web_files if p.suffix.lower() in _JS_EXTENSIONS]
            jsx_files = [p for p in web_files if p.suffix.lower() in _JSX_EXTENSIONS]
            ts_files = [p for p in web_files if p.suffix.lower() in _TS_EXTENSIONS]
            css_files = [p for p in web_files if p.suffix.lower() in _CSS_EXTENSIONS]
            html_files = [p for p in web_files if p.suffix.lower() in _HTML_EXTENSIONS]

            if biome_bin:
                quoted_web = " ".join(shlex.quote(str(p)) for p in web_files)
                diag_flag = "" if _has_biome_config(self.workspace_root) else " --diagnostic-level=error"
                commands.append(
                    (
                        "biome",
                        f"{shlex.quote(biome_bin)} lint --files-ignore-unknown=true "
                        f"--no-errors-on-unmatched{diag_flag} {quoted_web}",
                    )
                )
            else:
                if js_files:
                    node_bin = _find_tool("node", self.workspace_root, allow_agent_venv_fallback=False)
                    if node_bin:
                        for js_path in js_files:
                            commands.append(
                                (
                                    f"node --check ({self._rel_display(js_path)})",
                                    f"{shlex.quote(node_bin)} --check {shlex.quote(str(js_path))}",
                                )
                            )
                js_ts_files = js_files + jsx_files + ts_files
                if js_ts_files:
                    eslint_bin = _find_tool("eslint", self.workspace_root)
                    if eslint_bin and _has_eslint_config(self.workspace_root):
                        quoted_jsts = " ".join(shlex.quote(str(p)) for p in js_ts_files)
                        commands.append(("eslint", f"{shlex.quote(eslint_bin)} --quiet {quoted_jsts}"))
                    elif jsx_files or (js_files and _find_tool("node", self.workspace_root, allow_agent_venv_fallback=False) is None):
                        skipped.append("JS/JSX lint (biome/eslint not configured)")
                if css_files:
                    stylelint_bin = _find_tool("stylelint", self.workspace_root)
                    if stylelint_bin and _has_stylelint_config(self.workspace_root):
                        quoted_css = " ".join(shlex.quote(str(p)) for p in css_files)
                        commands.append(("stylelint", f"{shlex.quote(stylelint_bin)} {quoted_css}"))
                    else:
                        skipped.append("CSS static lint (biome/stylelint not installed)")
                if html_files:
                    skipped.append("HTML static lint (biome not installed)")

            if ts_files:
                tsc_bin = _find_tool("tsc", self.workspace_root)
                if tsc_bin and (self.workspace_root / "tsconfig.json").is_file():
                    commands.append(("tsc", f"{shlex.quote(tsc_bin)} --noEmit"))
                else:
                    skipped.append("TypeScript typecheck (tsc/tsconfig.json unavailable)")

        # 3. Rust: cargo clippy / cargo check / rustc standalone.
        rs_files = [p for p in paths if p.suffix.lower() in _RUST_EXTENSIONS and p not in broken_paths]
        if rs_files:
            if (self.workspace_root / "Cargo.toml").is_file():
                cargo_bin = _find_tool("cargo", self.workspace_root, allow_agent_venv_fallback=False)
                if cargo_bin:
                    has_clippy = (
                        _find_tool("cargo-clippy", self.workspace_root, allow_agent_venv_fallback=False)
                        is not None
                    )
                    if has_clippy:
                        commands.append(
                            (
                                "cargo clippy",
                                f"{shlex.quote(cargo_bin)} clippy --no-deps --quiet",
                            )
                        )
                    else:
                        commands.append(("cargo check", f"{shlex.quote(cargo_bin)} check --quiet"))
                else:
                    skipped.append("Rust check (cargo not installed)")
            else:
                rustc_bin = _find_tool("rustc", self.workspace_root, allow_agent_venv_fallback=False)
                if rustc_bin:
                    for rs_path in rs_files:
                        commands.append(
                            (
                                f"rustc ({self._rel_display(rs_path)})",
                                f"{shlex.quote(rustc_bin)} --crate-type=lib --emit=metadata "
                                f"--out-dir {shlex.quote(str(temp_dir))} {shlex.quote(str(rs_path))}",
                            )
                        )
                else:
                    skipped.append("Rust static check (rustc not installed)")

        # 4. C / C++: compiler syntax/type checks + cppcheck / clang-tidy.
        c_cpp_files = [p for p in paths if p.suffix.lower() in _C_CPP_EXTENSIONS and p not in broken_paths]
        if c_cpp_files:
            c_sources = [p for p in c_cpp_files if p.suffix.lower() in _C_SOURCE_EXTENSIONS]
            cpp_sources = [p for p in c_cpp_files if p.suffix.lower() in _CPP_SOURCE_EXTENSIONS]
            inc_flag = f"-I {shlex.quote(str(self.workspace_root))}"

            if c_sources:
                cc_bin = (
                    _find_tool("clang", self.workspace_root, allow_agent_venv_fallback=False)
                    or _find_tool("gcc", self.workspace_root, allow_agent_venv_fallback=False)
                    or _find_tool("cc", self.workspace_root, allow_agent_venv_fallback=False)
                )
                if cc_bin:
                    quoted_c = " ".join(shlex.quote(str(p)) for p in c_sources)
                    commands.append(
                        ("c syntax/type", f"{shlex.quote(cc_bin)} -fsyntax-only -Wall -Wextra {inc_flag} {quoted_c}")
                    )
                else:
                    skipped.append("C compiler check (clang/gcc not installed)")

            if cpp_sources:
                cxx_bin = (
                    _find_tool("clang++", self.workspace_root, allow_agent_venv_fallback=False)
                    or _find_tool("g++", self.workspace_root, allow_agent_venv_fallback=False)
                    or _find_tool("c++", self.workspace_root, allow_agent_venv_fallback=False)
                )
                if cxx_bin:
                    quoted_cpp = " ".join(shlex.quote(str(p)) for p in cpp_sources)
                    commands.append(
                        (
                            "c++ syntax/type",
                            f"{shlex.quote(cxx_bin)} -fsyntax-only -Wall -Wextra {inc_flag} {quoted_cpp}",
                        )
                    )
                else:
                    skipped.append("C++ compiler check (clang++/g++ not installed)")

            cppcheck_bin = _find_tool("cppcheck", self.workspace_root, allow_agent_venv_fallback=False)
            if cppcheck_bin:
                quoted_all_c = " ".join(shlex.quote(str(p)) for p in c_cpp_files)
                commands.append(
                    (
                        "cppcheck",
                        f"{shlex.quote(cppcheck_bin)} --enable=warning,portability --error-exitcode=1 --quiet {quoted_all_c}",
                    )
                )
            else:
                tidy_bin = _find_tool("clang-tidy", self.workspace_root, allow_agent_venv_fallback=False)
                cc_dir = _find_compile_commands_dir(self.workspace_root)
                tidy_targets = c_sources + cpp_sources
                if tidy_bin and cc_dir and tidy_targets:
                    quoted_tidy = " ".join(shlex.quote(str(p)) for p in tidy_targets)
                    commands.append(
                        ("clang-tidy", f"{shlex.quote(tidy_bin)} -p {shlex.quote(str(cc_dir))} {quoted_tidy}")
                    )
                elif not c_sources and not cpp_sources:
                    skipped.append("C/C++ header static lint (cppcheck not installed)")

        # 5. Java: javac -Xlint:all into temp dir.
        java_files = [p for p in paths if p.suffix.lower() in _JAVA_EXTENSIONS and p not in broken_paths]
        if java_files:
            javac_bin = _find_tool("javac", self.workspace_root, allow_agent_venv_fallback=False)
            if javac_bin:
                java_out = temp_dir / "java_classes"
                java_out.mkdir(parents=True, exist_ok=True)
                quoted_java = " ".join(shlex.quote(str(p)) for p in java_files)
                commands.append(
                    (
                        "javac",
                        f"{shlex.quote(javac_bin)} -Xlint:all -proc:none "
                        f"-sourcepath {shlex.quote(str(self.workspace_root))} "
                        f"-d {shlex.quote(str(java_out))} {quoted_java}",
                    )
                )
            else:
                skipped.append("Java static check (javac not installed)")

        return commands, skipped

    def _run_distilled_command(
        self,
        label: str,
        command: str,
        *,
        timeout: float,
    ) -> tuple[bool, str]:
        raw = execute_command(
            command=command,
            timeout=timeout,
            cwd=str(self.workspace_root),
            stop_event=self.stop_event,
        )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return False, f"[{label}] Invalid JSON output from command {command!r}: {raw}"

        exit_code = payload.get("exit_code")
        if payload.get("success") is True:
            return True, ""

        distilled = self.decider_pipeline.distill_terminal_output(
            stdout=str(payload.get("stdout", "")),
            stderr=str(payload.get("stderr", "")),
            exit_code=exit_code,
            command=command,
        )
        err = payload.get("error", f"exit_code={exit_code}")
        header = f"[{label} failed: {command}] ({err})"
        return False, f"{header}\n{distilled}".strip()