"""Base Tree-sitter extractor interface and extension-to-extractor registry."""

from __future__ import annotations

import importlib
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from tree_sitter import Language, Node

from .models import (
    ClassEntry,
    CodeSymbolTable,
    CssSymbolTable,
    HtmlNodeEntry,
    HtmlSymbolTable,
    ResolvedSymbol,
    SymbolSpan,
    SymbolTable,
    UnsupportedLanguageError,
)


class BaseExtractor(ABC):
    """Abstract base class for language-specific Tree-sitter symbol extractors."""

    language_name: str = ""
    extensions: tuple[str, ...] = ()

    @classmethod
    @abstractmethod
    def get_tree_sitter_language(cls) -> Language:
        """Return the Tree-sitter ``Language`` grammar for this extractor."""

    @abstractmethod
    def extract(
        self,
        root: Node,
        source_bytes: bytes,
        file_path: str,
        *,
        line_count: int,
        token_count: int,
    ) -> SymbolTable:
        """Extract symbols from ``root`` into a language-appropriate symbol table."""

    @staticmethod
    def node_text(node: Node | None, source_bytes: bytes) -> str:
        """Decode the raw UTF-8 source slice of a Tree-sitter node."""
        if node is None:
            return ""
        return source_bytes[node.start_byte : node.end_byte].decode(
            "utf-8", errors="replace"
        )

    @staticmethod
    def node_span(node: Node, *, decl_node: Node | None = None) -> SymbolSpan:
        """Build a 1-based ``SymbolSpan`` from a Tree-sitter node."""
        start_line = node.start_point.row + 1
        end_row = node.end_point.row
        if node.end_point.column == 0 and end_row > node.start_point.row:
            end_line = end_row
        else:
            end_line = end_row + 1

        decl_start_byte = decl_node.start_byte if decl_node is not None else None
        decl_start_line = (decl_node.start_point.row + 1) if decl_node is not None else None

        return SymbolSpan(
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            start_line=start_line,
            end_line=end_line,
            decl_start_byte=decl_start_byte,
            decl_start_line=decl_start_line,
        )

    @staticmethod
    def named_children(node: Node) -> list[Node]:
        """Return only named child nodes."""
        return [child for child in node.children if child.is_named]

    @staticmethod
    def collapse_ws(text: str) -> str:
        """Normalize internal whitespace and newlines to single spaces."""
        return " ".join(text.split())

    def collect_resolved_symbols(self, table: SymbolTable) -> list[ResolvedSymbol]:
        """Flatten a symbol table into lookup entries for ``get_symbol_code``."""
        if isinstance(table, CodeSymbolTable):
            return self._collect_code_symbols(table)
        if isinstance(table, CssSymbolTable):
            return self._collect_css_symbols(table)
        if isinstance(table, HtmlSymbolTable):
            return self._collect_html_symbols(table)
        return []

    def _collect_code_symbols(self, table: CodeSymbolTable) -> list[ResolvedSymbol]:
        results: list[ResolvedSymbol] = []

        for typ in table.types:
            if typ.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=typ.name,
                        qualified_name=typ.name,
                        kind=typ.kind,
                        span=typ.span,
                    )
                )

        for glb in table.globals:
            if glb.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=glb.name,
                        qualified_name=glb.name,
                        kind="global",
                        span=glb.span,
                    )
                )

        for fn in table.functions:
            if fn.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=fn.name,
                        qualified_name=fn.qualified_name,
                        kind="function",
                        span=fn.span,
                    )
                )

        def _walk_class(cls: ClassEntry) -> None:
            if cls.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=cls.name,
                        qualified_name=cls.qualified_name,
                        kind=cls.kind,
                        span=cls.span,
                    )
                )
            for fld in cls.fields:
                if fld.span is not None:
                    results.append(
                        ResolvedSymbol(
                            name=fld.name,
                            qualified_name=f"{cls.qualified_name}.{fld.name}",
                            kind="field",
                            span=fld.span,
                        )
                    )
            for method in cls.methods:
                if method.span is not None:
                    results.append(
                        ResolvedSymbol(
                            name=method.name,
                            qualified_name=method.qualified_name,
                            kind="method",
                            span=method.span,
                        )
                    )
            for nested in cls.nested_types:
                _walk_class(nested)

        for cls in table.classes:
            _walk_class(cls)

        return results

    def _collect_css_symbols(self, table: CssSymbolTable) -> list[ResolvedSymbol]:
        results: list[ResolvedSymbol] = []

        for at_rule in table.at_rules:
            results.append(
                ResolvedSymbol(
                    name=at_rule.text,
                    qualified_name=at_rule.text,
                    kind="at_rule",
                    span=at_rule.span,
                )
            )

        for var in table.variables:
            if var.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=var.name,
                        qualified_name=f"{var.scope} > {var.name}",
                        kind="css_variable",
                        span=var.span,
                    )
                )

        for kf in table.keyframes:
            if kf.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=kf.name,
                        qualified_name=f"@keyframes {kf.name}",
                        kind="keyframes",
                        span=kf.span,
                    )
                )

        for rule in table.rules:
            if rule.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=rule.selector,
                        qualified_name=rule.qualified_selector,
                        kind="css_rule",
                        span=rule.span,
                    )
                )

        for media in table.media_blocks:
            if media.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=media.query,
                        qualified_name=media.query,
                        kind="css_media",
                        span=media.span,
                    )
                )
            for rule in media.rules:
                if rule.span is not None:
                    results.append(
                        ResolvedSymbol(
                            name=rule.selector,
                            qualified_name=rule.qualified_selector,
                            kind="css_rule",
                            span=rule.span,
                        )
                    )

        return results

    def _collect_html_symbols(self, table: HtmlSymbolTable) -> list[ResolvedSymbol]:
        results: list[ResolvedSymbol] = []

        if table.head_span is not None:
            results.append(
                ResolvedSymbol(
                    name="head",
                    qualified_name="head",
                    kind="html_head",
                    span=table.head_span,
                )
            )

        def _walk_html(nodes: Iterable[HtmlNodeEntry]) -> None:
            for node in nodes:
                if node.span is not None:
                    primary = f"#{node.element_id}" if node.element_id else node.tag
                    results.append(
                        ResolvedSymbol(
                            name=primary,
                            qualified_name=node.lookup_key or primary,
                            kind="html_node",
                            span=node.span,
                        )
                    )
                    if node.element_id:
                        tag_id = f"{node.tag}#{node.element_id}"
                        if tag_id != (node.lookup_key or primary):
                            results.append(
                                ResolvedSymbol(
                                    name=tag_id,
                                    qualified_name=tag_id,
                                    kind="html_node",
                                    span=node.span,
                                )
                            )
                _walk_html(node.children)

        _walk_html(table.nodes)

        for block in table.embedded_blocks:
            if block.span is not None:
                results.append(
                    ResolvedSymbol(
                        name=block.label,
                        qualified_name=block.label,
                        kind=f"html_{block.kind}",
                        span=block.span,
                    )
                )
                elem_id = block.attrs.get("id", "")
                if elem_id:
                    results.append(
                        ResolvedSymbol(
                            name=f"#{elem_id}",
                            qualified_name=f"{block.kind}#{elem_id}",
                            kind=f"html_{block.kind}",
                            span=block.span,
                        )
                    )

        return results


_EXTENSION_SPECS: dict[str, tuple[str, str]] = {
    ".py": ("extractor_python", "PythonExtractor"),
    ".pyi": ("extractor_python", "PythonExtractor"),
    ".cpp": ("extractor_cpp", "CppExtractor"),
    ".cc": ("extractor_cpp", "CppExtractor"),
    ".cxx": ("extractor_cpp", "CppExtractor"),
    ".hpp": ("extractor_cpp", "CppExtractor"),
    ".hh": ("extractor_cpp", "CppExtractor"),
    ".hxx": ("extractor_cpp", "CppExtractor"),
    ".h": ("extractor_cpp", "CppExtractor"),
    ".java": ("extractor_java", "JavaExtractor"),
    ".rs": ("extractor_rust", "RustExtractor"),
    ".js": ("extractor_javascript_ts", "JavaScriptExtractor"),
    ".mjs": ("extractor_javascript_ts", "JavaScriptExtractor"),
    ".cjs": ("extractor_javascript_ts", "JavaScriptExtractor"),
    ".jsx": ("extractor_javascript_ts", "JavaScriptExtractor"),
    ".ts": ("extractor_javascript_ts", "TypeScriptExtractor"),
    ".mts": ("extractor_javascript_ts", "TypeScriptExtractor"),
    ".cts": ("extractor_javascript_ts", "TypeScriptExtractor"),
    ".tsx": ("extractor_javascript_ts", "TsxExtractor"),
    ".css": ("extractor_web", "CssExtractor"),
    ".html": ("extractor_web", "HtmlExtractor"),
    ".htm": ("extractor_web", "HtmlExtractor"),
}

_EXTRACTOR_CACHE: dict[tuple[str, str], BaseExtractor] = {}
_CACHE_LOCK = threading.Lock()


def get_supported_extensions() -> tuple[str, ...]:
    """Return all file extensions supported by registered extractors."""
    return tuple(sorted(_EXTENSION_SPECS.keys()))


def get_extractor_for_file(file_path: str | Path) -> BaseExtractor:
    """Resolve and cache the extractor matching ``file_path``'s extension."""
    ext = Path(file_path).suffix.lower()
    spec = _EXTENSION_SPECS.get(ext)
    if spec is None:
        raise UnsupportedLanguageError(str(file_path), ext)

    with _CACHE_LOCK:
        cached = _EXTRACTOR_CACHE.get(spec)
        if cached is not None:
            return cached

        module_name, class_name = spec
        module = importlib.import_module(f".{module_name}", package=__package__)
        extractor_cls = getattr(module, class_name)
        extractor = extractor_cls()
        _EXTRACTOR_CACHE[spec] = extractor
        return extractor


__all__ = [
    "BaseExtractor",
    "get_extractor_for_file",
    "get_supported_extensions",
]