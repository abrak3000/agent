"""Public interface stub for the ``symbol_extractor`` package.

Tree-sitter based symbol table and source-slice extractor supporting:
- Python (``.py``, ``.pyi``)
- C / C++ (``.cpp``, ``.cc``, ``.cxx``, ``.hpp``, ``.hh``, ``.hxx``, ``.h``)
- Java (``.java``)
- Rust (``.rs``)
- JavaScript / JSX / TypeScript / TSX (``.js``, ``.mjs``, ``.cjs``, ``.jsx``, ``.ts``, ``.mts``, ``.cts``, ``.tsx``)
- CSS (``.css``)
- HTML (``.html``, ``.htm``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

__all__ = [
    "CodeSymbolTable",
    "CssSymbolTable",
    "HtmlSymbolTable",
    "SymbolExtractorError",
    "SymbolNotFoundError",
    "SymbolSpan",
    "SymbolTable",
    "UnsupportedLanguageError",
    "extract_symbol_table",
    "get_supported_extensions",
    "get_symbol_code",
    "get_symbol_table",
]


class SymbolExtractorError(Exception):
    """Base exception for all symbol extractor errors."""


class UnsupportedLanguageError(SymbolExtractorError):
    """Raised when a file extension does not map to a supported Tree-sitter parser."""

    file_path: str
    extension: str

    def __init__(self, file_path: str, extension: str) -> None: ...


class SymbolNotFoundError(SymbolExtractorError):
    """Raised when a requested symbol cannot be located in a source file."""

    file_path: str
    symbol_name: str
    available_symbols: tuple[str, ...]

    def __init__(
        self,
        file_path: str,
        symbol_name: str,
        available_symbols: tuple[str, ...] = ...,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class SymbolSpan:
    """Byte and 1-based line coordinates for a syntactic construct."""

    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    decl_start_byte: int | None = None
    decl_start_line: int | None = None

    @property
    def line_range(self) -> str:
        """Compact 1-based line range label such as ``L12`` or ``L12-L45``."""
        ...

    def slice_bounds(self, *, include_decorators: bool = True) -> tuple[int, int]:
        """Return ``(start_byte, end_byte)`` respecting decorator/attribute inclusion."""
        ...


@dataclass(frozen=True, slots=True)
class ImportEntry:
    """Import, include, or module directive."""

    text: str
    span: SymbolSpan


@dataclass(frozen=True, slots=True)
class ExportEntry:
    """Module export declaration (primarily JS/TS)."""

    text: str
    span: SymbolSpan


@dataclass(frozen=True, slots=True)
class TypeAliasEntry:
    """Type alias, typedef, or using type definition."""

    name: str
    definition: str
    kind: str = "type"
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class GlobalEntry:
    """Top-level constant, variable, or preprocessor macro value."""

    name: str
    value: str
    type_annotation: str = ""
    modifiers: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class FunctionEntry:
    """Top-level function, method, or callable symbol."""

    name: str
    qualified_name: str
    params: str = ""
    return_type: str = ""
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class FieldEntry:
    """Class, struct, enum, or interface field/attribute."""

    name: str
    type_annotation: str = ""
    default_value: str = ""
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(slots=True)
class ClassEntry:
    """Class, struct, interface, enum, trait, union, or impl block."""

    name: str
    qualified_name: str
    kind: str = "class"
    bases: tuple[str, ...] = ()
    template_params: str = ""
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    fields: list[FieldEntry] = field(default_factory=list)
    methods: list[FunctionEntry] = field(default_factory=list)
    nested_types: list[ClassEntry] = field(default_factory=list)
    span: SymbolSpan | None = None


@dataclass(slots=True)
class CodeSymbolTable:
    """Extracted symbol structure for general-purpose programming languages."""

    file_path: str
    language: str
    line_count: int
    token_count: int
    namespace: str = ""
    imports: list[ImportEntry] = field(default_factory=list)
    exports: list[ExportEntry] = field(default_factory=list)
    types: list[TypeAliasEntry] = field(default_factory=list)
    globals: list[GlobalEntry] = field(default_factory=list)
    functions: list[FunctionEntry] = field(default_factory=list)
    classes: list[ClassEntry] = field(default_factory=list)
    parse_errors: bool = False


@dataclass(frozen=True, slots=True)
class CssVariableEntry:
    """CSS custom property declaration (``--variable-name``)."""

    name: str
    value: str
    scope: str = ":root"
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class CssRuleEntry:
    """CSS style rule with selector and declared property names."""

    selector: str
    qualified_selector: str
    properties: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class CssKeyframeEntry:
    """CSS ``@keyframes`` animation block."""

    name: str
    steps: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(slots=True)
class CssMediaBlockEntry:
    """CSS ``@media`` / ``@supports`` conditional block containing nested style rules."""

    query: str
    rules: list[CssRuleEntry] = field(default_factory=list)
    span: SymbolSpan | None = None


@dataclass(slots=True)
class CssSymbolTable:
    """Extracted symbol structure for CSS stylesheets."""

    file_path: str
    language: str = "css"
    line_count: int = 0
    token_count: int = 0
    at_rules: list[ImportEntry] = field(default_factory=list)
    variables: list[CssVariableEntry] = field(default_factory=list)
    keyframes: list[CssKeyframeEntry] = field(default_factory=list)
    rules: list[CssRuleEntry] = field(default_factory=list)
    media_blocks: list[CssMediaBlockEntry] = field(default_factory=list)
    parse_errors: bool = False


@dataclass(frozen=True, slots=True)
class HtmlHeadItem:
    """Metadata, title, link, base, or script entry extracted from ``<head>``."""

    kind: str
    summary: str
    span: SymbolSpan | None = None


@dataclass(slots=True)
class HtmlNodeEntry:
    """Structural DOM node captured in the HTML outline."""

    tag: str
    element_id: str = ""
    classes: tuple[str, ...] = ()
    key_attrs: dict[str, str] = field(default_factory=dict)
    lookup_key: str = ""
    children: list[HtmlNodeEntry] = field(default_factory=list)
    span: SymbolSpan | None = None


@dataclass(frozen=True, slots=True)
class HtmlEmbeddedBlock:
    """Inline ``<style>`` or ``<script>`` block inside an HTML document."""

    kind: str
    label: str
    attrs: dict[str, str] = field(default_factory=dict)
    preview: str = ""
    span: SymbolSpan | None = None


@dataclass(slots=True)
class HtmlSymbolTable:
    """Extracted symbol structure for HTML documents."""

    file_path: str
    language: str = "html"
    line_count: int = 0
    token_count: int = 0
    head_meta: list[HtmlHeadItem] = field(default_factory=list)
    head_span: SymbolSpan | None = None
    nodes: list[HtmlNodeEntry] = field(default_factory=list)
    embedded_blocks: list[HtmlEmbeddedBlock] = field(default_factory=list)
    parse_errors: bool = False


SymbolTable = CodeSymbolTable | CssSymbolTable | HtmlSymbolTable


def get_supported_extensions() -> tuple[str, ...]:
    """Return a sorted tuple of all supported lowercase file extensions."""
    ...


def extract_symbol_table(
    file_path: str | Path,
    *,
    token_counter: Callable[[str], int] | None = None,
) -> SymbolTable:
    """Parse ``file_path`` and return its structured ``SymbolTable`` model.

    Args:
        file_path: Path to the source file.
        token_counter: Optional ``(text) -> int`` callable for token counting.
            Defaults to the project's Gemma tokenizer counter.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        IsADirectoryError: If ``file_path`` is a directory.
        UnsupportedLanguageError: If the file extension is not supported.
    """
    ...


def get_symbol_table(
    file_path: str | Path,
    *,
    max_value_len: int = 60,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Return a compact, LLM-friendly text outline of ``file_path``.

    Includes file metadata (language, line count, token estimate), imports,
    types, globals, function/method names and return types (without parameter
    lists), classes/structs/traits/interfaces, CSS rules/variables/media blocks,
    or HTML structure and embedded blocks, along with ``L<line>`` / ``L<start>-<end>``
    line spans.

    Args:
        file_path: Path to the source file.
        max_value_len: Maximum character length for literal/type previews before
            truncating with ``[truncated Nc]``.
        token_counter: Optional custom ``(text) -> int`` token counter.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        IsADirectoryError: If ``file_path`` is a directory.
        UnsupportedLanguageError: If the file extension is not supported.
    """
    ...


def get_symbol_code(
    file_path: str | Path,
    symbol_name: str,
    *,
    include_decorators: bool = True,
) -> str:
    """Extract the exact source code of ``symbol_name`` from ``file_path``.

    Matches symbols by exact qualified name, short name, or dotted suffix.
    Supports:
    - Top-level names (e.g. ``calculate_vat``)
    - Qualified member names (e.g. ``BillingEngine.process_invoice`` or
      ``BillingEngine::process_invoice``)
    - CSS selectors and media-scoped rules (e.g. ``.card``,
      ``@media (max-width: 768px) > .card``)
    - HTML selectors/paths and embedded blocks (e.g. ``#pricing``,
      ``section#pricing``, ``main#app > section#pricing``, ``script[0]``)

    If multiple symbols match (e.g. overloaded methods or identical short names),
    returns all matches separated by ``--- Match i/N: ... ---`` headers.

    Args:
        file_path: Path to the source file.
        symbol_name: Symbol name, qualified path, or selector to extract.
        include_decorators: Whether to include leading decorators, attributes,
            or template prefixes in the returned slice.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        IsADirectoryError: If ``file_path`` is a directory.
        UnsupportedLanguageError: If the file extension is not supported.
        SymbolNotFoundError: If no matching symbol is found (includes available
            symbol names in the error message).
    """
    ...