"""Data models and exceptions for symbol extraction across supported languages."""

from __future__ import annotations

from dataclasses import dataclass, field


class SymbolExtractorError(Exception):
    """Base exception for all symbol extractor errors."""


class UnsupportedLanguageError(SymbolExtractorError):
    """Raised when a file extension does not map to a supported Tree-sitter parser."""

    def __init__(self, file_path: str, extension: str) -> None:
        self.file_path = file_path
        self.extension = extension
        ext_label = extension or "<none>"
        super().__init__(f"Unsupported file extension '{ext_label}' for file: {file_path}")


class SymbolNotFoundError(SymbolExtractorError):
    """Raised when a requested symbol cannot be located in a source file."""

    def __init__(
        self,
        file_path: str,
        symbol_name: str,
        available_symbols: tuple[str, ...] = (),
    ) -> None:
        self.file_path = file_path
        self.symbol_name = symbol_name
        self.available_symbols = available_symbols

        preview = ", ".join(available_symbols[:30])
        if len(available_symbols) > 30:
            preview = f"{preview}, ... (+{len(available_symbols) - 30} more)"
        hint = f" Available symbols: {preview}" if available_symbols else " No symbols found in file."
        super().__init__(f"Symbol '{symbol_name}' not found in '{file_path}'.{hint}")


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
        """Return a compact line range label such as ``L12`` or ``L12-L45``."""
        if self.start_line == self.end_line:
            return f"L{self.start_line}"
        return f"L{self.start_line}-L{self.end_line}"

    def slice_bounds(self, *, include_decorators: bool = True) -> tuple[int, int]:
        """Return ``(start_byte, end_byte)`` respecting decorator inclusion."""
        if not include_decorators and self.decl_start_byte is not None:
            return self.decl_start_byte, self.end_byte
        return self.start_byte, self.end_byte


@dataclass(frozen=True, slots=True)
class ResolvedSymbol:
    """Resolved target symbol used for extracting exact source slices."""

    name: str
    qualified_name: str
    kind: str
    span: SymbolSpan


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
    """Type alias, interface, enum, typedef, or macro type definition."""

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
    """Class, struct, or interface field/attribute."""

    name: str
    type_annotation: str = ""
    default_value: str = ""
    modifiers: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    span: SymbolSpan | None = None


@dataclass(slots=True)
class ClassEntry:
    """Class, struct, interface, enum, trait, namespace, or impl block."""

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
    """CSS ``@media`` conditional block containing nested style rules."""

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
    """Metadata, title, link, or script entry extracted from ``<head>``."""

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