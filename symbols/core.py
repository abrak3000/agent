"""Public entry points and symbol lookup engine for ``symbol_extractor``."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from tree_sitter import Language, Parser

from .extractors import BaseExtractor, get_extractor_for_file
from .formatter import format_symbol_table
from .models import ResolvedSymbol, SymbolNotFoundError, SymbolTable

try:
    from runtime.tokenizer import count_tokens as default_count_tokens
except ImportError:
    from runtime.tokenizer import count_tokens as default_count_tokens


_LANGUAGE_CACHE: dict[str, Language] = {}
_LANGUAGE_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


def _get_parser(extractor: BaseExtractor) -> Parser:
    """Return a thread-local Tree-sitter ``Parser`` configured for ``extractor``."""
    lang_key = extractor.language_name
    with _LANGUAGE_LOCK:
        language = _LANGUAGE_CACHE.get(lang_key)
        if language is None:
            language = extractor.get_tree_sitter_language()
            _LANGUAGE_CACHE[lang_key] = language

    parsers: dict[str, Parser] | None = getattr(_THREAD_LOCAL, "parsers", None)
    if parsers is None:
        parsers = {}
        _THREAD_LOCAL.parsers = parsers

    parser = parsers.get(lang_key)
    if parser is None:
        parser = Parser(language)
        parsers[lang_key] = parser
    return parser


def _read_source(file_path: str | Path) -> tuple[Path, bytes, str, int]:
    """Read a source file as raw bytes and UTF-8 text with line count."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file but received a directory: {path}")

    source_bytes = path.read_bytes()
    source_text = source_bytes.decode("utf-8", errors="replace")
    line_count = len(source_text.splitlines()) if source_text else 0
    return path, source_bytes, source_text, line_count


def _normalize_query(query: str) -> str:
    """Normalize whitespace and path separators in a symbol lookup query."""
    cleaned = " ".join(query.strip().split())
    if ">" in cleaned:
        cleaned = " > ".join(part.strip() for part in cleaned.split(">"))
    return cleaned


def _expand_leading_indent(source_bytes: bytes, start_byte: int) -> int:
    """Expand ``start_byte`` to the start of its line when preceded only by spaces/tabs."""
    if start_byte <= 0:
        return 0
    line_start = source_bytes.rfind(b"\n", 0, start_byte)
    line_start = 0 if line_start == -1 else line_start + 1
    prefix = source_bytes[line_start:start_byte]
    if prefix and all(ch in (ord(" "), ord("\t")) for ch in prefix):
        return line_start
    return start_byte


def _match_symbols(
    resolved: list[ResolvedSymbol],
    symbol_name: str,
) -> list[ResolvedSymbol]:
    """Resolve ``symbol_name`` against extracted symbols by specificity."""
    raw_query = _normalize_query(symbol_name)
    if not raw_query:
        return []

    dotted_query = raw_query.replace("::", ".") if "::" in raw_query else raw_query

    exact_qualified = [
        sym
        for sym in resolved
        if _normalize_query(sym.qualified_name) in (raw_query, dotted_query)
    ]
    if exact_qualified:
        return _dedupe_by_span(exact_qualified)

    exact_name = [
        sym
        for sym in resolved
        if _normalize_query(sym.name) in (raw_query, dotted_query)
    ]
    if exact_name:
        return _dedupe_by_span(exact_name)

    suffix = f".{dotted_query}"
    suffix_matches = [
        sym
        for sym in resolved
        if _normalize_query(sym.qualified_name).endswith(suffix)
    ]
    if suffix_matches:
        return _dedupe_by_span(suffix_matches)

    return []


def _dedupe_by_span(symbols: list[ResolvedSymbol]) -> list[ResolvedSymbol]:
    """Deduplicate matched symbols sharing identical byte spans."""
    seen: set[tuple[int, int]] = set()
    unique: list[ResolvedSymbol] = []
    for sym in symbols:
        key = (sym.span.start_byte, sym.span.end_byte)
        if key not in seen:
            seen.add(key)
            unique.append(sym)
    return unique


def _available_symbol_names(resolved: list[ResolvedSymbol]) -> tuple[str, ...]:
    """Return deduplicated symbol names for error reporting."""
    seen: set[str] = set()
    names: list[str] = []
    for sym in resolved:
        label = sym.qualified_name or sym.name
        if label and label not in seen:
            seen.add(label)
            names.append(label)
    return tuple(names)


def extract_symbol_table(
    file_path: str | Path,
    *,
    token_counter: Callable[[str], int] | None = None,
) -> SymbolTable:
    """Parse ``file_path`` and return its structured ``SymbolTable`` model."""
    path, source_bytes, source_text, line_count = _read_source(file_path)
    extractor = get_extractor_for_file(path)
    parser = _get_parser(extractor)
    tree = parser.parse(source_bytes)

    counter = token_counter if token_counter is not None else default_count_tokens
    token_count = counter(source_text) if source_text else 0

    return extractor.extract(
        tree.root_node,
        source_bytes,
        str(path),
        line_count=line_count,
        token_count=token_count,
    )


def get_symbol_table(
    file_path: str | Path,
    *,
    max_value_len: int = 60,
    token_counter: Callable[[str], int] | None = None,
) -> str:
    """Return a compact text symbol table for ``file_path`` without parameter lists.

    Args:
        file_path: Path to the source file.
        max_value_len: Maximum character length for literal/type previews before
            truncating with ``[truncated Nc]``.
        token_counter: Optional custom function ``(text) -> int``. Defaults to
            ``utils.tokenizer.count_tokens``.
    """
    table = extract_symbol_table(file_path, token_counter=token_counter)
    return format_symbol_table(table, max_value_len=max_value_len)


def get_symbol_code(
    file_path: str | Path,
    symbol_name: str,
    *,
    include_decorators: bool = True,
) -> str:
    """Extract the exact source code of ``symbol_name`` from ``file_path``.

    Supports top-level names (``calculate_vat``), dotted member names
    (``BillingEngine.process_invoice`` or ``BillingEngine::process_invoice``),
    CSS selectors (``.card``, ``@media (max-width: 768px) > .card``), and
    HTML selectors/paths (``#pricing``, ``main#app > section#pricing``).
    """
    path, source_bytes, _, _ = _read_source(file_path)
    extractor = get_extractor_for_file(path)
    parser = _get_parser(extractor)
    tree = parser.parse(source_bytes)

    table = extractor.extract(
        tree.root_node,
        source_bytes,
        str(path),
        line_count=0,
        token_count=0,
    )
    resolved = extractor.collect_resolved_symbols(table)
    matches = _match_symbols(resolved, symbol_name)
    if not matches:
        raise SymbolNotFoundError(
            str(path),
            symbol_name,
            available_symbols=_available_symbol_names(resolved),
        )

    if len(matches) == 1:
        start_byte, end_byte = matches[0].span.slice_bounds(
            include_decorators=include_decorators
        )
        start_byte = _expand_leading_indent(source_bytes, start_byte)
        return source_bytes[start_byte:end_byte].decode("utf-8", errors="replace").rstrip("\r\n")

    blocks: list[str] = []
    total = len(matches)
    for idx, sym in enumerate(matches, start=1):
        start_byte, end_byte = sym.span.slice_bounds(
            include_decorators=include_decorators
        )
        start_byte = _expand_leading_indent(source_bytes, start_byte)
        snippet = source_bytes[start_byte:end_byte].decode("utf-8", errors="replace").rstrip("\r\n")
        header = f"--- Match {idx}/{total}: {sym.kind} {sym.qualified_name} ({sym.span.line_range}) ---"
        blocks.append(f"{header}\n{snippet}")

    return "\n\n".join(blocks)