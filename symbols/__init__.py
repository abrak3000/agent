"""Tree-sitter based symbol table and symbol source extractor."""

from .core import extract_symbol_table, get_symbol_code, get_symbol_table
from .extractors import get_supported_extensions
from .models import (
    CodeSymbolTable,
    CssSymbolTable,
    HtmlSymbolTable,
    SymbolExtractorError,
    SymbolNotFoundError,
    SymbolSpan,
    SymbolTable,
    UnsupportedLanguageError,
)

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