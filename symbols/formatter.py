"""Compact text formatters for extracted symbol tables."""

from __future__ import annotations

from .models import (
    ClassEntry,
    CodeSymbolTable,
    CssSymbolTable,
    FieldEntry,
    FunctionEntry,
    HtmlNodeEntry,
    HtmlSymbolTable,
    SymbolSpan,
    SymbolTable,
)

_MAX_INLINE_ATTRS_LINE_LEN = 160
_MAX_CSS_RULE_PROPS = 6


def collapse_whitespace(text: str) -> str:
    """Collapse arbitrary whitespace and newlines into single spaces."""
    return " ".join(text.split())


def truncate_value(text: str, max_len: int = 60) -> str:
    """Collapse a value to a single line and truncate it if needed."""
    collapsed = collapse_whitespace(text).rstrip(";")
    if max_len <= 0 or len(collapsed) <= max_len:
        return collapsed
    return f"{collapsed[:max_len]} [truncated {len(collapsed)}c]"


def _compact_span(span: SymbolSpan | None) -> str:
    """Format a line span as ``L12`` or ``L12-45`` without extra punctuation."""
    if span is None:
        return ""
    if span.start_line == span.end_line:
        return f"L{span.start_line}"
    return f"L{span.start_line}-{span.end_line}"


def _compact_tags(decorators: tuple[str, ...]) -> str:
    if not decorators:
        return ""
    return f" [{', '.join(collapse_whitespace(d) for d in decorators)}]"


def _format_function_line(fn: FunctionEntry, *, indent: str) -> str:
    parts: list[str] = []
    if fn.modifiers:
        parts.append(" ".join(fn.modifiers))
    parts.append(fn.name)
    if fn.return_type:
        parts.append(f"-> {collapse_whitespace(fn.return_type)}")

    line = f"{indent}{' '.join(parts)}{_compact_tags(fn.decorators)}"
    span_str = _compact_span(fn.span)
    if span_str:
        line = f"{line} {span_str}"
    return line


def _format_field_token(fld: FieldEntry, *, max_value_len: int) -> str:
    parts: list[str] = []
    if fld.modifiers:
        parts.append(" ".join(fld.modifiers))

    name_part = fld.name
    if fld.type_annotation:
        name_part = f"{name_part}: {collapse_whitespace(fld.type_annotation)}"
    parts.append(name_part)

    if fld.default_value:
        val_cap = min(max_value_len, 40) if max_value_len > 0 else 40
        parts.append(f"= {truncate_value(fld.default_value, val_cap)}")

    token = " ".join(parts)
    if fld.decorators:
        token = f"{token}{_compact_tags(fld.decorators)}"
    return token


def _format_fields_compact(
    fields: list[FieldEntry],
    *,
    max_value_len: int,
    indent: str,
) -> list[str]:
    tokens = [_format_field_token(fld, max_value_len=max_value_len) for fld in fields]
    lines: list[str] = []
    current = f"{indent}attrs:"

    for idx, token in enumerate(tokens):
        sep = " " if current.endswith("attrs:") else ", "
        candidate = f"{current}{sep}{token}"
        if idx > 0 and len(candidate) > _MAX_INLINE_ATTRS_LINE_LEN and not current.endswith("attrs:"):
            lines.append(current)
            current = f"{indent}  {token}"
        else:
            current = candidate

    if not current.endswith("attrs:"):
        lines.append(current)
    return lines


def _format_class_block(
    cls: ClassEntry,
    *,
    max_value_len: int,
    indent_level: int = 1,
) -> list[str]:
    indent = "  " * indent_level
    sub_indent = "  " * (indent_level + 1)

    header_parts: list[str] = []
    if cls.modifiers:
        header_parts.append(" ".join(cls.modifiers))
    header_parts.append(cls.kind)

    name_part = cls.name
    if cls.template_params:
        name_part = f"{collapse_whitespace(cls.template_params)} {name_part}"
    if cls.bases:
        bases_str = ", ".join(collapse_whitespace(b) for b in cls.bases)
        name_part = f"{name_part}({bases_str})"
    header_parts.append(name_part)

    header = f"{indent}{' '.join(header_parts)}{_compact_tags(cls.decorators)}"
    span_str = _compact_span(cls.span)
    if span_str:
        header = f"{header} {span_str}"

    lines = [header]

    if cls.fields:
        lines.extend(
            _format_fields_compact(
                cls.fields,
                max_value_len=max_value_len,
                indent=sub_indent,
            )
        )

    for method in cls.methods:
        lines.append(_format_function_line(method, indent=sub_indent))

    for nested in cls.nested_types:
        lines.extend(
            _format_class_block(
                nested,
                max_value_len=max_value_len,
                indent_level=indent_level + 1,
            )
        )

    return lines


def _format_header(
    file_path: str,
    language: str,
    line_count: int,
    token_count: int,
    parse_errors: bool,
) -> str:
    err = " [parse_errors]" if parse_errors else ""
    return f"FILE: {file_path} [{language}] {line_count}L ~{token_count}t{err}"


def _format_code_table(table: CodeSymbolTable, *, max_value_len: int) -> str:
    lines = [
        _format_header(
            table.file_path,
            table.language,
            table.line_count,
            table.token_count,
            table.parse_errors,
        )
    ]

    if table.namespace:
        ns = collapse_whitespace(table.namespace).rstrip(";")
        if ns.startswith("package "):
            ns = ns[len("package ") :].strip()
        lines.append(f"NAMESPACE: {ns}")

    if table.imports:
        lines.append("IMPORTS:")
        for imp in table.imports:
            lines.append(f"  {collapse_whitespace(imp.text).rstrip(';')}")

    if table.exports:
        lines.append("EXPORTS:")
        for exp in table.exports:
            span_str = _compact_span(exp.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {truncate_value(exp.text, max_value_len)}{suffix}")

    if table.types:
        lines.append("TYPES:")
        for typ in table.types:
            mods = f"{' '.join(typ.modifiers)} " if typ.modifiers else ""
            span_str = _compact_span(typ.span)
            suffix = f" {span_str}" if span_str else ""
            defn = truncate_value(typ.definition, max_value_len)
            lines.append(
                f"  {mods}{typ.kind} {typ.name} = {defn}{_compact_tags(typ.decorators)}{suffix}"
            )

    if table.globals:
        lines.append("GLOBALS:")
        for glb in table.globals:
            mods = f"{' '.join(glb.modifiers)} " if glb.modifiers else ""
            type_str = (
                f": {collapse_whitespace(glb.type_annotation)}"
                if glb.type_annotation
                else ""
            )
            val_str = f" = {truncate_value(glb.value, max_value_len)}" if glb.value else ""
            span_str = _compact_span(glb.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {mods}{glb.name}{type_str}{val_str}{suffix}")

    if table.functions:
        lines.append("FUNCTIONS:")
        for fn in table.functions:
            lines.append(_format_function_line(fn, indent="  "))

    if table.classes:
        lines.append("CLASSES:")
        for cls in table.classes:
            lines.extend(
                _format_class_block(
                    cls,
                    max_value_len=max_value_len,
                    indent_level=1,
                )
            )

    return "\n".join(lines)


def _format_css_props(props: tuple[str, ...]) -> str:
    if not props:
        return ""
    if len(props) <= _MAX_CSS_RULE_PROPS:
        return f" [{', '.join(props)}]"
    shown = ", ".join(props[:_MAX_CSS_RULE_PROPS])
    return f" [{shown}, +{len(props) - _MAX_CSS_RULE_PROPS}]"


def _format_css_table(table: CssSymbolTable, *, max_value_len: int) -> str:
    lines = [
        _format_header(
            table.file_path,
            table.language,
            table.line_count,
            table.token_count,
            table.parse_errors,
        )
    ]

    if table.at_rules:
        lines.append("AT_RULES:")
        for rule in table.at_rules:
            span_str = _compact_span(rule.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {truncate_value(rule.text, max_value_len)}{suffix}")

    if table.variables:
        lines.append("VARS:")
        for var in table.variables:
            scope = "" if var.scope == ":root" else f" ({var.scope})"
            span_str = _compact_span(var.span)
            suffix = f" {span_str}" if span_str else ""
            val = truncate_value(var.value, max_value_len)
            lines.append(f"  {var.name}: {val}{scope}{suffix}")

    if table.keyframes:
        lines.append("KEYFRAMES:")
        for kf in table.keyframes:
            steps = f" [{', '.join(kf.steps)}]" if kf.steps else ""
            span_str = _compact_span(kf.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {kf.name}{steps}{suffix}")

    if table.rules:
        lines.append("RULES:")
        for rule in table.rules:
            props = _format_css_props(rule.properties)
            span_str = _compact_span(rule.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {collapse_whitespace(rule.selector)}{props}{suffix}")

    if table.media_blocks:
        lines.append("MEDIA:")
        for media in table.media_blocks:
            span_str = _compact_span(media.span)
            suffix = f" {span_str}" if span_str else ""
            lines.append(f"  {collapse_whitespace(media.query)}{suffix}")
            for rule in media.rules:
                props = _format_css_props(rule.properties)
                r_span = _compact_span(rule.span)
                r_suffix = f" {r_span}" if r_span else ""
                lines.append(f"    {collapse_whitespace(rule.selector)}{props}{r_suffix}")

    return "\n".join(lines)


def _format_html_node_tree(
    node: HtmlNodeEntry,
    *,
    indent_level: int = 1,
) -> list[str]:
    indent = "  " * indent_level
    label = node.tag
    if node.element_id:
        label = f"{label}#{node.element_id}"
    if node.classes:
        label = f"{label}.{'.'.join(node.classes)}"

    attrs_part = ""
    if node.key_attrs:
        kv = " ".join(f"{k}={v}" for k, v in node.key_attrs.items())
        attrs_part = f" [{kv}]"

    span_str = _compact_span(node.span)
    suffix = f" {span_str}" if span_str else ""
    lines = [f"{indent}{label}{attrs_part}{suffix}"]
    for child in node.children:
        lines.extend(_format_html_node_tree(child, indent_level=indent_level + 1))
    return lines


def _format_html_table(table: HtmlSymbolTable, *, max_value_len: int) -> str:
    lines = [
        _format_header(
            table.file_path,
            table.language,
            table.line_count,
            table.token_count,
            table.parse_errors,
        )
    ]

    if table.head_meta or table.head_span is not None:
        head_span = _compact_span(table.head_span)
        suffix = f" {head_span}" if head_span else ""
        lines.append(f"HEAD:{suffix}")
        for item in table.head_meta:
            lines.append(f"  {item.kind}: {truncate_value(item.summary, max_value_len)}")

    if table.nodes:
        lines.append("STRUCTURE:")
        for node in table.nodes:
            lines.extend(_format_html_node_tree(node, indent_level=1))

    if table.embedded_blocks:
        lines.append("EMBEDDED:")
        for block in table.embedded_blocks:
            attrs_part = (
                f" [{' '.join(f'{k}={v}' for k, v in block.attrs.items())}]"
                if block.attrs
                else ""
            )
            span_str = _compact_span(block.span)
            suffix = f" {span_str}" if span_str else ""
            preview = (
                f": {truncate_value(block.preview, max_value_len)}"
                if block.preview
                else ""
            )
            lines.append(f"  {block.label}{attrs_part}{suffix}{preview}")

    return "\n".join(lines)


def format_symbol_table(
    table: SymbolTable,
    *,
    max_value_len: int = 60,
) -> str:
    """Format an extracted symbol table into a compact LLM-friendly text block."""
    if isinstance(table, CodeSymbolTable):
        return _format_code_table(table, max_value_len=max_value_len)
    if isinstance(table, CssSymbolTable):
        return _format_css_table(table, max_value_len=max_value_len)
    if isinstance(table, HtmlSymbolTable):
        return _format_html_table(table, max_value_len=max_value_len)
    raise TypeError(f"Unsupported symbol table type: {type(table).__name__}")