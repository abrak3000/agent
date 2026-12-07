"""Tree-sitter symbol extractors for JavaScript, JSX, TypeScript, and TSX."""

from __future__ import annotations

from tree_sitter import Language, Node

from .models import (
    ClassEntry,
    CodeSymbolTable,
    ExportEntry,
    FieldEntry,
    FunctionEntry,
    GlobalEntry,
    ImportEntry,
    SymbolSpan,
    TypeAliasEntry,
)
from .extractors import BaseExtractor

_FUNCTION_EXPR_TYPES = {
    "arrow_function",
    "function_expression",
    "function",
    "generator_function",
}


class _BaseJsTsExtractor(BaseExtractor):
    """Shared extraction logic for JS, JSX, TS, and TSX grammars."""

    def extract(
        self,
        root: Node,
        source_bytes: bytes,
        file_path: str,
        *,
        line_count: int,
        token_count: int,
    ) -> CodeSymbolTable:
        table = CodeSymbolTable(
            file_path=file_path,
            language=self.language_name,
            line_count=line_count,
            token_count=token_count,
            parse_errors=root.has_error,
        )
        self._walk_statements(root, source_bytes, table=table, scope_prefix="")
        return table

    def _walk_statements(
        self,
        container: Node,
        source_bytes: bytes,
        *,
        table: CodeSymbolTable,
        scope_prefix: str,
    ) -> None:
        pending_decorators: list[Node] = []

        for child in self.named_children(container):
            node_type = child.type
            if node_type == "decorator":
                pending_decorators.append(child)
                continue
            if node_type == "comment":
                continue

            decorators = pending_decorators
            pending_decorators = []

            self._process_statement(
                child,
                source_bytes,
                outer_node=child,
                leading_decorators=decorators,
                extra_modifiers=(),
                table=table,
                scope_prefix=scope_prefix,
            )

    def _process_statement(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        table: CodeSymbolTable,
        scope_prefix: str,
    ) -> None:
        node_type = node.type

        if node_type == "import_statement":
            table.imports.append(
                ImportEntry(
                    text=self.node_text(node, source_bytes).strip(),
                    span=self.node_span(node),
                )
            )
            return

        if node_type == "export_statement":
            self._handle_export(
                node,
                source_bytes,
                leading_decorators=leading_decorators,
                table=table,
                scope_prefix=scope_prefix,
            )
            return

        if node_type == "ambient_declaration":
            for inner in self.named_children(node):
                self._process_statement(
                    inner,
                    source_bytes,
                    outer_node=outer_node,
                    leading_decorators=leading_decorators,
                    extra_modifiers=(*extra_modifiers, "declare"),
                    table=table,
                    scope_prefix=scope_prefix,
                )
            return

        if node_type in ("internal_module", "module"):
            ns_name = self.node_text(
                node.child_by_field_name("name"), source_bytes
            ).strip()
            body = node.child_by_field_name("body")
            if body is not None:
                next_scope = (
                    f"{scope_prefix}.{ns_name}"
                    if scope_prefix and ns_name
                    else (ns_name or scope_prefix)
                )
                self._walk_statements(
                    body,
                    source_bytes,
                    table=table,
                    scope_prefix=next_scope,
                )
            return

        if node_type == "type_alias_declaration":
            name = self.node_text(
                node.child_by_field_name("name"), source_bytes
            ).strip()
            type_params = self.node_text(
                node.child_by_field_name("type_parameters"), source_bytes
            ).strip()
            value = self.node_text(
                node.child_by_field_name("value"), source_bytes
            ).strip()
            if name:
                table.types.append(
                    TypeAliasEntry(
                        name=f"{name}{type_params}",
                        definition=value,
                        kind="type",
                        modifiers=extra_modifiers,
                        span=self._build_span(outer_node, leading_decorators, node),
                    )
                )
            return

        if node_type == "interface_declaration":
            table.classes.append(
                self._extract_interface(
                    node,
                    source_bytes,
                    outer_node=outer_node,
                    leading_decorators=leading_decorators,
                    extra_modifiers=extra_modifiers,
                    scope_prefix=scope_prefix,
                )
            )
            return

        if node_type == "enum_declaration":
            table.classes.append(
                self._extract_enum(
                    node,
                    source_bytes,
                    outer_node=outer_node,
                    leading_decorators=leading_decorators,
                    extra_modifiers=extra_modifiers,
                    scope_prefix=scope_prefix,
                )
            )
            return

        if node_type in (
            "function_declaration",
            "generator_function_declaration",
            "function_signature",
        ):
            fn = self._extract_function_decl(
                node,
                source_bytes,
                outer_node=outer_node,
                leading_decorators=leading_decorators,
                extra_modifiers=extra_modifiers,
                scope_prefix=scope_prefix,
            )
            if fn is not None:
                table.functions.append(fn)
            return

        if node_type in ("class_declaration", "abstract_class_declaration"):
            table.classes.append(
                self._extract_class(
                    node,
                    source_bytes,
                    outer_node=outer_node,
                    leading_decorators=leading_decorators,
                    extra_modifiers=extra_modifiers,
                    scope_prefix=scope_prefix,
                )
            )
            return

        if node_type in ("lexical_declaration", "variable_declaration"):
            self._extract_variable_declaration(
                node,
                source_bytes,
                outer_node=outer_node,
                leading_decorators=leading_decorators,
                extra_modifiers=extra_modifiers,
                table=table,
                scope_prefix=scope_prefix,
            )

    def _handle_export(
        self,
        export_node: Node,
        source_bytes: bytes,
        *,
        leading_decorators: list[Node],
        table: CodeSymbolTable,
        scope_prefix: str,
    ) -> None:
        inner_decorators = list(leading_decorators)
        for child in self.named_children(export_node):
            if child.type == "decorator":
                inner_decorators.append(child)

        is_default = any(
            not child.is_named and child.type == "default"
            for child in export_node.children
        )
        export_mods = ("export", "default") if is_default else ("export",)

        declaration = export_node.child_by_field_name("declaration")
        if declaration is None:
            for child in self.named_children(export_node):
                if child.type not in (
                    "decorator",
                    "export_clause",
                    "namespace_export",
                    "string",
                    "comment",
                ):
                    declaration = child
                    break

        if declaration is not None and declaration.type in (
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "lexical_declaration",
            "variable_declaration",
            "ambient_declaration",
            "internal_module",
            "module",
        ):
            self._process_statement(
                declaration,
                source_bytes,
                outer_node=export_node,
                leading_decorators=inner_decorators,
                extra_modifiers=export_mods,
                table=table,
                scope_prefix=scope_prefix,
            )
            return

        table.exports.append(
            ExportEntry(
                text=self.node_text(export_node, source_bytes).strip(),
                span=self._build_span(export_node, inner_decorators, export_node),
            )
        )

    def _build_span(
        self,
        outer_node: Node,
        decorators: list[Node],
        decl_node: Node,
    ) -> SymbolSpan:
        base_span = self.node_span(outer_node)
        start_byte = base_span.start_byte
        start_line = base_span.start_line
        if decorators and decorators[0].start_byte < start_byte:
            start_byte = decorators[0].start_byte
            start_line = decorators[0].start_point.row + 1

        has_prefix = start_byte < decl_node.start_byte
        return SymbolSpan(
            start_byte=start_byte,
            end_byte=base_span.end_byte,
            start_line=start_line,
            end_line=base_span.end_line,
            decl_start_byte=decl_node.start_byte if has_prefix else None,
            decl_start_line=(decl_node.start_point.row + 1) if has_prefix else None,
        )

    def _decorator_texts(
        self,
        decorators: list[Node],
        source_bytes: bytes,
    ) -> tuple[str, ...]:
        return tuple(self.node_text(d, source_bytes).strip() for d in decorators)

    def _strip_type_colon(self, type_text: str) -> str:
        cleaned = type_text.strip()
        if cleaned.startswith(":"):
            return cleaned[1:].strip()
        return cleaned

    def _extract_function_decl(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        scope_prefix: str,
    ) -> FunctionEntry | None:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        if not name:
            name = "default" if "default" in extra_modifiers else "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        params = self.node_text(
            node.child_by_field_name("parameters"), source_bytes
        ).strip()
        return_type = self._strip_type_colon(
            self.node_text(node.child_by_field_name("return_type"), source_bytes)
        )

        mods = list(extra_modifiers)
        if any(not c.is_named and c.type == "async" for c in node.children):
            mods.append("async")
        if node.type == "generator_function_declaration":
            mods.append("generator")

        return FunctionEntry(
            name=name,
            qualified_name=qualified_name,
            params=params,
            return_type=return_type,
            modifiers=tuple(mods),
            decorators=self._decorator_texts(leading_decorators, source_bytes),
            span=self._build_span(outer_node, leading_decorators, node),
        )

    def _extract_variable_declaration(
        self,
        decl_stmt: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        table: CodeSymbolTable,
        scope_prefix: str,
    ) -> None:
        decl_kind = ""
        for child in decl_stmt.children:
            if not child.is_named and child.type in ("const", "let", "var"):
                decl_kind = child.type
                break

        var_mods = list(extra_modifiers)
        if decl_kind:
            var_mods.append(decl_kind)

        span = self._build_span(outer_node, leading_decorators, decl_stmt)
        for child in self.named_children(decl_stmt):
            if child.type != "variable_declarator":
                continue

            name_node = child.child_by_field_name("name")
            type_node = child.child_by_field_name("type")
            value_node = child.child_by_field_name("value")

            name = self.node_text(name_node, source_bytes).strip()
            if not name:
                continue

            type_text = self._strip_type_colon(self.node_text(type_node, source_bytes))

            if value_node is not None and value_node.type in _FUNCTION_EXPR_TYPES:
                # Omit redundant `const`/`let`/`var` on functions already listed under FUNCTIONS.
                fn_mods = list(extra_modifiers)
                if any(not c.is_named and c.type == "async" for c in value_node.children):
                    fn_mods.append("async")
                params_node = value_node.child_by_field_name("parameters")
                if params_node is None:
                    params_node = value_node.child_by_field_name("parameter")
                params = self.node_text(params_node, source_bytes).strip()
                if params and not params.startswith("("):
                    params = f"({params})"
                ret_type = self._strip_type_colon(
                    self.node_text(
                        value_node.child_by_field_name("return_type"), source_bytes
                    )
                )
                qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
                table.functions.append(
                    FunctionEntry(
                        name=name,
                        qualified_name=qualified_name,
                        params=params,
                        return_type=ret_type or type_text,
                        modifiers=tuple(fn_mods),
                        decorators=self._decorator_texts(leading_decorators, source_bytes),
                        span=span,
                    )
                )
            else:
                table.globals.append(
                    GlobalEntry(
                        name=name,
                        type_annotation=type_text,
                        value=self.node_text(value_node, source_bytes).strip(),
                        modifiers=tuple(var_mods),
                        span=span,
                    )
                )

    def _extract_class(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        scope_prefix: str,
    ) -> ClassEntry:
        inner_decorators = list(leading_decorators)
        for child in self.named_children(node):
            if child.type == "decorator":
                inner_decorators.append(child)

        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        if not name:
            name = "default" if "default" in extra_modifiers else "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        type_params = self.node_text(
            node.child_by_field_name("type_parameters"), source_bytes
        ).strip()

        mods = list(extra_modifiers)
        if node.type == "abstract_class_declaration" or any(
            not c.is_named and c.type == "abstract" for c in node.children
        ):
            mods.append("abstract")

        bases: list[str] = []
        for child in self.named_children(node):
            if child.type == "class_heritage":
                for clause in self.named_children(child):
                    for item in self.named_children(clause):
                        txt = self.node_text(item, source_bytes).strip()
                        if txt:
                            bases.append(txt)

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind="class",
            bases=tuple(bases),
            template_params=type_params,
            modifiers=tuple(mods),
            decorators=self._decorator_texts(inner_decorators, source_bytes),
            span=self._build_span(outer_node, inner_decorators, node),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            self._extract_class_body(body, source_bytes, cls)

        return cls

    def _extract_class_body(
        self,
        body: Node,
        source_bytes: bytes,
        cls: ClassEntry,
    ) -> None:
        pending_decorators: list[Node] = []

        for child in self.named_children(body):
            if child.type == "decorator":
                pending_decorators.append(child)
                continue
            if child.type == "comment":
                continue

            member_decorators = pending_decorators
            pending_decorators = []

            if child.type in (
                "method_definition",
                "abstract_method_signature",
                "method_signature",
            ):
                cls.methods.append(
                    self._extract_method(
                        child,
                        source_bytes,
                        leading_decorators=member_decorators,
                        scope_prefix=cls.qualified_name,
                    )
                )
            elif child.type in (
                "public_field_definition",
                "field_definition",
                "property_definition",
                "property_signature",
            ):
                fld = self._extract_class_field(
                    child,
                    source_bytes,
                    leading_decorators=member_decorators,
                )
                if fld is not None:
                    cls.fields.append(fld)

    def _extract_method(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        leading_decorators: list[Node],
        scope_prefix: str,
    ) -> FunctionEntry:
        decorators = list(leading_decorators)
        mods: list[str] = []
        for child in node.children:
            if child.type == "decorator":
                decorators.append(child)
            elif child.type in ("accessibility_modifier", "override_modifier"):
                txt = self.node_text(child, source_bytes).strip()
                if txt:
                    mods.append(txt)
            elif not child.is_named and child.type in (
                "static",
                "async",
                "get",
                "set",
                "abstract",
            ):
                mods.append(child.type)

        name_node = node.child_by_field_name("name") or node.child_by_field_name("property")
        name = self.node_text(name_node, source_bytes).strip() or "<anonymous>"
        params = self.node_text(
            node.child_by_field_name("parameters"), source_bytes
        ).strip()
        return_type = self._strip_type_colon(
            self.node_text(node.child_by_field_name("return_type"), source_bytes)
        )

        return FunctionEntry(
            name=name,
            qualified_name=f"{scope_prefix}.{name}",
            params=params,
            return_type=return_type,
            modifiers=tuple(mods),
            decorators=self._decorator_texts(decorators, source_bytes),
            span=self._build_span(node, decorators, node),
        )

    def _extract_class_field(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        leading_decorators: list[Node],
    ) -> FieldEntry | None:
        decorators = list(leading_decorators)
        mods: list[str] = []
        is_optional = False

        for child in node.children:
            if child.type == "decorator":
                decorators.append(child)
            elif child.type in ("accessibility_modifier", "override_modifier"):
                txt = self.node_text(child, source_bytes).strip()
                if txt:
                    mods.append(txt)
            elif not child.is_named and child.type in ("static", "readonly", "declare"):
                mods.append(child.type)
            elif not child.is_named and child.type == "?":
                is_optional = True

        # JS uses `property` on field_definition; TS uses `name` on public_field_definition/property_signature.
        name_node = node.child_by_field_name("name") or node.child_by_field_name("property")
        name = self.node_text(name_node, source_bytes).strip()
        if not name:
            return None
        if is_optional and not name.endswith("?"):
            name = f"{name}?"

        type_text = self._strip_type_colon(
            self.node_text(node.child_by_field_name("type"), source_bytes)
        )
        value_text = self.node_text(
            node.child_by_field_name("value"), source_bytes
        ).strip()

        return FieldEntry(
            name=name,
            type_annotation=type_text,
            default_value=value_text,
            modifiers=tuple(mods),
            decorators=self._decorator_texts(decorators, source_bytes),
            span=self._build_span(node, decorators, node),
        )

    def _extract_interface(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        scope_prefix: str,
    ) -> ClassEntry:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        type_params = self.node_text(
            node.child_by_field_name("type_parameters"), source_bytes
        ).strip()

        bases: list[str] = []
        for child in self.named_children(node):
            if child.type == "extends_type_clause":
                for item in self.named_children(child):
                    txt = self.node_text(item, source_bytes).strip()
                    if txt:
                        bases.append(txt)

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind="interface",
            bases=tuple(bases),
            template_params=type_params,
            modifiers=extra_modifiers,
            span=self._build_span(outer_node, leading_decorators, node),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            for member in self.named_children(body):
                if member.type == "property_signature":
                    fld = self._extract_class_field(
                        member, source_bytes, leading_decorators=[]
                    )
                    if fld is not None:
                        cls.fields.append(fld)
                elif member.type == "method_signature":
                    cls.methods.append(
                        self._extract_method(
                            member,
                            source_bytes,
                            leading_decorators=[],
                            scope_prefix=qualified_name,
                        )
                    )

        return cls

    def _extract_enum(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        leading_decorators: list[Node],
        extra_modifiers: tuple[str, ...],
        scope_prefix: str,
    ) -> ClassEntry:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        mods = list(extra_modifiers)
        if any(not c.is_named and c.type == "const" for c in node.children):
            mods.append("const")

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind="enum",
            modifiers=tuple(mods),
            span=self._build_span(outer_node, leading_decorators, node),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            for member in self.named_children(body):
                if member.type == "enum_assignment":
                    m_name = self.node_text(
                        member.child_by_field_name("name"), source_bytes
                    ).strip()
                    m_val = self.node_text(
                        member.child_by_field_name("value"), source_bytes
                    ).strip()
                    if m_name:
                        cls.fields.append(
                            FieldEntry(
                                name=m_name,
                                default_value=m_val,
                                span=self.node_span(member),
                            )
                        )
                elif member.type in ("property_identifier", "string"):
                    m_name = self.node_text(member, source_bytes).strip()
                    if m_name:
                        cls.fields.append(
                            FieldEntry(
                                name=m_name,
                                span=self.node_span(member),
                            )
                        )

        return cls


class JavaScriptExtractor(_BaseJsTsExtractor):
    """Symbol extractor for JavaScript and JSX files."""

    language_name = "javascript"
    extensions = (".js", ".mjs", ".cjs", ".jsx")

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_javascript

        return Language(tree_sitter_javascript.language())


class TypeScriptExtractor(_BaseJsTsExtractor):
    """Symbol extractor for TypeScript files."""

    language_name = "typescript"
    extensions = (".ts", ".mts", ".cts")

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_typescript

        return Language(tree_sitter_typescript.language_typescript())


class TsxExtractor(_BaseJsTsExtractor):
    """Symbol extractor for TSX files."""

    language_name = "tsx"
    extensions = (".tsx",)

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_typescript

        return Language(tree_sitter_typescript.language_tsx())