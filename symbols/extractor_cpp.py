"""Tree-sitter symbol extractor for C and C++ source and header files."""

from __future__ import annotations

from tree_sitter import Language, Node

from .models import (
    ClassEntry,
    CodeSymbolTable,
    FieldEntry,
    FunctionEntry,
    GlobalEntry,
    ImportEntry,
    TypeAliasEntry,
)
from .extractors import BaseExtractor

_WRAPPER_DECLARATORS = {
    "pointer_declarator",
    "reference_declarator",
    "parenthesized_declarator",
    "array_declarator",
    "attributed_declarator",
}

_PREFIX_MODIFIERS = {
    "static",
    "inline",
    "virtual",
    "explicit",
    "constexpr",
    "consteval",
    "constinit",
    "extern",
    "friend",
    "mutable",
    "thread_local",
}

_TRAILING_QUALIFIER_TYPES = {
    "type_qualifier",
    "noexcept",
    "noexcept_specifier",
    "virtual_specifier",
    "ref_qualifier",
}

_TRAILING_QUALIFIER_TOKENS = {
    "const",
    "volatile",
    "noexcept",
    "override",
    "final",
}


class CppExtractor(BaseExtractor):
    """Extracts includes, macros, aliases, namespaces, functions, classes, and out-of-line methods."""

    language_name = "cpp"
    extensions = (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".h")

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_cpp

        return Language(tree_sitter_cpp.language())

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
        self._walk_scope(root, source_bytes, table=table, scope_prefix="")
        return table

    def _walk_scope(
        self,
        container: Node,
        source_bytes: bytes,
        *,
        table: CodeSymbolTable,
        scope_prefix: str,
        parent_class: ClassEntry | None = None,
    ) -> None:
        # Omit implicit default access (`private` in class, `public` in struct/union).
        current_access = ""

        for child in self.named_children(container):
            node_type = child.type

            if node_type == "access_specifier":
                spec_text = self.node_text(child, source_bytes).rstrip(":").strip()
                if spec_text:
                    if parent_class is not None and parent_class.kind in ("struct", "union") and spec_text == "public":
                        current_access = ""
                    else:
                        current_access = spec_text
                continue

            if node_type == "preproc_include":
                table.imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes).strip(),
                        span=self.node_span(child),
                    )
                )
            elif node_type == "using_declaration":
                table.imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes).strip(),
                        span=self.node_span(child),
                    )
                )
            elif node_type == "preproc_def":
                name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                value = self.node_text(
                    child.child_by_field_name("value"), source_bytes
                ).strip()
                if name:
                    table.globals.append(
                        GlobalEntry(
                            name=name,
                            value=value,
                            modifiers=("#define",),
                            span=self.node_span(child),
                        )
                    )
            elif node_type == "preproc_function_def":
                name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                params = self.node_text(
                    child.child_by_field_name("parameters"), source_bytes
                ).strip()
                if name:
                    table.functions.append(
                        FunctionEntry(
                            name=name,
                            qualified_name=name,
                            params=params,
                            modifiers=("#define",),
                            span=self.node_span(child),
                        )
                    )
            elif node_type == "namespace_definition":
                ns_name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                body = child.child_by_field_name("body")
                if body is not None:
                    norm_ns = ns_name.replace("::", ".") if ns_name else "<anonymous>"
                    next_scope = (
                        f"{scope_prefix}.{norm_ns}" if scope_prefix else norm_ns
                    )
                    self._walk_scope(
                        body,
                        source_bytes,
                        table=table,
                        scope_prefix=next_scope,
                    )
            elif node_type == "linkage_specification":
                body = child.child_by_field_name("body")
                if body is not None:
                    self._walk_scope(
                        body,
                        source_bytes,
                        table=table,
                        scope_prefix=scope_prefix,
                    )
            elif node_type == "template_declaration":
                self._handle_template(
                    child,
                    source_bytes,
                    table=table,
                    scope_prefix=scope_prefix,
                    parent_class=parent_class,
                    access=current_access,
                )
            else:
                self._handle_declaration_node(
                    child,
                    source_bytes,
                    outer_node=child,
                    template_params="",
                    table=table,
                    scope_prefix=scope_prefix,
                    parent_class=parent_class,
                    access=current_access,
                )

    def _handle_template(
        self,
        template_node: Node,
        source_bytes: bytes,
        *,
        table: CodeSymbolTable,
        scope_prefix: str,
        parent_class: ClassEntry | None,
        access: str,
    ) -> None:
        params_node = template_node.child_by_field_name("parameters")
        template_params = (
            f"template{self.node_text(params_node, source_bytes).strip()}"
            if params_node is not None
            else "template<>"
        )

        inner: Node | None = None
        for child in self.named_children(template_node):
            if child.type == "template_parameter_list":
                continue
            if params_node is not None and child.start_byte < params_node.end_byte:
                continue
            inner = child
            break

        if inner is None:
            return

        if inner.type == "template_declaration":
            self._handle_template(
                inner,
                source_bytes,
                table=table,
                scope_prefix=scope_prefix,
                parent_class=parent_class,
                access=access,
            )
            return

        self._handle_declaration_node(
            inner,
            source_bytes,
            outer_node=template_node,
            template_params=template_params,
            table=table,
            scope_prefix=scope_prefix,
            parent_class=parent_class,
            access=access,
        )

    def _handle_declaration_node(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        template_params: str,
        table: CodeSymbolTable,
        scope_prefix: str,
        parent_class: ClassEntry | None,
        access: str,
    ) -> None:
        node_type = node.type

        if node_type == "alias_declaration":
            name = self.node_text(
                node.child_by_field_name("name"), source_bytes
            ).strip()
            type_node = node.child_by_field_name("type")
            if name:
                entry = TypeAliasEntry(
                    name=name,
                    definition=self.node_text(type_node, source_bytes).strip(),
                    kind="using",
                    decorators=(template_params,) if template_params else (),
                    span=self.node_span(
                        outer_node,
                        decl_node=node if outer_node is not node else None,
                    ),
                )
                if parent_class is None:
                    table.types.append(entry)
                else:
                    parent_class.fields.append(
                        FieldEntry(
                            name=entry.name,
                            type_annotation=entry.definition,
                            modifiers=("using",),
                            span=entry.span,
                        )
                    )
            return

        if node_type == "type_definition":
            decl_node = node.child_by_field_name("declarator")
            type_node = node.child_by_field_name("type")
            name = self.node_text(decl_node, source_bytes).strip()
            if name:
                entry = TypeAliasEntry(
                    name=name,
                    definition=self.node_text(type_node, source_bytes).strip(),
                    kind="typedef",
                    span=self.node_span(outer_node),
                )
                if parent_class is None:
                    table.types.append(entry)
                else:
                    parent_class.fields.append(
                        FieldEntry(
                            name=entry.name,
                            type_annotation=entry.definition,
                            modifiers=("typedef",),
                            span=entry.span,
                        )
                    )
            return

        if node_type in ("class_specifier", "struct_specifier", "union_specifier"):
            body = node.child_by_field_name("body")
            if body is None:
                return
            cls = self._extract_class(
                node,
                source_bytes,
                outer_node=outer_node,
                template_params=template_params,
                scope_prefix=scope_prefix,
            )
            if parent_class is not None:
                parent_class.nested_types.append(cls)
            else:
                table.classes.append(cls)
            return

        if node_type == "enum_specifier":
            body = node.child_by_field_name("body")
            if body is None:
                return
            cls = self._extract_enum(
                node,
                source_bytes,
                outer_node=outer_node,
                scope_prefix=scope_prefix,
            )
            if parent_class is not None:
                parent_class.nested_types.append(cls)
            else:
                table.classes.append(cls)
            return

        if node_type == "function_definition":
            fn = self._extract_function(
                node,
                source_bytes,
                outer_node=outer_node,
                template_params=template_params,
                scope_prefix=scope_prefix,
                access=access if parent_class is not None else "",
            )
            if fn is not None:
                if parent_class is not None:
                    parent_class.methods.append(fn)
                else:
                    table.functions.append(fn)
            return

        if node_type in ("declaration", "field_declaration"):
            func_decl = self._find_function_declarator(node)
            if func_decl is not None:
                fn = self._extract_function(
                    node,
                    source_bytes,
                    outer_node=outer_node,
                    template_params=template_params,
                    scope_prefix=scope_prefix,
                    access=access if parent_class is not None else "",
                )
                if fn is not None:
                    if parent_class is not None:
                        parent_class.methods.append(fn)
                    else:
                        table.functions.append(fn)
            else:
                self._extract_variable_or_fields(
                    node,
                    source_bytes,
                    outer_node=outer_node,
                    table=table,
                    parent_class=parent_class,
                    access=access,
                )

    def _extract_class(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        template_params: str,
        scope_prefix: str,
    ) -> ClassEntry:
        kind = {
            "class_specifier": "class",
            "struct_specifier": "struct",
            "union_specifier": "union",
        }[node.type]

        raw_name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        name = raw_name.replace("::", ".") if raw_name else "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        bases: list[str] = []
        for child in self.named_children(node):
            if child.type == "base_class_clause":
                raw_bases = self.node_text(child, source_bytes).lstrip(":").strip()
                for part in raw_bases.split(","):
                    cleaned = part.strip()
                    if cleaned:
                        bases.append(cleaned)

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind=kind,
            bases=tuple(bases),
            template_params=template_params,
            span=self.node_span(
                outer_node,
                decl_node=node if outer_node is not node else None,
            ),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            self._walk_scope(
                body,
                source_bytes,
                table=CodeSymbolTable(
                    file_path="",
                    language=self.language_name,
                    line_count=0,
                    token_count=0,
                ),
                scope_prefix=qualified_name,
                parent_class=cls,
            )

        return cls

    def _extract_enum(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        scope_prefix: str,
    ) -> ClassEntry:
        name = (
            self.node_text(node.child_by_field_name("name"), source_bytes).strip()
            or "<anonymous>"
        )
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        is_scoped = any(
            not child.is_named and child.type in ("class", "struct")
            for child in node.children
        )
        kind = "enum class" if is_scoped else "enum"

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind=kind,
            span=self.node_span(outer_node),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            for child in self.named_children(body):
                if child.type == "enumerator":
                    e_name = self.node_text(
                        child.child_by_field_name("name"), source_bytes
                    ).strip()
                    e_val = self.node_text(
                        child.child_by_field_name("value"), source_bytes
                    ).strip()
                    if e_name:
                        cls.fields.append(
                            FieldEntry(
                                name=e_name,
                                default_value=e_val,
                                span=self.node_span(child),
                            )
                        )
        return cls

    def _extract_prefix_modifiers(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        before_byte: int | None = None,
    ) -> list[str]:
        mods: list[str] = []
        for child in node.children:
            if before_byte is not None and child.start_byte >= before_byte:
                break
            if child.type in ("storage_class_specifier", "type_qualifier"):
                text = self.node_text(child, source_bytes).strip()
                if text and text not in mods:
                    mods.append(text)
            elif not child.is_named and child.type in _PREFIX_MODIFIERS:
                if child.type not in mods:
                    mods.append(child.type)
        return mods

    def _extract_trailing_qualifiers(
        self,
        node: Node,
        func_decl: Node,
        params_node: Node | None,
        source_bytes: bytes,
    ) -> list[str]:
        qualifiers: list[str] = []
        after_byte = params_node.end_byte if params_node is not None else func_decl.start_byte

        def _collect_from(parent: Node) -> None:
            for child in parent.children:
                if child.start_byte < after_byte:
                    continue
                if child.type in ("compound_statement", "field_initializer_list"):
                    break
                if child.type in _TRAILING_QUALIFIER_TYPES:
                    q_text = self.collapse_ws(self.node_text(child, source_bytes))
                    if q_text and q_text not in qualifiers:
                        qualifiers.append(q_text)
                elif not child.is_named and child.type in _TRAILING_QUALIFIER_TOKENS:
                    if child.type not in qualifiers:
                        qualifiers.append(child.type)

        _collect_from(func_decl)
        _collect_from(node)
        return qualifiers

    def _find_function_declarator(self, node: Node) -> Node | None:
        decl = node.child_by_field_name("declarator")
        while decl is not None:
            if decl.type == "function_declarator":
                return decl
            if decl.type == "init_declarator" or decl.type in _WRAPPER_DECLARATORS:
                decl = decl.child_by_field_name("declarator")
            else:
                return None
        return None

    def _extract_declarator_name(self, decl: Node | None, source_bytes: bytes) -> str:
        cur = decl
        while cur is not None:
            if cur.type == "init_declarator":
                cur = cur.child_by_field_name("declarator")
            elif cur.type in _WRAPPER_DECLARATORS or cur.type == "function_declarator":
                cur = cur.child_by_field_name("declarator")
            else:
                return self.node_text(cur, source_bytes).strip()
        return ""

    def _extract_function(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        template_params: str,
        scope_prefix: str,
        access: str,
    ) -> FunctionEntry | None:
        func_decl = self._find_function_declarator(node)
        if func_decl is None:
            return None

        raw_name = self._extract_declarator_name(func_decl, source_bytes)
        if not raw_name:
            return None

        if "::" in raw_name:
            dotted = raw_name.replace("::", ".")
            display_name = raw_name
            qualified_name = f"{scope_prefix}.{dotted}" if scope_prefix else dotted
        else:
            display_name = raw_name
            qualified_name = (
                f"{scope_prefix}.{display_name}" if scope_prefix else display_name
            )

        params_node = func_decl.child_by_field_name("parameters")
        params = self.node_text(params_node, source_bytes).strip()
        return_type = self.node_text(
            node.child_by_field_name("type"), source_bytes
        ).strip()

        mods: list[str] = []
        if access:
            mods.append(access)
        mods.extend(
            self._extract_prefix_modifiers(
                node,
                source_bytes,
                before_byte=func_decl.start_byte,
            )
        )

        tags: list[str] = []
        if template_params:
            tags.append(template_params)
        tags.extend(
            self._extract_trailing_qualifiers(
                node, func_decl, params_node, source_bytes
            )
        )

        return FunctionEntry(
            name=display_name,
            qualified_name=qualified_name,
            params=params,
            return_type=return_type,
            modifiers=tuple(mods),
            decorators=tuple(tags),
            span=self.node_span(
                outer_node,
                decl_node=node if outer_node is not node else None,
            ),
        )

    def _extract_variable_or_fields(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        table: CodeSymbolTable,
        parent_class: ClassEntry | None,
        access: str,
    ) -> None:
        mods = self._extract_prefix_modifiers(node, source_bytes)
        if parent_class is not None and access:
            mods = [access, *mods]

        type_text = self.node_text(node.child_by_field_name("type"), source_bytes).strip()
        declarators = node.children_by_field_name("declarator")
        if not declarators:
            return

        span = self.node_span(outer_node)
        for decl in declarators:
            val_text = ""
            if decl.type == "init_declarator":
                val_text = self.node_text(
                    decl.child_by_field_name("value"), source_bytes
                ).strip()
            elif node.type == "field_declaration":
                val_text = self.node_text(
                    node.child_by_field_name("default_value"), source_bytes
                ).strip()

            name = self._extract_declarator_name(decl, source_bytes)
            if not name:
                continue

            if parent_class is not None:
                parent_class.fields.append(
                    FieldEntry(
                        name=name,
                        type_annotation=type_text,
                        default_value=val_text,
                        modifiers=tuple(mods),
                        span=span,
                    )
                )
            else:
                table.globals.append(
                    GlobalEntry(
                        name=name,
                        type_annotation=type_text,
                        value=val_text,
                        modifiers=tuple(mods),
                        span=span,
                    )
                )