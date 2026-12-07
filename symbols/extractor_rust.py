"""Tree-sitter symbol extractor for Rust source files."""

from __future__ import annotations

from tree_sitter import Language, Node

from .models import (
    ClassEntry,
    CodeSymbolTable,
    FieldEntry,
    FunctionEntry,
    GlobalEntry,
    ImportEntry,
    SymbolSpan,
    TypeAliasEntry,
)
from .extractors import BaseExtractor


class RustExtractor(BaseExtractor):
    """Extracts uses, mods, constants, types, functions, structs, enums, traits, and impls."""

    language_name = "rust"
    extensions = (".rs",)

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_rust

        return Language(tree_sitter_rust.language())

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

        self._extract_scope(
            root,
            source_bytes,
            table=table,
            scope_prefix="",
        )
        return table

    def _extract_scope(
        self,
        container: Node,
        source_bytes: bytes,
        *,
        table: CodeSymbolTable,
        scope_prefix: str,
    ) -> None:
        pending_attrs: list[Node] = []
        type_registry: dict[str, ClassEntry] = {}
        deferred_impls: list[tuple[Node, list[Node]]] = []

        for child in self.named_children(container):
            node_type = child.type

            if node_type == "attribute_item":
                pending_attrs.append(child)
                continue
            if node_type in ("line_comment", "block_comment"):
                continue

            attrs = pending_attrs
            pending_attrs = []

            if node_type in ("use_declaration", "extern_crate_declaration"):
                table.imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes).strip(),
                        span=self._span_with_attrs(attrs, child),
                    )
                )
            elif node_type == "mod_item":
                body = child.child_by_field_name("body")
                if body is None:
                    table.imports.append(
                        ImportEntry(
                            text=self.node_text(child, source_bytes).strip(),
                            span=self._span_with_attrs(attrs, child),
                        )
                    )
                else:
                    mod_name = self.node_text(
                        child.child_by_field_name("name"), source_bytes
                    ).strip()
                    next_scope = (
                        f"{scope_prefix}.{mod_name}" if scope_prefix else mod_name
                    )
                    self._extract_scope(
                        body,
                        source_bytes,
                        table=table,
                        scope_prefix=next_scope,
                    )
            elif node_type in ("const_item", "static_item"):
                glb = self._extract_const_or_static(child, attrs, source_bytes)
                if glb is not None:
                    table.globals.append(glb)
            elif node_type == "type_item":
                typ = self._extract_type_alias(child, attrs, source_bytes)
                if typ is not None:
                    table.types.append(typ)
            elif node_type == "macro_definition":
                fn = self._extract_macro(
                    child, attrs, source_bytes, scope_prefix=scope_prefix
                )
                if fn is not None:
                    table.functions.append(fn)
            elif node_type == "function_item":
                table.functions.append(
                    self._extract_function(
                        child,
                        attrs,
                        source_bytes,
                        scope_prefix=scope_prefix,
                    )
                )
            elif node_type in ("struct_item", "enum_item", "trait_item", "union_item"):
                cls = self._extract_type_def(
                    child,
                    attrs,
                    source_bytes,
                    scope_prefix=scope_prefix,
                )
                table.classes.append(cls)
                type_registry[cls.name] = cls
            elif node_type == "impl_item":
                deferred_impls.append((child, attrs))

        for impl_node, attrs in deferred_impls:
            self._process_impl(
                impl_node,
                attrs,
                source_bytes,
                table=table,
                type_registry=type_registry,
                scope_prefix=scope_prefix,
            )

    def _span_with_attrs(self, attrs: list[Node], decl_node: Node) -> SymbolSpan:
        if not attrs:
            return self.node_span(decl_node)
        first = attrs[0]
        base_span = self.node_span(decl_node)
        return SymbolSpan(
            start_byte=first.start_byte,
            end_byte=base_span.end_byte,
            start_line=first.start_point.row + 1,
            end_line=base_span.end_line,
            decl_start_byte=decl_node.start_byte,
            decl_start_line=decl_node.start_point.row + 1,
        )

    def _attr_texts(self, attrs: list[Node], source_bytes: bytes) -> tuple[str, ...]:
        return tuple(self.node_text(a, source_bytes).strip() for a in attrs)

    def _extract_visibility(self, node: Node, source_bytes: bytes) -> list[str]:
        mods: list[str] = []
        for child in self.named_children(node):
            if child.type == "visibility_modifier":
                text = self.node_text(child, source_bytes).strip()
                if text:
                    mods.append(text)
            elif child.type == "function_modifiers":
                text = self.node_text(child, source_bytes).strip()
                if text:
                    mods.extend(text.split())
        return mods

    def _extract_const_or_static(
        self,
        node: Node,
        attrs: list[Node],
        source_bytes: bytes,
    ) -> GlobalEntry | None:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        if not name:
            return None
        mods = self._extract_visibility(node, source_bytes)
        mods.append("const" if node.type == "const_item" else "static")
        type_text = self.node_text(node.child_by_field_name("type"), source_bytes).strip()
        value_text = self.node_text(node.child_by_field_name("value"), source_bytes).strip()
        return GlobalEntry(
            name=name,
            type_annotation=type_text,
            value=value_text,
            modifiers=tuple(mods),
            span=self._span_with_attrs(attrs, node),
        )

    def _extract_type_alias(
        self,
        node: Node,
        attrs: list[Node],
        source_bytes: bytes,
    ) -> TypeAliasEntry | None:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        if not name:
            return None
        mods = tuple(self._extract_visibility(node, source_bytes))
        type_node = node.child_by_field_name("type")
        definition = (
            self.node_text(type_node, source_bytes).strip()
            or self.node_text(node, source_bytes).strip()
        )
        return TypeAliasEntry(
            name=name,
            definition=definition,
            kind="type",
            modifiers=mods,
            decorators=self._attr_texts(attrs, source_bytes),
            span=self._span_with_attrs(attrs, node),
        )

    def _extract_macro(
        self,
        node: Node,
        attrs: list[Node],
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> FunctionEntry | None:
        name = self.node_text(node.child_by_field_name("name"), source_bytes).strip()
        if not name:
            return None
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        return FunctionEntry(
            name=name,
            qualified_name=qualified_name,
            params="(...)",
            modifiers=("macro_rules!",),
            decorators=self._attr_texts(attrs, source_bytes),
            span=self._span_with_attrs(attrs, node),
        )

    def _extract_function(
        self,
        node: Node,
        attrs: list[Node],
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> FunctionEntry:
        name = (
            self.node_text(node.child_by_field_name("name"), source_bytes).strip()
            or "<anonymous>"
        )
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        params = self.node_text(
            node.child_by_field_name("parameters"), source_bytes
        ).strip()
        return_node = node.child_by_field_name("return_type")
        return_type = self.node_text(return_node, source_bytes).strip()
        if return_type.startswith("->"):
            return_type = return_type[2:].strip()

        mods = self._extract_visibility(node, source_bytes)
        return FunctionEntry(
            name=name,
            qualified_name=qualified_name,
            params=params,
            return_type=return_type,
            modifiers=tuple(mods),
            decorators=self._attr_texts(attrs, source_bytes),
            span=self._span_with_attrs(attrs, node),
        )

    def _extract_type_def(
        self,
        node: Node,
        attrs: list[Node],
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> ClassEntry:
        kind_map = {
            "struct_item": "struct",
            "enum_item": "enum",
            "trait_item": "trait",
            "union_item": "union",
        }
        kind = kind_map[node.type]
        name = (
            self.node_text(node.child_by_field_name("name"), source_bytes).strip()
            or "<anonymous>"
        )
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name
        type_params = self.node_text(
            node.child_by_field_name("type_parameters"), source_bytes
        ).strip()
        mods = tuple(self._extract_visibility(node, source_bytes))

        bases: list[str] = []
        bounds = node.child_by_field_name("bounds")
        if bounds is not None:
            for child in self.named_children(bounds):
                txt = self.node_text(child, source_bytes).strip()
                if txt:
                    bases.append(txt)

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind=kind,
            bases=tuple(bases),
            template_params=type_params,
            modifiers=mods,
            decorators=self._attr_texts(attrs, source_bytes),
            span=self._span_with_attrs(attrs, node),
        )

        body = node.child_by_field_name("body")
        if body is not None:
            self._extract_type_body(body, source_bytes, cls)

        return cls

    def _extract_type_body(
        self,
        body: Node,
        source_bytes: bytes,
        cls: ClassEntry,
    ) -> None:
        pending_attrs: list[Node] = []
        tuple_idx = 0

        for child in self.named_children(body):
            if child.type == "attribute_item":
                pending_attrs.append(child)
                continue
            if child.type in ("line_comment", "block_comment"):
                continue

            attrs = pending_attrs
            pending_attrs = []

            if child.type == "field_declaration":
                fld_name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                fld_type = self.node_text(
                    child.child_by_field_name("type"), source_bytes
                ).strip()
                cls.fields.append(
                    FieldEntry(
                        name=fld_name,
                        type_annotation=fld_type,
                        modifiers=tuple(self._extract_visibility(child, source_bytes)),
                        decorators=self._attr_texts(attrs, source_bytes),
                        span=self._span_with_attrs(attrs, child),
                    )
                )
            elif child.type == "ordered_field_declaration_list":
                for elem in self.named_children(child):
                    cls.fields.append(
                        FieldEntry(
                            name=str(tuple_idx),
                            type_annotation=self.node_text(elem, source_bytes).strip(),
                            span=self.node_span(elem),
                        )
                    )
                    tuple_idx += 1
            elif child.type == "enum_variant":
                var_name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                var_body = child.child_by_field_name("body")
                var_val = self.node_text(
                    child.child_by_field_name("value"), source_bytes
                ).strip()
                type_hint = (
                    self.node_text(var_body, source_bytes).strip()
                    if var_body is not None
                    else ""
                )
                cls.fields.append(
                    FieldEntry(
                        name=var_name,
                        type_annotation=type_hint,
                        default_value=var_val,
                        decorators=self._attr_texts(attrs, source_bytes),
                        span=self._span_with_attrs(attrs, child),
                    )
                )
            elif child.type in ("function_item", "function_signature_item"):
                cls.methods.append(
                    self._extract_function(
                        child,
                        attrs,
                        source_bytes,
                        scope_prefix=cls.qualified_name,
                    )
                )
            elif child.type == "associated_type":
                assoc_name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                if assoc_name:
                    cls.fields.append(
                        FieldEntry(
                            name=f"type {assoc_name}",
                            span=self._span_with_attrs(attrs, child),
                        )
                    )
            elif child.type == "const_item":
                glb = self._extract_const_or_static(child, attrs, source_bytes)
                if glb is not None:
                    cls.fields.append(
                        FieldEntry(
                            name=glb.name,
                            type_annotation=glb.type_annotation,
                            default_value=glb.value,
                            modifiers=glb.modifiers,
                            span=glb.span,
                        )
                    )

    def _strip_type_generics(self, type_text: str) -> str:
        """Normalize ``pkg::MyStruct<T>`` to ``MyStruct`` for impl grouping."""
        base = type_text.split("<", 1)[0].strip()
        if "::" in base:
            base = base.rsplit("::", 1)[-1].strip()
        return base

    def _process_impl(
        self,
        impl_node: Node,
        attrs: list[Node],
        source_bytes: bytes,
        *,
        table: CodeSymbolTable,
        type_registry: dict[str, ClassEntry],
        scope_prefix: str,
    ) -> None:
        trait_node = impl_node.child_by_field_name("trait")
        type_node = impl_node.child_by_field_name("type")
        type_params = self.node_text(
            impl_node.child_by_field_name("type_parameters"), source_bytes
        ).strip()
        body_node = impl_node.child_by_field_name("body")

        raw_target = self.node_text(type_node, source_bytes).strip() or "<unknown>"
        short_target = self._strip_type_generics(raw_target)
        qualified_target = (
            f"{scope_prefix}.{short_target}" if scope_prefix else short_target
        )

        trait_text = self.node_text(trait_node, source_bytes).strip()

        existing = type_registry.get(short_target) if not trait_text else None
        if existing is not None:
            if body_node is not None:
                self._extract_type_body(body_node, source_bytes, existing)
            return

        kind = f"impl {trait_text} for" if trait_text else "impl"
        impl_entry = ClassEntry(
            name=raw_target if raw_target != short_target else short_target,
            qualified_name=qualified_target,
            kind=kind,
            template_params=type_params,
            decorators=self._attr_texts(attrs, source_bytes),
            span=self._span_with_attrs(attrs, impl_node),
        )
        if body_node is not None:
            self._extract_type_body(body_node, source_bytes, impl_entry)
        table.classes.append(impl_entry)