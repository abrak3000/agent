"""Tree-sitter symbol extractor for Java source files."""

from __future__ import annotations

from tree_sitter import Language, Node

from .models import (
    ClassEntry,
    CodeSymbolTable,
    FieldEntry,
    FunctionEntry,
    ImportEntry,
    SymbolSpan,
)
from .extractors import BaseExtractor

_TYPE_DECLARATION_KINDS = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "@interface",
}


class JavaExtractor(BaseExtractor):
    """Extracts package, imports, classes/interfaces/records/enums, fields, and methods."""

    language_name = "java"
    extensions = (".java",)

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_java

        return Language(tree_sitter_java.language())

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

        for child in self.named_children(root):
            node_type = child.type
            if node_type == "package_declaration":
                table.namespace = self.node_text(child, source_bytes).strip()
            elif node_type == "import_declaration":
                table.imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes).strip(),
                        span=self.node_span(child),
                    )
                )
            elif node_type in _TYPE_DECLARATION_KINDS:
                table.classes.append(
                    self._extract_type_decl(
                        child,
                        source_bytes,
                        scope_prefix="",
                    )
                )

        return table

    def _split_modifiers(
        self,
        decl_node: Node,
        source_bytes: bytes,
    ) -> tuple[tuple[str, ...], tuple[str, ...], SymbolSpan]:
        """Split Java ``modifiers`` into keyword modifiers, annotations, and span."""
        modifiers_list: list[str] = []
        annotations_list: list[str] = []
        first_non_annotation: Node | None = None

        for child in decl_node.children:
            if child.type == "modifiers":
                for mod_child in child.children:
                    if mod_child.type in ("marker_annotation", "annotation"):
                        annotations_list.append(
                            self.node_text(mod_child, source_bytes).strip()
                        )
                    else:
                        text = self.node_text(mod_child, source_bytes).strip()
                        if text:
                            modifiers_list.append(text)
                            if first_non_annotation is None:
                                first_non_annotation = mod_child
            elif first_non_annotation is None and annotations_list:
                first_non_annotation = child

        span = self.node_span(
            decl_node,
            decl_node=first_non_annotation if annotations_list else None,
        )
        return tuple(modifiers_list), tuple(annotations_list), span

    def _extract_bases(self, decl_node: Node, source_bytes: bytes) -> tuple[str, ...]:
        bases: list[str] = []
        superclass = decl_node.child_by_field_name("superclass")
        if superclass is not None:
            for child in self.named_children(superclass):
                text = self.node_text(child, source_bytes).strip()
                if text:
                    bases.append(text)

        iface_node = decl_node.child_by_field_name("interfaces")
        if iface_node is not None:
            self._collect_type_list(iface_node, source_bytes, bases)

        for child in self.named_children(decl_node):
            if child.type in ("extends_interfaces", "super_interfaces", "permits"):
                self._collect_type_list(child, source_bytes, bases)

        seen: set[str] = set()
        unique: list[str] = []
        for base in bases:
            if base not in seen:
                seen.add(base)
                unique.append(base)
        return tuple(unique)

    def _collect_type_list(
        self,
        node: Node,
        source_bytes: bytes,
        out: list[str],
    ) -> None:
        for child in self.named_children(node):
            if child.type == "type_list":
                for type_node in self.named_children(child):
                    text = self.node_text(type_node, source_bytes).strip()
                    if text:
                        out.append(text)
            else:
                text = self.node_text(child, source_bytes).strip()
                if text:
                    out.append(text)

    def _extract_type_decl(
        self,
        decl_node: Node,
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> ClassEntry:
        kind = _TYPE_DECLARATION_KINDS[decl_node.type]
        name_node = decl_node.child_by_field_name("name")
        type_params_node = decl_node.child_by_field_name("type_parameters")
        body_node = decl_node.child_by_field_name("body")

        name = self.node_text(name_node, source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        modifiers, annotations, span = self._split_modifiers(decl_node, source_bytes)
        bases = self._extract_bases(decl_node, source_bytes)

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind=kind,
            bases=bases,
            template_params=self.node_text(type_params_node, source_bytes).strip(),
            modifiers=modifiers,
            decorators=annotations,
            span=span,
        )

        if decl_node.type == "record_declaration":
            params_node = decl_node.child_by_field_name("parameters")
            if params_node is not None:
                for param in self.named_children(params_node):
                    if param.type == "formal_parameter":
                        p_type = self.node_text(
                            param.child_by_field_name("type"), source_bytes
                        ).strip()
                        p_name = self.node_text(
                            param.child_by_field_name("name"), source_bytes
                        ).strip()
                        if p_name:
                            cls.fields.append(
                                FieldEntry(
                                    name=p_name,
                                    type_annotation=p_type,
                                    span=self.node_span(param),
                                )
                            )

        if body_node is not None:
            self._extract_body_members(body_node, source_bytes, cls)

        return cls

    def _extract_body_members(
        self,
        body_node: Node,
        source_bytes: bytes,
        cls: ClassEntry,
    ) -> None:
        for child in self.named_children(body_node):
            node_type = child.type
            if node_type == "enum_constant":
                const_name = self.node_text(
                    child.child_by_field_name("name"), source_bytes
                ).strip()
                if const_name:
                    cls.fields.append(
                        FieldEntry(
                            name=const_name,
                            span=self.node_span(child),
                        )
                    )
            elif node_type == "enum_body_declarations":
                self._extract_body_members(child, source_bytes, cls)
            elif node_type in ("field_declaration", "constant_declaration"):
                cls.fields.extend(self._extract_fields(child, source_bytes))
            elif node_type in (
                "method_declaration",
                "constructor_declaration",
                "compact_constructor_declaration",
                "annotation_type_element_declaration",
            ):
                cls.methods.append(
                    self._extract_method(
                        child,
                        source_bytes,
                        scope_prefix=cls.qualified_name,
                    )
                )
            elif node_type in _TYPE_DECLARATION_KINDS:
                cls.nested_types.append(
                    self._extract_type_decl(
                        child,
                        source_bytes,
                        scope_prefix=cls.qualified_name,
                    )
                )

    def _extract_fields(
        self,
        field_node: Node,
        source_bytes: bytes,
    ) -> list[FieldEntry]:
        modifiers, annotations, span = self._split_modifiers(field_node, source_bytes)
        type_text = self.node_text(
            field_node.child_by_field_name("type"), source_bytes
        ).strip()

        declarators = [
            child
            for child in self.named_children(field_node)
            if child.type == "variable_declarator"
        ]
        entries: list[FieldEntry] = []
        for decl in declarators:
            name = self.node_text(
                decl.child_by_field_name("name"), source_bytes
            ).strip()
            if not name:
                continue
            value = self.node_text(
                decl.child_by_field_name("value"), source_bytes
            ).strip()
            entries.append(
                FieldEntry(
                    name=name,
                    type_annotation=type_text,
                    default_value=value,
                    modifiers=modifiers,
                    decorators=annotations,
                    span=span,
                )
            )
        return entries

    def _extract_method(
        self,
        method_node: Node,
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> FunctionEntry:
        modifiers, annotations, span = self._split_modifiers(method_node, source_bytes)
        name_node = method_node.child_by_field_name("name")
        params_node = method_node.child_by_field_name("parameters")
        return_node = method_node.child_by_field_name("type")

        name = self.node_text(name_node, source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        return FunctionEntry(
            name=name,
            qualified_name=qualified_name,
            params=self.node_text(params_node, source_bytes).strip(),
            return_type=self.node_text(return_node, source_bytes).strip(),
            modifiers=modifiers,
            decorators=annotations,
            span=span,
        )