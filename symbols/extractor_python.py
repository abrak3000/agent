"""Tree-sitter symbol extractor for Python source files."""

from __future__ import annotations

import tree_sitter_python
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


class PythonExtractor(BaseExtractor):
    """Extracts imports, globals, type aliases, functions, and classes from Python."""

    language_name = "python"
    extensions = (".py", ".pyi")

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        return Language(tree_sitter_python.language())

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
            if node_type in (
                "import_statement",
                "import_from_statement",
                "future_import_statement",
            ):
                table.imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes),
                        span=self.node_span(child),
                    )
                )
            elif node_type in ("if_statement", "try_statement"):
                self._collect_conditional_imports(child, source_bytes, table.imports)
            elif node_type == "type_alias_statement":
                type_entry = self._extract_type_alias(child, source_bytes)
                if type_entry is not None:
                    table.types.append(type_entry)
            elif node_type == "expression_statement":
                table.globals.extend(
                    self._extract_module_assignments(child, source_bytes)
                )
            elif node_type in ("function_definition", "decorated_definition"):
                fn, cls = self._extract_definition(
                    child,
                    source_bytes,
                    scope_prefix="",
                )
                if fn is not None:
                    table.functions.append(fn)
                elif cls is not None:
                    table.classes.append(cls)
            elif node_type == "class_definition":
                table.classes.append(
                    self._extract_class(
                        child,
                        source_bytes,
                        outer_node=child,
                        decorators=(),
                        scope_prefix="",
                    )
                )

        return table

    def _collect_conditional_imports(
        self,
        node: Node,
        source_bytes: bytes,
        imports: list[ImportEntry],
    ) -> None:
        for child in self.named_children(node):
            if child.type in (
                "import_statement",
                "import_from_statement",
                "future_import_statement",
            ):
                imports.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes),
                        span=self.node_span(child),
                    )
                )
            elif child.type in (
                "block",
                "elif_clause",
                "else_clause",
                "except_clause",
                "finally_clause",
            ):
                self._collect_conditional_imports(child, source_bytes, imports)

    def _extract_type_alias(
        self,
        node: Node,
        source_bytes: bytes,
    ) -> TypeAliasEntry | None:
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        named = self.named_children(node)
        if left is None and named:
            left = named[0]
        if right is None and len(named) >= 2:
            right = named[-1]

        name = self.node_text(left, source_bytes).strip()
        if not name:
            return None

        definition = (
            self.node_text(right, source_bytes)
            if right is not None
            else self.node_text(node, source_bytes)
        )
        return TypeAliasEntry(
            name=name,
            definition=definition,
            kind="type",
            span=self.node_span(node),
        )

    def _extract_module_assignments(
        self,
        stmt: Node,
        source_bytes: bytes,
    ) -> list[GlobalEntry]:
        entries: list[GlobalEntry] = []
        for child in self.named_children(stmt):
            if child.type != "assignment":
                continue
            left = child.child_by_field_name("left")
            if left is None or left.type != "identifier":
                continue
            name = self.node_text(left, source_bytes).strip()
            if not name:
                continue
            type_node = child.child_by_field_name("type")
            right_node = child.child_by_field_name("right")
            entries.append(
                GlobalEntry(
                    name=name,
                    type_annotation=self.node_text(type_node, source_bytes),
                    value=self.node_text(right_node, source_bytes),
                    span=self.node_span(stmt),
                )
            )
        return entries

    def _extract_definition(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        scope_prefix: str,
    ) -> tuple[FunctionEntry | None, ClassEntry | None]:
        if node.type == "decorated_definition":
            decorators = tuple(
                self.node_text(child, source_bytes).strip()
                for child in self.named_children(node)
                if child.type == "decorator"
            )
            inner = node.child_by_field_name("definition")
            if inner is None:
                for child in self.named_children(node):
                    if child.type in ("function_definition", "class_definition"):
                        inner = child
                        break
            if inner is None:
                return None, None
            if inner.type == "function_definition":
                return (
                    self._extract_function(
                        inner,
                        source_bytes,
                        outer_node=node,
                        decorators=decorators,
                        scope_prefix=scope_prefix,
                    ),
                    None,
                )
            if inner.type == "class_definition":
                return (
                    None,
                    self._extract_class(
                        inner,
                        source_bytes,
                        outer_node=node,
                        decorators=decorators,
                        scope_prefix=scope_prefix,
                    ),
                )
            return None, None

        if node.type == "function_definition":
            return (
                self._extract_function(
                    node,
                    source_bytes,
                    outer_node=node,
                    decorators=(),
                    scope_prefix=scope_prefix,
                ),
                None,
            )

        if node.type == "class_definition":
            return (
                None,
                self._extract_class(
                    node,
                    source_bytes,
                    outer_node=node,
                    decorators=(),
                    scope_prefix=scope_prefix,
                ),
            )

        return None, None

    def _extract_function(
        self,
        func_node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        decorators: tuple[str, ...],
        scope_prefix: str,
    ) -> FunctionEntry:
        name_node = func_node.child_by_field_name("name")
        params_node = func_node.child_by_field_name("parameters")
        return_node = func_node.child_by_field_name("return_type")

        name = self.node_text(name_node, source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        is_async = any(
            not child.is_named and child.type == "async"
            for child in func_node.children
        )
        modifiers = ("async",) if is_async else ()

        return FunctionEntry(
            name=name,
            qualified_name=qualified_name,
            params=self.node_text(params_node, source_bytes),
            return_type=self.node_text(return_node, source_bytes),
            modifiers=modifiers,
            decorators=decorators,
            span=self.node_span(
                outer_node,
                decl_node=func_node if outer_node is not func_node else None,
            ),
        )

    def _extract_class(
        self,
        class_node: Node,
        source_bytes: bytes,
        *,
        outer_node: Node,
        decorators: tuple[str, ...],
        scope_prefix: str,
    ) -> ClassEntry:
        name_node = class_node.child_by_field_name("name")
        superclasses_node = class_node.child_by_field_name("superclasses")
        body_node = class_node.child_by_field_name("body")

        name = self.node_text(name_node, source_bytes).strip() or "<anonymous>"
        qualified_name = f"{scope_prefix}.{name}" if scope_prefix else name

        bases: tuple[str, ...] = ()
        if superclasses_node is not None:
            bases = tuple(
                self.node_text(arg, source_bytes).strip()
                for arg in self.named_children(superclasses_node)
                if self.node_text(arg, source_bytes).strip()
            )

        cls = ClassEntry(
            name=name,
            qualified_name=qualified_name,
            kind="class",
            bases=bases,
            decorators=decorators,
            span=self.node_span(
                outer_node,
                decl_node=class_node if outer_node is not class_node else None,
            ),
        )

        seen_fields: set[str] = set()
        if body_node is not None:
            for child in self.named_children(body_node):
                if child.type == "expression_statement":
                    for fld in self._extract_class_attributes(child, source_bytes):
                        if fld.name not in seen_fields:
                            seen_fields.add(fld.name)
                            cls.fields.append(fld)
                elif child.type in (
                    "function_definition",
                    "decorated_definition",
                    "class_definition",
                ):
                    fn, nested_cls = self._extract_definition(
                        child,
                        source_bytes,
                        scope_prefix=qualified_name,
                    )
                    if fn is not None:
                        cls.methods.append(fn)
                        if fn.name in ("__init__", "__post_init__"):
                            target_fn = (
                                child.child_by_field_name("definition")
                                if child.type == "decorated_definition"
                                else child
                            )
                            if target_fn is not None:
                                for fld in self._extract_self_attributes(
                                    target_fn, source_bytes
                                ):
                                    if fld.name not in seen_fields:
                                        seen_fields.add(fld.name)
                                        cls.fields.append(fld)
                    elif nested_cls is not None:
                        cls.nested_types.append(nested_cls)

        return cls

    def _extract_class_attributes(
        self,
        stmt: Node,
        source_bytes: bytes,
    ) -> list[FieldEntry]:
        fields: list[FieldEntry] = []
        for child in self.named_children(stmt):
            if child.type != "assignment":
                continue
            left = child.child_by_field_name("left")
            if left is None or left.type != "identifier":
                continue
            name = self.node_text(left, source_bytes).strip()
            if not name:
                continue
            type_node = child.child_by_field_name("type")
            right_node = child.child_by_field_name("right")
            fields.append(
                FieldEntry(
                    name=name,
                    type_annotation=self.node_text(type_node, source_bytes),
                    default_value=self.node_text(right_node, source_bytes),
                    span=self.node_span(stmt),
                )
            )
        return fields

    def _extract_self_attributes(
        self,
        func_node: Node,
        source_bytes: bytes,
    ) -> list[FieldEntry]:
        body = func_node.child_by_field_name("body")
        if body is None:
            return []

        collected: list[FieldEntry] = []

        def _walk(node: Node) -> None:
            for child in self.named_children(node):
                if child.type in (
                    "function_definition",
                    "class_definition",
                    "decorated_definition",
                ):
                    continue
                if child.type == "assignment":
                    left = child.child_by_field_name("left")
                    if left is not None and left.type == "attribute":
                        obj = left.child_by_field_name("object")
                        attr = left.child_by_field_name("attribute")
                        if (
                            obj is not None
                            and attr is not None
                            and self.node_text(obj, source_bytes).strip() == "self"
                        ):
                            attr_name = self.node_text(attr, source_bytes).strip()
                            if attr_name:
                                type_node = child.child_by_field_name("type")
                                right_node = child.child_by_field_name("right")
                                right_text = self.node_text(
                                    right_node, source_bytes
                                ).strip()
                                # Omit trivial `self.x = x` echo; keep literals/expressions.
                                default_val = "" if right_text == attr_name else right_text
                                collected.append(
                                    FieldEntry(
                                        name=f"self.{attr_name}",
                                        type_annotation=self.node_text(
                                            type_node, source_bytes
                                        ),
                                        default_value=default_val,
                                        span=self.node_span(child),
                                    )
                                )
                    continue
                _walk(child)

        _walk(body)
        return collected