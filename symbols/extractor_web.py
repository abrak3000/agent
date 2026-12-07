"""Tree-sitter symbol extractors for CSS stylesheets and HTML documents."""

from __future__ import annotations

from tree_sitter import Language, Node

from .models import (
    CssKeyframeEntry,
    CssMediaBlockEntry,
    CssRuleEntry,
    CssSymbolTable,
    CssVariableEntry,
    HtmlEmbeddedBlock,
    HtmlHeadItem,
    HtmlNodeEntry,
    HtmlSymbolTable,
    ImportEntry,
)
from .extractors import BaseExtractor

_HTML_SEMANTIC_TAGS = frozenset(
    {
        "html",
        "body",
        "header",
        "nav",
        "main",
        "section",
        "article",
        "aside",
        "footer",
        "form",
        "dialog",
        "table",
        "template",
        "slot",
        "svg",
        "canvas",
        "video",
        "audio",
    }
)

_HTML_IMPORTANT_ATTRS = (
    "action",
    "method",
    "name",
    "type",
    "role",
    "href",
    "src",
    "data-testid",
    "data-component",
)

_HTML_KEEP_META_NAMES = frozenset({"description", "viewport", "robots"})
_HTML_KEEP_LINK_RELS = frozenset({"stylesheet", "canonical", "manifest", "icon"})


class CssExtractor(BaseExtractor):
    """Extracts at-rules, CSS variables, keyframes, style rules, and media blocks."""

    language_name = "css"
    extensions = (".css",)

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_css

        return Language(tree_sitter_css.language())

    def extract(
        self,
        root: Node,
        source_bytes: bytes,
        file_path: str,
        *,
        line_count: int,
        token_count: int,
    ) -> CssSymbolTable:
        table = CssSymbolTable(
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
                "charset_statement",
                "namespace_statement",
            ):
                table.at_rules.append(
                    ImportEntry(
                        text=self.node_text(child, source_bytes).strip(),
                        span=self.node_span(child),
                    )
                )
            elif node_type == "keyframes_statement":
                kf = self._extract_keyframes(child, source_bytes)
                if kf is not None:
                    table.keyframes.append(kf)
            elif node_type in ("media_statement", "supports_statement"):
                media_block = self._extract_media_block(
                    child,
                    source_bytes,
                    variables_out=table.variables,
                )
                if media_block is not None:
                    table.media_blocks.append(media_block)
            elif node_type == "at_rule":
                block = self._find_child_of_type(child, "block")
                if block is not None:
                    media_block = self._extract_media_block(
                        child,
                        source_bytes,
                        variables_out=table.variables,
                    )
                    if media_block is not None:
                        table.media_blocks.append(media_block)
                else:
                    table.at_rules.append(
                        ImportEntry(
                            text=self.node_text(child, source_bytes).strip(),
                            span=self.node_span(child),
                        )
                    )
            elif node_type == "rule_set":
                rule = self._extract_rule_set(
                    child,
                    source_bytes,
                    scope_prefix="",
                    variables_out=table.variables,
                )
                if rule is not None:
                    # Avoid duplicating `:root` custom-property-only blocks in RULES.
                    is_pure_root_vars = (
                        rule.selector == ":root"
                        and rule.properties
                        and all(prop.startswith("--") for prop in rule.properties)
                    )
                    if not is_pure_root_vars:
                        table.rules.append(rule)

        return table

    def _find_child_of_type(self, node: Node, node_type: str) -> Node | None:
        for child in self.named_children(node):
            if child.type == node_type:
                return child
        return None

    def _extract_rule_set(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        scope_prefix: str,
        variables_out: list[CssVariableEntry],
    ) -> CssRuleEntry | None:
        selectors_node = self._find_child_of_type(node, "selectors")
        block_node = self._find_child_of_type(node, "block")

        if selectors_node is not None:
            selector = self.collapse_ws(self.node_text(selectors_node, source_bytes))
        elif block_node is not None:
            selector = self.collapse_ws(
                source_bytes[node.start_byte : block_node.start_byte].decode(
                    "utf-8", errors="replace"
                )
            )
        else:
            selector = self.collapse_ws(self.node_text(node, source_bytes))

        if not selector:
            return None

        qualified_selector = (
            f"{scope_prefix} > {selector}" if scope_prefix else selector
        )

        properties: list[str] = []
        seen_props: set[str] = set()
        if block_node is not None:
            for item in self.named_children(block_node):
                if item.type != "declaration":
                    continue
                prop_node = self._find_child_of_type(item, "property_name")
                prop_name = self.node_text(prop_node, source_bytes).strip()
                if not prop_name:
                    continue
                if prop_name.startswith("--"):
                    val_text = self._extract_declaration_value(item, source_bytes)
                    variables_out.append(
                        CssVariableEntry(
                            name=prop_name,
                            value=val_text,
                            scope=qualified_selector,
                            span=self.node_span(item),
                        )
                    )
                if prop_name not in seen_props:
                    seen_props.add(prop_name)
                    properties.append(prop_name)

        return CssRuleEntry(
            selector=selector,
            qualified_selector=qualified_selector,
            properties=tuple(properties),
            span=self.node_span(node),
        )

    def _extract_declaration_value(self, decl: Node, source_bytes: bytes) -> str:
        raw = self.node_text(decl, source_bytes).strip()
        if ":" not in raw:
            return ""
        value = raw.split(":", 1)[1].strip()
        if value.endswith(";"):
            value = value[:-1].strip()
        return value

    def _extract_keyframes(
        self,
        node: Node,
        source_bytes: bytes,
    ) -> CssKeyframeEntry | None:
        name_node = self._find_child_of_type(node, "keyframes_name")
        if name_node is None:
            for child in self.named_children(node):
                if child.type in ("identifier", "string_value"):
                    name_node = child
                    break

        name = self.node_text(name_node, source_bytes).strip()
        if not name:
            return None

        steps: list[str] = []
        block_list = self._find_child_of_type(node, "keyframe_block_list")
        if block_list is not None:
            for item in self.named_children(block_list):
                if item.type != "keyframe_block":
                    continue
                inner_block = self._find_child_of_type(item, "block")
                if inner_block is not None:
                    step_text = source_bytes[
                        item.start_byte : inner_block.start_byte
                    ].decode("utf-8", errors="replace")
                    cleaned = self.collapse_ws(step_text)
                    if cleaned:
                        steps.append(cleaned)

        return CssKeyframeEntry(
            name=name,
            steps=tuple(steps),
            span=self.node_span(node),
        )

    def _extract_media_block(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        variables_out: list[CssVariableEntry],
    ) -> CssMediaBlockEntry | None:
        block = self._find_child_of_type(node, "block")
        if block is None:
            return None

        query = self.collapse_ws(
            source_bytes[node.start_byte : block.start_byte].decode(
                "utf-8", errors="replace"
            )
        )
        if not query:
            return None

        nested_rules: list[CssRuleEntry] = []
        for child in self.named_children(block):
            if child.type == "rule_set":
                rule = self._extract_rule_set(
                    child,
                    source_bytes,
                    scope_prefix=query,
                    variables_out=variables_out,
                )
                if rule is not None:
                    nested_rules.append(rule)

        return CssMediaBlockEntry(
            query=query,
            rules=nested_rules,
            span=self.node_span(node),
        )


class HtmlExtractor(BaseExtractor):
    """Extracts head metadata, semantic DOM structure, and embedded style/script blocks."""

    language_name = "html"
    extensions = (".html", ".htm")

    @classmethod
    def get_tree_sitter_language(cls) -> Language:
        import tree_sitter_html

        return Language(tree_sitter_html.language())

    def extract(
        self,
        root: Node,
        source_bytes: bytes,
        file_path: str,
        *,
        line_count: int,
        token_count: int,
    ) -> HtmlSymbolTable:
        table = HtmlSymbolTable(
            file_path=file_path,
            language=self.language_name,
            line_count=line_count,
            token_count=token_count,
            parse_errors=root.has_error,
        )

        style_counter = [0]
        script_counter = [0]

        for child in self.named_children(root):
            self._walk_top_level(
                child,
                source_bytes,
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
            )

        return table

    def _walk_top_level(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        table: HtmlSymbolTable,
        style_counter: list[int],
        script_counter: list[int],
    ) -> None:
        if node.type in ("style_element", "script_element"):
            self._record_embedded_block(
                node,
                source_bytes,
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
            )
            return

        if node.type != "element":
            return

        tag, attrs = self._parse_element_header(node, source_bytes)
        if tag == "html":
            for child in self.named_children(node):
                self._walk_top_level(
                    child,
                    source_bytes,
                    table=table,
                    style_counter=style_counter,
                    script_counter=script_counter,
                )
            return

        if tag == "head":
            table.head_span = self.node_span(node)
            self._extract_head_contents(
                node,
                source_bytes,
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
            )
            return

        if tag == "body":
            body_entry = self._build_structural_node(
                node,
                tag=tag,
                attrs=attrs,
                source_bytes=source_bytes,
                parent_path="",
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
            )
            table.nodes.append(body_entry)
            return

        table.nodes.extend(
            self._collect_structural_children(
                node,
                source_bytes=source_bytes,
                parent_path="",
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
                include_self=True,
            )
        )

    def _parse_element_header(
        self,
        node: Node,
        source_bytes: bytes,
    ) -> tuple[str, dict[str, str]]:
        start_tag: Node | None = None
        for child in self.named_children(node):
            if child.type in (
                "start_tag",
                "self_closing_tag",
                "script_start_tag",
                "style_start_tag",
            ):
                start_tag = child
                break

        if start_tag is None:
            return "", {}

        tag_name = ""
        attrs: dict[str, str] = {}
        for child in self.named_children(start_tag):
            if child.type == "tag_name":
                tag_name = self.node_text(child, source_bytes).strip().lower()
            elif child.type == "attribute":
                attr_name = ""
                attr_val = ""
                for attr_child in self.named_children(child):
                    if attr_child.type == "attribute_name":
                        attr_name = self.node_text(attr_child, source_bytes).strip().lower()
                    elif attr_child.type == "quoted_attribute_value":
                        val_node = None
                        for q_child in self.named_children(attr_child):
                            if q_child.type == "attribute_value":
                                val_node = q_child
                                break
                        if val_node is not None:
                            attr_val = self.node_text(val_node, source_bytes)
                        else:
                            raw = self.node_text(attr_child, source_bytes).strip()
                            if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
                                attr_val = raw[1:-1]
                            else:
                                attr_val = raw
                    elif attr_child.type == "attribute_value":
                        attr_val = self.node_text(attr_child, source_bytes).strip()
                if attr_name:
                    attrs[attr_name] = attr_val

        if not tag_name:
            if node.type == "script_element":
                tag_name = "script"
            elif node.type == "style_element":
                tag_name = "style"

        return tag_name, attrs

    def _extract_head_contents(
        self,
        head_node: Node,
        source_bytes: bytes,
        *,
        table: HtmlSymbolTable,
        style_counter: list[int],
        script_counter: list[int],
    ) -> None:
        for child in self.named_children(head_node):
            if child.type == "style_element":
                self._record_embedded_block(
                    child,
                    source_bytes,
                    table=table,
                    style_counter=style_counter,
                    script_counter=script_counter,
                )
                continue

            if child.type == "script_element":
                _, attrs = self._parse_element_header(child, source_bytes)
                raw_text = self._extract_raw_text(child, source_bytes)
                if raw_text:
                    self._record_embedded_block(
                        child,
                        source_bytes,
                        table=table,
                        style_counter=style_counter,
                        script_counter=script_counter,
                    )
                if attrs:
                    summary = " ".join(
                        f"{k}={v}" if v else k for k, v in attrs.items()
                    )
                    table.head_meta.append(
                        HtmlHeadItem(
                            kind="script",
                            summary=summary,
                            span=self.node_span(child),
                        )
                    )
                continue

            if child.type != "element":
                continue

            tag, attrs = self._parse_element_header(child, source_bytes)
            if tag == "title":
                title_text = "".join(
                    self.node_text(grand, source_bytes)
                    for grand in self.named_children(child)
                    if grand.type == "text"
                ).strip()
                table.head_meta.append(
                    HtmlHeadItem(
                        kind="title",
                        summary=title_text or "<empty>",
                        span=self.node_span(child),
                    )
                )
            elif tag == "meta":
                meta_name = attrs.get("name", "").lower()
                if "charset" in attrs or meta_name in _HTML_KEEP_META_NAMES:
                    summary = " ".join(f"{k}={v}" if v else k for k, v in attrs.items())
                    table.head_meta.append(
                        HtmlHeadItem(
                            kind="meta",
                            summary=summary,
                            span=self.node_span(child),
                        )
                    )
            elif tag == "link":
                rel = attrs.get("rel", "").lower()
                if not rel or any(part in _HTML_KEEP_LINK_RELS for part in rel.split()):
                    summary = " ".join(f"{k}={v}" if v else k for k, v in attrs.items())
                    if summary:
                        table.head_meta.append(
                            HtmlHeadItem(
                                kind="link",
                                summary=summary,
                                span=self.node_span(child),
                            )
                        )
            elif tag == "base":
                summary = " ".join(f"{k}={v}" if v else k for k, v in attrs.items())
                if summary:
                    table.head_meta.append(
                        HtmlHeadItem(
                            kind="base",
                            summary=summary,
                            span=self.node_span(child),
                        )
                    )

    def _extract_raw_text(self, node: Node, source_bytes: bytes) -> str:
        parts = [
            self.node_text(child, source_bytes)
            for child in self.named_children(node)
            if child.type == "raw_text"
        ]
        return "".join(parts).strip()

    def _record_embedded_block(
        self,
        node: Node,
        source_bytes: bytes,
        *,
        table: HtmlSymbolTable,
        style_counter: list[int],
        script_counter: list[int],
    ) -> None:
        kind = "style" if node.type == "style_element" else "script"
        counter = style_counter if kind == "style" else script_counter
        idx = counter[0]
        counter[0] += 1

        _, attrs = self._parse_element_header(node, source_bytes)
        raw_text = self._extract_raw_text(node, source_bytes)
        if not raw_text and "src" in attrs:
            counter[0] -= 1
            return

        table.embedded_blocks.append(
            HtmlEmbeddedBlock(
                kind=kind,
                label=f"{kind}[{idx}]",
                attrs=attrs,
                preview=raw_text,
                span=self.node_span(node),
            )
        )

    def _should_keep_node(self, tag: str, attrs: dict[str, str]) -> bool:
        if not tag:
            return False
        if attrs.get("id"):
            return True
        if tag in _HTML_SEMANTIC_TAGS:
            return True
        if "-" in tag:
            return True
        if "role" in attrs or "data-testid" in attrs or "data-component" in attrs:
            return True
        return False

    def _node_selector_token(self, tag: str, attrs: dict[str, str]) -> str:
        elem_id = attrs.get("id", "").strip()
        if elem_id:
            return f"{tag}#{elem_id}"
        raw_classes = attrs.get("class", "").split()
        if raw_classes:
            return f"{tag}.{raw_classes[0]}"
        return tag

    def _build_structural_node(
        self,
        node: Node,
        *,
        tag: str,
        attrs: dict[str, str],
        source_bytes: bytes,
        parent_path: str,
        table: HtmlSymbolTable,
        style_counter: list[int],
        script_counter: list[int],
    ) -> HtmlNodeEntry:
        elem_id = attrs.get("id", "").strip()
        classes = tuple(attrs.get("class", "").split())
        key_attrs = {
            k: attrs[k]
            for k in _HTML_IMPORTANT_ATTRS
            if k in attrs and attrs[k]
        }

        token = self._node_selector_token(tag, attrs)
        lookup_key = f"{parent_path} > {token}" if parent_path else token

        entry = HtmlNodeEntry(
            tag=tag,
            element_id=elem_id,
            classes=classes,
            key_attrs=key_attrs,
            lookup_key=lookup_key,
            span=self.node_span(node),
        )

        for child in self.named_children(node):
            entry.children.extend(
                self._collect_structural_children(
                    child,
                    source_bytes=source_bytes,
                    parent_path=lookup_key,
                    table=table,
                    style_counter=style_counter,
                    script_counter=script_counter,
                    include_self=True,
                )
            )
        return entry

    def _collect_structural_children(
        self,
        node: Node,
        *,
        source_bytes: bytes,
        parent_path: str,
        table: HtmlSymbolTable,
        style_counter: list[int],
        script_counter: list[int],
        include_self: bool,
    ) -> list[HtmlNodeEntry]:
        if node.type in ("style_element", "script_element"):
            self._record_embedded_block(
                node,
                source_bytes,
                table=table,
                style_counter=style_counter,
                script_counter=script_counter,
            )
            return []

        if node.type != "element":
            return []

        tag, attrs = self._parse_element_header(node, source_bytes)
        if include_self and self._should_keep_node(tag, attrs):
            return [
                self._build_structural_node(
                    node,
                    tag=tag,
                    attrs=attrs,
                    source_bytes=source_bytes,
                    parent_path=parent_path,
                    table=table,
                    style_counter=style_counter,
                    script_counter=script_counter,
                )
            ]

        promoted: list[HtmlNodeEntry] = []
        for child in self.named_children(node):
            promoted.extend(
                self._collect_structural_children(
                    child,
                    source_bytes=source_bytes,
                    parent_path=parent_path,
                    table=table,
                    style_counter=style_counter,
                    script_counter=script_counter,
                    include_self=True,
                )
            )
        return promoted