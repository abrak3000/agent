"""Two-block Dialog History with 4000-token uncompressed buffer and 3000-token compressed window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from runtime.tokenizer import count_tokens

MAX_UNCOMPRESSED_TOKENS = 4_000
TARGET_EVICTION_TOKENS = 2_000
MAX_COMPRESSED_TOKENS = 3_000

SummarizerFn = Callable[[str], str]


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """Single chronological message block in Dialog History without special priorities."""

    role: str
    content: str

    def render(self) -> str:
        return f"[{self.role}]\n{self.content}"


class DialogHistoryStore:
    """Two-block history: sliding compressed window (prepend) and uncompressed active buffer.

    Plans (``todo_state``) are never stored in history.
    """

    def __init__(
        self,
        *,
        max_uncompressed_tokens: int = MAX_UNCOMPRESSED_TOKENS,
        max_compressed_tokens: int = MAX_COMPRESSED_TOKENS,
    ) -> None:
        self.max_uncompressed_tokens = max_uncompressed_tokens
        self.max_compressed_tokens = max_compressed_tokens
        self._compressed_chunks: list[str] = []
        self._uncompressed: list[HistoryEntry] = []

    @property
    def compressed_chunks(self) -> tuple[str, ...]:
        return tuple(self._compressed_chunks)

    @property
    def uncompressed_entries(self) -> tuple[HistoryEntry, ...]:
        return tuple(self._uncompressed)

    def clone(self) -> DialogHistoryStore:
        copied = DialogHistoryStore(
            max_uncompressed_tokens=self.max_uncompressed_tokens,
            max_compressed_tokens=self.max_compressed_tokens,
        )
        copied._compressed_chunks = list(self._compressed_chunks)
        copied._uncompressed = list(self._uncompressed)
        return copied

    def add_user_message(self, text: str) -> None:
        """Add user prompt, reply, or clarification to uncompressed history."""
        cleaned = text.strip()
        if cleaned:
            self._uncompressed.append(HistoryEntry(role="user", content=cleaned))

    def add_summary(self, role: str, summary: str) -> None:
        """Add role summary to uncompressed history."""
        cleaned = summary.strip()
        if cleaned:
            self._uncompressed.append(HistoryEntry(role=role, content=cleaned))

    def _uncompressed_text(self) -> str:
        return "\n\n".join(e.render() for e in self._uncompressed)

    def _compressed_text(self) -> str:
        return "\n\n".join(self._compressed_chunks)

    def compress_if_needed(self, summarizer: SummarizerFn | None = None) -> bool:
        """Compress ~2000 tokens of oldest whole entries when uncompressed buffer exceeds 4000 tokens."""
        raw_text = self._uncompressed_text()
        if count_tokens(raw_text) <= self.max_uncompressed_tokens or len(self._uncompressed) <= 1:
            return False

        # Accumulate oldest whole entries until eviction slice reaches or exceeds TARGET_EVICTION_TOKENS.
        evicted: list[HistoryEntry] = []
        evicted_tokens = 0
        while self._uncompressed and len(self._uncompressed) > 1:
            nxt = self._uncompressed[0]
            nxt_toks = count_tokens(nxt.render())
            evicted.append(self._uncompressed.pop(0))
            evicted_tokens += nxt_toks
            if evicted_tokens >= TARGET_EVICTION_TOKENS:
                break

        if not evicted:
            return False

        evicted_text = "\n\n".join(e.render() for e in evicted)
        compressed_item = ""
        if summarizer is not None:
            try:
                compressed_item = summarizer(evicted_text).strip()
            except Exception:  # noqa: BLE001
                pass

        if not compressed_item:
            lines = [f"- [{e.role}] {e.content.splitlines()[0]}" for e in evicted if e.content]
            compressed_item = "\n".join(lines)

        if compressed_item:
            # Result of compression is prepended to the beginning of the compressed history block.
            self._compressed_chunks.insert(0, compressed_item)

        # Sliding window: keep compressed block within max_compressed_tokens by dropping oldest tail chunks.
        while self._compressed_chunks:
            full_comp = self._compressed_text()
            if count_tokens(full_comp) <= self.max_compressed_tokens:
                break
            self._compressed_chunks.pop()

        return True

    def render(self, max_tokens: int | None = None) -> tuple[str, int]:
        """Render compressed block (if present) followed by uncompressed block."""
        sections: list[str] = []
        comp_text = self._compressed_text()
        if comp_text.strip():
            sections.append(f"## Compressed History\n{comp_text.strip()}")

        uncomp_text = self._uncompressed_text()
        if uncomp_text.strip():
            sections.append(f"## Recent Dialog History\n{uncomp_text.strip()}")

        rendered = "\n\n".join(sections)
        toks = count_tokens(rendered)
        if max_tokens is None or toks <= max_tokens or max_tokens <= 0:
            return rendered, toks

        # If rendering must fit an explicit tighter limit, trim compressed tail first, then oldest uncompressed.
        comp_view = list(self._compressed_chunks)
        uncomp_view = list(self._uncompressed)

        while comp_view:
            comp_view.pop()
            sec: list[str] = []
            if comp_view:
                sec.append(f"## Compressed History\n{chr(10).join(comp_view)}")
            if uncomp_view:
                sec.append(f"## Recent Dialog History\n{chr(10).join(e.render() for e in uncomp_view)}")
            candidate = "\n\n".join(sec)
            toks = count_tokens(candidate)
            if toks <= max_tokens:
                return candidate, toks

        while len(uncomp_view) > 1:
            uncomp_view.pop(0)
            candidate = f"## Recent Dialog History\n" + "\n\n".join(e.render() for e in uncomp_view)
            toks = count_tokens(candidate)
            if toks <= max_tokens:
                return candidate, toks

        return (
            uncomp_view[0].render() if uncomp_view else "",
            count_tokens(uncomp_view[0].render()) if uncomp_view else 0,
        )