"""Persistent Agent Notes accumulating in a sliding window up to 2,000 tokens."""

from __future__ import annotations

from runtime.protocol import NotesUpdate
from runtime.tokenizer import count_tokens

DEFAULT_MAX_NOTES_TOKENS = 2_000


def _fit_sliding_window(text: str, max_tokens: int) -> str:
    """Slide forward by dropping oldest lines from the top until text fits max_tokens."""
    cleaned = text.strip()
    if not cleaned or max_tokens <= 0:
        return ""
    if count_tokens(cleaned) <= max_tokens:
        return cleaned

    lines = cleaned.splitlines()
    kept: list[str] = []
    for line in reversed(lines):
        candidate = "\n".join([line, *kept]) if kept else line
        if count_tokens(candidate) <= max_tokens:
            kept.insert(0, line)
        else:
            break
    if kept:
        return "\n".join(kept)

    low_c, high_c = 0, len(cleaned)
    best_c = ""
    while low_c <= high_c:
        mid_c = (low_c + high_c) // 2
        candidate = cleaned[-mid_c:]
        if count_tokens(candidate) <= max_tokens:
            best_c = candidate
            low_c = mid_c + 1
        else:
            high_c = mid_c - 1
    return best_c.strip()


class AgentNotesStore:
    """Persistent notes accumulating across steps with automatic top-sliding window."""

    def __init__(
        self,
        initial_text: str = "",
        *,
        max_tokens: int = DEFAULT_MAX_NOTES_TOKENS,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0.")
        self.max_tokens = max_tokens
        self._text = _fit_sliding_window(initial_text, max_tokens)

    @property
    def text(self) -> str:
        return self._text

    @property
    def token_count(self) -> int:
        return count_tokens(self._text) if self._text else 0

    def clone(self) -> AgentNotesStore:
        return AgentNotesStore(self._text, max_tokens=self.max_tokens)

    def apply_update(self, update: NotesUpdate | None) -> None:
        """Apply an XML notes update; accumulates by default and ignores empty tags."""
        if update is None:
            return
        if update.mode == "clear":
            self._text = ""
            return

        incoming = update.content.strip()
        if not incoming:
            return

        if update.mode == "replace":
            self._text = _fit_sliding_window(incoming, self.max_tokens)
            return

        combined = f"{self._text}\n{incoming}".strip() if self._text else incoming
        self._text = _fit_sliding_window(combined, self.max_tokens)

    def render(self, max_tokens: int | None = None) -> tuple[str, int]:
        """Return notes text bounded by max_tokens and its token count."""
        limit = self.max_tokens if max_tokens is None else min(max_tokens, self.max_tokens)
        if not self._text:
            return "(empty)", count_tokens("(empty)")
        fitted = _fit_sliding_window(self._text, limit)
        return fitted, count_tokens(fitted)