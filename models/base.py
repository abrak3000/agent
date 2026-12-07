"""Shared model client protocol, normalized response types, and error classes."""

from __future__ import annotations

import threading
from typing import Any, NamedTuple, Protocol, Sequence


class ModelResponse(NamedTuple):
    """Structured response containing thoughts, text answer, tool calls, and provider parts."""

    thoughts: str
    answer: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    raw_parts: tuple[Any, ...] = ()


class ModelApiError(RuntimeError):
    """Raised when model API retries are exhausted or the provider returns a fatal error."""


class ModelCancelledError(ModelApiError):
    """Raised when an active request or retry loop is cancelled via stop_event."""


def assistant_message_from_response(response: ModelResponse) -> dict[str, Any]:
    """Build a normalized multi-turn assistant message from a ``ModelResponse``."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": response.answer,
    }
    if response.thoughts:
        message["reasoning_content"] = response.thoughts
    if response.tool_calls:
        message["tool_calls"] = list(response.tool_calls)
    if response.raw_parts:
        message["raw_parts"] = list(response.raw_parts)
    return message


class ModelClientLike(Protocol):
    """Minimal unified interface implemented by all model provider clients."""

    def ask(
        self,
        question: str | None = None,
        include_thoughts: bool = False,
        *,
        messages: Sequence[dict[str, Any]] | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_output_tokens: int | None = None,
        stop_event: threading.Event | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse: ...