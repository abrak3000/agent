"""Data models and exception definitions for the simplified decider module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class DeciderError(Exception):
    """Base exception for Decider errors."""


class DeciderConfigError(DeciderError):
    """Raised when configuration or request payload is invalid."""


class DeciderNotLoadedError(DeciderError):
    """Raised when an operation requires a loaded runtime that is currently unloaded."""


@dataclass(frozen=True, slots=True)
class RuntimeStatus:
    """Lightweight snapshot of the MLX runtime state."""

    loaded: bool = False
    model_dir: str | None = None
    backend: str | None = "mlx"
    bits: int | None = 4
    mode: str | None = "separate"
    locate_enabled: bool = True


@dataclass(frozen=True, slots=True)
class LocateSpan:
    """Extracted text span with character offsets in state."""

    start: int
    end: int
    text: str
    score: float


@dataclass(frozen=True, slots=True)
class LocateResult:
    """Result of a locate question containing matched text spans."""

    spans: list[LocateSpan] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class NoulResult:
    """Result of a binary yes/no (noul) question."""

    answer: bool
    p_true: float
    p_false: float
    confidence: float
    raw_logits: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ChoiceResult:
    """Result of a multiple-choice question."""

    choice: str
    probabilities: dict[str, float]
    confidence: float
    raw_logits: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """Result of a rubric scoring question."""

    score: float
    rounded_level: int
    probabilities: list[float]
    legend: Any = None
    confidence: float = 1.0
    raw_logits: list[float] | None = None
