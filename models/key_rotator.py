"""Thread-safe round-robin API key rotator with per-key cooldowns and health tracking."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Iterable


def _split_raw_keys(raw: str) -> list[str]:
    return [part.strip() for part in raw.replace("\n", ",").split(",") if part.strip()]


class ApiKeyRotator:
    """Thread-safe round-robin key selector supporting temporary cooldowns and disabling."""

    def __init__(self, keys: Iterable[str] | str) -> None:
        if isinstance(keys, str):
            keys = [keys]
        cleaned = [key.strip() for key in keys if isinstance(key, str) and key.strip()]
        if not cleaned:
            raise ValueError("ApiKeyRotator requires at least one non-empty API key.")
        self._keys = tuple(dict.fromkeys(cleaned))
        self._index: int = 0
        self._cooldowns: dict[str, float] = {}
        self._disabled: set[str] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env_var: str = "NVIDIA_API_KEY") -> ApiKeyRotator:
        """Load one or more keys for the given environment variable name."""
        raw = os.environ.get(env_var, "").strip()
        if raw:
            return cls(_split_raw_keys(raw))
        raise ValueError(f"No API key found in environment variable '{env_var}'.")

    @classmethod
    def from_file(cls, path: str | Path) -> ApiKeyRotator:
        """Load API keys from a text file (one key per line, ignoring '#' comments)."""
        file_path = Path(path)
        lines = file_path.read_text(encoding="utf-8").splitlines()
        keys = [
            line.strip()
            for line in lines
            if line.strip() and not line.lstrip().startswith("#")
        ]
        return cls(keys)

    def mark_cooldown(self, key: str, seconds: float) -> None:
        """Temporarily avoid selecting ``key`` for ``seconds``."""
        if seconds <= 0:
            return
        until = time.monotonic() + seconds
        with self._lock:
            prev = self._cooldowns.get(key, 0.0)
            if until > prev:
                self._cooldowns[key] = until

    def mark_disabled(self, key: str) -> None:
        """Permanently exclude ``key`` for the remainder of this rotator's lifetime."""
        with self._lock:
            if key in self._keys:
                self._disabled.add(key)

    def has_usable_keys(self) -> bool:
        """Return True if at least one key has not been permanently disabled."""
        with self._lock:
            return len(self._disabled) < len(self._keys)

    def acquire_key(self) -> tuple[str, float]:
        """Return ``(key, wait_seconds)`` for the next usable key.

        Prefers active keys whose cooldown has expired. If every usable key is
        cooling down, picks the one closest to expiry and returns the remaining
        wait duration in seconds.
        """
        with self._lock:
            total = len(self._keys)
            if len(self._disabled) >= total:
                raise RuntimeError("All configured API keys are invalid or disabled.")

            now = time.monotonic()
            candidates: list[tuple[int, str, float]] = []
            for offset in range(total):
                idx = (self._index + offset) % total
                candidate = self._keys[idx]
                if candidate in self._disabled:
                    continue
                remaining = max(0.0, self._cooldowns.get(candidate, 0.0) - now)
                if remaining <= 0.0:
                    self._index = (idx + 1) % total
                    return candidate, 0.0
                candidates.append((idx, candidate, remaining))

            best_idx, best_key, wait_sec = min(candidates, key=lambda item: item[2])
            self._index = (best_idx + 1) % total
            return best_key, wait_sec

    def next_key(self) -> str:
        """Return the next usable API key in round-robin order."""
        key, _ = self.acquire_key()
        return key

    def reset(self) -> None:
        """Reset rotation index, cooldowns, and disabled flags."""
        with self._lock:
            self._index = 0
            self._cooldowns.clear()
            self._disabled.clear()

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> ApiKeyRotator:
        return self

    def __next__(self) -> str:
        return self.next_key()