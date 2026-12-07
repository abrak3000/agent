"""Minimal MLX runtime for loading, querying, and unloading the Decider model."""

from __future__ import annotations

import gc
from pathlib import Path
import sys
from typing import Any, Sequence

from models.decider_models import DeciderConfigError, RuntimeStatus

_MODELS_DIR = Path(__file__).resolve().parent
DEFAULT_MLX_MODEL_DIR = _MODELS_DIR / "pplx-decider-flash-v1.3-4bit"


class DeciderRuntime:
    """Manages the in-memory Decider MLX model instance."""

    def __init__(self, model_dir: str | Path = DEFAULT_MLX_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir).resolve()
        self._decider: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True if model weights are loaded in memory."""
        return self._decider is not None

    def status(self) -> RuntimeStatus:
        """Return current status of the runtime."""
        return RuntimeStatus(
            loaded=self.is_loaded,
            model_dir=str(self.model_dir) if self.is_loaded else None,
            backend="mlx",
            bits=4,
            mode="separate",
            locate_enabled=True,
        )

    def load(self) -> None:
        """Load the MLX model into memory if not already loaded."""
        if self._decider is not None:
            return

        if not self.model_dir.is_dir():
            raise DeciderConfigError(f"Model directory does not exist: {self.model_dir}")

        model_dir_str = str(self.model_dir)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)

        try:
            from decider_mlx import Decider
        except ImportError as exc:
            raise DeciderConfigError(
                f"Failed to import decider_mlx from {self.model_dir}: {exc}"
            ) from exc

        self._decider = Decider.from_pretrained(self.model_dir, locate=True)

    def unload(self) -> None:
        """Unload the model and release memory/cache."""
        self._decider = None
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def run_decide(
        self,
        requests: dict[str, Any] | Sequence[dict[str, Any]],
        *,
        temperature: float | None = None,
        **_ignored: Any,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Run decision request(s), loading the model on-demand if necessary."""
        if self._decider is None:
            self.load()
        assert self._decider is not None
        return self._decider.decide(requests, temperature=temperature)


_DEFAULT_RUNTIME: DeciderRuntime | None = None


def get_default_runtime(model_dir: str | Path = DEFAULT_MLX_MODEL_DIR) -> DeciderRuntime:
    """Return the module-level default DeciderRuntime singleton."""
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None or _DEFAULT_RUNTIME.model_dir != Path(model_dir).resolve():
        _DEFAULT_RUNTIME = DeciderRuntime(model_dir)
    return _DEFAULT_RUNTIME


def unload_default_runtime() -> None:
    """Unload the default runtime singleton if loaded."""
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is not None:
        _DEFAULT_RUNTIME.unload()
        _DEFAULT_RUNTIME = None