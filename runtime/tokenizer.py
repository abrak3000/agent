"""Token counting utilities targeting the Gemma 4 tokenizer without loading model weights.

Primary mode loads only ``tokenizer.json`` (~32 MB) via Hugging Face ``tokenizers``
on CPU without ``torch`` or ``transformers``. Cached local copies are loaded
directly from disk without contacting the Hugging Face Hub. If offline or
unavailable, it falls back to ``tiktoken`` (``o200k_base``) and finally to a
UTF-8 byte heuristic.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Literal

DEFAULT_GEMMA_MODEL_ID = "google/gemma-4-E2B-it"
DEFAULT_TIKTOKEN_ENCODING = "o200k_base"
ENV_TOKENIZER_PATH = "GEMMA_TOKENIZER_PATH"
ENV_MODEL_ID = "GEMMA_TOKENIZER_MODEL_ID"

TokenizerBackend = Literal["auto", "gemma", "tiktoken", "heuristic"]

_LOGGER = logging.getLogger(__name__)
_LOCK = threading.Lock()
_CACHED_COUNTER: Callable[[str], int] | None = None
_CACHED_BACKEND_NAME: str | None = None
_CACHED_CONFIG: tuple[str, str, str] | None = None


def _find_candidate_tokenizer_path() -> Path | None:
    """Find a local Gemma tokenizer.json at the package root to avoid network requests."""
    package_root = Path(__file__).resolve().parent.parent
    candidate = package_root / "tokenizer.json"
    if candidate.is_file():
        return candidate
    return None


def _load_gemma_from_cache_or_hub(model_id: str) -> tuple[Any, str]:
    """Load ``tokenizer.json`` from local HF cache first; hit the Hub only if missing."""
    from tokenizers import Tokenizer

    try:
        from huggingface_hub import try_to_load_from_cache

        cached_path = try_to_load_from_cache(
            repo_id=model_id,
            filename="tokenizer.json",
        )
        if isinstance(cached_path, str) and Path(cached_path).is_file():
            return Tokenizer.from_file(cached_path), f"gemma-cache:{model_id}"
    except Exception:
        pass

    try:
        return (
            Tokenizer.from_pretrained(model_id, local_files_only=True),
            f"gemma-cache:{model_id}",
        )
    except Exception:
        pass

    return Tokenizer.from_pretrained(model_id), f"gemma-hf:{model_id}"


def _build_gemma_counter(
    *,
    model_id: str,
    tokenizer_path: str | None,
) -> tuple[Callable[[str], int], str]:
    """Load the Gemma 4 ``tokenizer.json`` dictionary and build a counter."""
    from tokenizers import Tokenizer

    resolved_path = tokenizer_path or os.environ.get(ENV_TOKENIZER_PATH)
    if resolved_path:
        path = Path(resolved_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        tokenizer = Tokenizer.from_file(str(path))
        backend_label = f"gemma-file:{path.name}"
    else:
        candidate_path = _find_candidate_tokenizer_path()
        if candidate_path:
            tokenizer = Tokenizer.from_file(str(candidate_path))
            backend_label = f"gemma-local:{candidate_path.name}"
        else:
            tokenizer, backend_label = _load_gemma_from_cache_or_hub(model_id)

    # Support both tokenizers 0.2x (Tokenizer.encode) and 1.0+ (compiled.encode).
    if not hasattr(tokenizer, "encode") and callable(getattr(tokenizer, "compile", None)):
        tokenizer = tokenizer.compile()

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return _count, backend_label


def _build_tiktoken_counter(
    encoding_name: str = DEFAULT_TIKTOKEN_ENCODING,
) -> tuple[Callable[[str], int], str]:
    """Build an approximate token counter using ``tiktoken``."""
    import tiktoken

    encoding = tiktoken.get_encoding(encoding_name)

    def _count(text: str) -> int:
        if not text:
            return 0
        return len(encoding.encode(text, disallowed_special=()))

    return _count, f"tiktoken:{encoding_name}"


def _build_heuristic_counter() -> tuple[Callable[[str], int], str]:
    """Fallback byte-based estimator used when no tokenizer package is available."""

    def _count(text: str) -> int:
        if not text:
            return 0
        return max(1, (len(text.encode("utf-8")) + 3) // 4)

    return _count, "heuristic:utf8-div4"


def _resolve_counter(
    *,
    backend: TokenizerBackend,
    model_id: str,
    tokenizer_path: str | None,
) -> tuple[Callable[[str], int], str]:
    if backend == "gemma":
        return _build_gemma_counter(model_id=model_id, tokenizer_path=tokenizer_path)

    if backend == "tiktoken":
        return _build_tiktoken_counter()

    if backend == "heuristic":
        return _build_heuristic_counter()

    # Auto mode: Gemma tokenizer.json -> tiktoken o200k_base -> UTF-8 heuristic.
    try:
        return _build_gemma_counter(model_id=model_id, tokenizer_path=tokenizer_path)
    except Exception as exc:
        _LOGGER.debug("Gemma tokenizer unavailable (%s); falling back to tiktoken.", exc)

    try:
        return _build_tiktoken_counter()
    except Exception as exc:
        _LOGGER.debug("tiktoken unavailable (%s); falling back to UTF-8 heuristic.", exc)

    return _build_heuristic_counter()


def _get_or_init_counter(
    *,
    backend: TokenizerBackend = "auto",
    model_id: str | None = None,
    tokenizer_path: str | None = None,
) -> tuple[Callable[[str], int], str]:
    global _CACHED_COUNTER, _CACHED_BACKEND_NAME, _CACHED_CONFIG

    effective_model_id = model_id or os.environ.get(ENV_MODEL_ID, DEFAULT_GEMMA_MODEL_ID)
    effective_path = tokenizer_path or os.environ.get(ENV_TOKENIZER_PATH) or ""
    config_key = (backend, effective_model_id, effective_path)

    with _LOCK:
        if (
            _CACHED_COUNTER is not None
            and _CACHED_BACKEND_NAME is not None
            and _CACHED_CONFIG == config_key
        ):
            return _CACHED_COUNTER, _CACHED_BACKEND_NAME

        counter, backend_name = _resolve_counter(
            backend=backend,
            model_id=effective_model_id,
            tokenizer_path=effective_path or None,
        )
        _CACHED_COUNTER = counter
        _CACHED_BACKEND_NAME = backend_name
        _CACHED_CONFIG = config_key
        return counter, backend_name


def count_tokens(
    text: str,
    *,
    backend: TokenizerBackend = "auto",
    model_id: str | None = None,
    tokenizer_path: str | None = None,
) -> int:
    """Return the token count for ``text``.

    By default, loads only the Gemma 4 ``tokenizer.json`` vocabulary without
    downloading or running model weights. Falls back to ``tiktoken``
    (``o200k_base``) or a UTF-8 heuristic when offline or unconfigured.
    """
    if not text:
        return 0
    counter, _ = _get_or_init_counter(
        backend=backend,
        model_id=model_id,
        tokenizer_path=tokenizer_path,
    )
    return counter(text)


def get_tokenizer_backend(
    *,
    backend: TokenizerBackend = "auto",
    model_id: str | None = None,
    tokenizer_path: str | None = None,
) -> str:
    """Return the identifier of the active tokenizer backend."""
    _, backend_name = _get_or_init_counter(
        backend=backend,
        model_id=model_id,
        tokenizer_path=tokenizer_path,
    )
    return backend_name


def reset_tokenizer_cache() -> None:
    """Clear the cached tokenizer instance (primarily useful in tests)."""
    global _CACHED_COUNTER, _CACHED_BACKEND_NAME, _CACHED_CONFIG
    with _LOCK:
        _CACHED_COUNTER = None
        _CACHED_BACKEND_NAME = None
        _CACHED_CONFIG = None