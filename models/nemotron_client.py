"""OpenAI-compatible / NVIDIA NIM streaming client supporting Laguna XS 2.1 and Nemotron models."""

from __future__ import annotations

import json
import os
import queue
import random
import threading
import time
from typing import Any, Sequence

import httpx

from models.base import ModelApiError, ModelCancelledError, ModelResponse
from models.key_rotator import ApiKeyRotator

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_LAGUNA_MODEL = "poolside/laguna-xs-2.1"
DEFAULT_BOLT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_LIGHTNING_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
DEFAULT_MODEL = DEFAULT_LAGUNA_MODEL
DEFAULT_MAX_RETRIES = 16
DEFAULT_SILENCE_TIMEOUT_SEC = 120.0
DEFAULT_RETRY_BACKOFF_SEC = 1.0
DEFAULT_TEMPERATURE = 0.75
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 20

_NON_RETRYABLE_STATUS_CODES = frozenset({400, 404, 413, 422})
_AUTH_STATUS_CODES = frozenset({401, 403})


class _HttpStatusError(RuntimeError):
    """HTTP error raised when the model endpoint returns a non-2xx status."""

    def __init__(
        self,
        status_code: int,
        body: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(f"API HTTP {status_code}: {body[:500]}")
        self.status_code = status_code
        self.body = body
        self.retry_after = retry_after


def _default_key_rotator() -> ApiKeyRotator:
    for env_var in ("NVIDIA_API_KEY", "OPENAI_API_KEY"):
        if os.environ.get(env_var, "").strip():
            return ApiKeyRotator.from_env(env_var)
    raise ValueError("No API key found in NVIDIA_API_KEY or OPENAI_API_KEY.")


def _parse_retry_after(raw_header: str | None) -> float | None:
    if not raw_header:
        return None
    try:
        seconds = float(raw_header.strip())
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return min(seconds, 60.0)


def _sleep_cancellable(seconds: float, stop_event: threading.Event | None) -> None:
    if seconds <= 0:
        return
    if stop_event is not None:
        if stop_event.wait(timeout=seconds):
            raise ModelCancelledError("Request cancelled by stop signal.")
    else:
        time.sleep(seconds)


def _serialize_tool_calls(raw_calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls, start=1):
        fn = call.get("function") or {}
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            args_str = raw_args if raw_args.strip() else "{}"
        else:
            args_str = json.dumps(
                raw_args if raw_args is not None else {},
                ensure_ascii=False,
            )
        call_id = str(call.get("id") or f"call_{idx}")
        serialized.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": args_str,
                },
            }
        )
    return serialized


def _convert_messages(
    *,
    question: str | None,
    messages: Sequence[dict[str, Any]] | None,
    system_instruction: str | None,
) -> list[dict[str, Any]]:
    api_messages: list[dict[str, Any]] = []
    has_leading_system = bool(
        messages and str(messages[0].get("role", "")).strip().lower() == "system"
    )
    if system_instruction is not None and system_instruction.strip() and not has_leading_system:
        api_messages.append({"role": "system", "content": system_instruction})

    if messages is None:
        assert question is not None
        api_messages.append({"role": "user", "content": question})
        return api_messages

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        if role in {"system", "user"}:
            api_messages.append({"role": role, "content": str(msg.get("content") or "")})
            continue

        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            raw_content = msg.get("content")
            content_str = str(raw_content) if raw_content is not None else ""
            raw_calls = msg.get("tool_calls") or ()
            if raw_calls:
                entry["tool_calls"] = _serialize_tool_calls(raw_calls)
                entry["content"] = content_str if content_str else None
            else:
                entry["content"] = content_str

            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                entry["reasoning_content"] = reasoning
            api_messages.append(entry)
            continue

        if role == "tool":
            tool_entry: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": str(msg.get("tool_call_id") or ""),
                "content": str(msg.get("content") or ""),
            }
            name = str(msg.get("name") or "").strip()
            if name:
                tool_entry["name"] = name
            api_messages.append(tool_entry)
            continue

        raise ValueError(f"Unsupported message role: {role!r}")

    return api_messages


def _build_payload(
    *,
    model: str,
    base_url: str,
    question: str | None,
    messages: Sequence[dict[str, Any]] | None,
    include_thoughts: bool,
    system_instruction: str | None,
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    max_output_tokens: int | None,
    tools: Sequence[dict[str, Any]] | None,
) -> dict[str, Any]:
    api_messages = _convert_messages(
        question=question,
        messages=messages,
        system_instruction=system_instruction,
    )

    payload: dict[str, Any] = {
        "model": model,
        "messages": api_messages,
        "temperature": temperature,
        "stream": True,
    }
    if top_p is not None:
        payload["top_p"] = top_p

    model_lower = model.lower()
    is_nvidia_nim = "nvidia.com" in base_url.lower()
    if top_k is not None and (is_nvidia_nim or "nemotron" in model_lower or "laguna" in model_lower):
        payload["top_k"] = top_k
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens

    if "nemotron" in model_lower or "laguna" in model_lower:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(include_thoughts)}

    if tools:
        payload["tools"] = list(tools)
        payload["tool_choice"] = "auto"
    return payload


def _normalize_tool_calls(raw_calls: dict[int, dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    normalized: list[dict[str, Any]] = []
    for index in sorted(raw_calls):
        call = raw_calls[index]
        if not call.get("id"):
            call["id"] = f"call_{index + 1}"
        fn = call["function"]
        raw_args = fn["arguments"]
        if isinstance(raw_args, str):
            stripped = raw_args.strip()
            if not stripped:
                fn["arguments"] = {}
            else:
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        fn["arguments"] = parsed
                except json.JSONDecodeError:
                    pass
        normalized.append(call)
    return tuple(normalized)


def _stream_once(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    silence_timeout_sec: float,
    stop_event: threading.Event | None = None,
) -> ModelResponse:
    """Execute one streaming OpenAI-compatible request with silence timeout and cancellation."""
    if stop_event is not None and stop_event.is_set():
        raise ModelCancelledError("Request cancelled by stop signal.")

    event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
    worker_abort = threading.Event()
    endpoint = f"{base_url.rstrip('/')}/chat/completions"

    def _worker() -> None:
        client: httpx.Client | None = None
        try:
            client = httpx.Client(
                timeout=httpx.Timeout(
                    connect=15.0,
                    read=silence_timeout_sec,
                    write=15.0,
                    pool=15.0,
                )
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                    raise _HttpStatusError(resp.status_code, body, retry_after=retry_after)
                for line in resp.iter_lines():
                    if worker_abort.is_set() or (stop_event is not None and stop_event.is_set()):
                        break
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    event_queue.put(("chunk", chunk))
            if not worker_abort.is_set() and not (stop_event is not None and stop_event.is_set()):
                event_queue.put(("done", None))
        except Exception as exc:  # noqa: BLE001
            if not worker_abort.is_set() and not (stop_event is not None and stop_event.is_set()):
                event_queue.put(("error", exc))
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    thoughts_parts: list[str] = []
    answer_parts: list[str] = []
    streamed_tool_calls: dict[int, dict[str, Any]] = {}
    last_activity = time.monotonic()

    while True:
        if stop_event is not None and stop_event.is_set():
            worker_abort.set()
            raise ModelCancelledError("Request cancelled by stop signal.")

        try:
            kind, item = event_queue.get(timeout=0.2)
            last_activity = time.monotonic()
        except queue.Empty:
            if time.monotonic() - last_activity >= silence_timeout_sec:
                worker_abort.set()
                raise TimeoutError(
                    f"Model API silent for more than {silence_timeout_sec:.1f}s."
                )
            continue

        if kind == "done":
            break
        if kind == "error":
            raise item

        choices = item.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            thoughts_parts.append(reasoning)
        content = delta.get("content")
        if content:
            answer_parts.append(content)
        for tool_delta in delta.get("tool_calls") or []:
            index = int(tool_delta.get("index", 0))
            call = streamed_tool_calls.setdefault(
                index,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tool_delta.get("id"):
                call["id"] += tool_delta["id"]
            function_delta = tool_delta.get("function") or {}
            if function_delta.get("name"):
                call["function"]["name"] += function_delta["name"]
            if function_delta.get("arguments"):
                call["function"]["arguments"] += function_delta["arguments"]

    return ModelResponse(
        thoughts="".join(thoughts_parts),
        answer="".join(answer_parts),
        tool_calls=_normalize_tool_calls(streamed_tool_calls),
    )


class NemotronClient:
    """NVIDIA NIM / OpenAI-compatible streaming client with multi-turn tool calls."""

    def __init__(
        self,
        key_rotator: ApiKeyRotator | Sequence[str] | None = None,
        *,
        model: str | None = None,
        base_url: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        silence_timeout_sec: float = DEFAULT_SILENCE_TIMEOUT_SEC,
        retry_backoff_sec: float = DEFAULT_RETRY_BACKOFF_SEC,
        temperature: float | None = None,
        top_p: float | None = DEFAULT_TOP_P,
        top_k: int | None = DEFAULT_TOP_K,
        max_output_tokens: int | None = None,
        system_instruction: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if silence_timeout_sec <= 0:
            raise ValueError("silence_timeout_sec must be > 0.")
        if retry_backoff_sec < 0:
            raise ValueError("retry_backoff_sec must be >= 0.")

        if key_rotator is None:
            self.key_rotator = _default_key_rotator()
        elif isinstance(key_rotator, ApiKeyRotator):
            self.key_rotator = key_rotator
        else:
            self.key_rotator = ApiKeyRotator(key_rotator)

        self.model = (
            model
            or os.environ.get("LAGUNA_MODEL", "").strip()
            or os.environ.get("NEMOTRON_MODEL", "").strip()
            or os.environ.get("OPENAI_MODEL", "").strip()
            or DEFAULT_MODEL
        )
        self.base_url = (
            base_url
            or os.environ.get("NEMOTRON_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or DEFAULT_BASE_URL
        )
        self.max_retries = max_retries
        self.silence_timeout_sec = silence_timeout_sec
        self.retry_backoff_sec = retry_backoff_sec
        self.temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE
        self.top_p = top_p
        self.top_k = top_k
        self.max_output_tokens = max_output_tokens
        self.system_instruction = system_instruction
        self.stop_event = stop_event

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
        tools: Sequence[dict[str, Any]] | None = None,
        stop_event: threading.Event | None = None,
    ) -> ModelResponse:
        """Send a single prompt or multi-turn message list to the chat completions API."""
        if messages is not None:
            if not messages:
                raise ValueError("messages must be a non-empty sequence.")
            if question is not None and question.strip():
                raise ValueError("Pass either 'question' or 'messages', not both.")
        elif not question or not question.strip():
            raise ValueError("question must be a non-empty string.")

        effective_stop = stop_event if stop_event is not None else self.stop_event
        effective_top_k = top_k if top_k is not None else self.top_k
        payload = _build_payload(
            model=self.model,
            base_url=self.base_url,
            question=question,
            messages=messages,
            include_thoughts=include_thoughts,
            system_instruction=(
                system_instruction if system_instruction is not None else self.system_instruction
            ),
            temperature=temperature if temperature is not None else self.temperature,
            top_p=top_p if top_p is not None else self.top_p,
            top_k=effective_top_k,
            max_output_tokens=(
                max_output_tokens if max_output_tokens is not None else self.max_output_tokens
            ),
            tools=tools,
        )

        last_error: Exception | None = None
        total_attempts = self.max_retries + 1
        has_multiple_keys = len(self.key_rotator) > 1

        for attempt in range(total_attempts):
            if effective_stop is not None and effective_stop.is_set():
                raise ModelCancelledError("Request cancelled by stop signal.")

            try:
                api_key, key_wait = self.key_rotator.acquire_key()
            except RuntimeError as exc:
                raise ModelApiError(str(exc)) from exc

            _sleep_cancellable(key_wait, effective_stop)

            try:
                return _stream_once(
                    base_url=self.base_url,
                    api_key=api_key,
                    payload=payload,
                    silence_timeout_sec=self.silence_timeout_sec,
                    stop_event=effective_stop,
                )
            except ModelCancelledError:
                raise
            except _HttpStatusError as exc:
                last_error = exc
                if exc.status_code in _NON_RETRYABLE_STATUS_CODES:
                    raise ModelApiError(
                        f"Non-retryable model API error (HTTP {exc.status_code}): {exc.body[:500]}"
                    ) from exc

                if exc.status_code in _AUTH_STATUS_CODES:
                    self.key_rotator.mark_disabled(api_key)
                    if not self.key_rotator.has_usable_keys():
                        raise ModelApiError(
                            f"All API keys were rejected (HTTP {exc.status_code}): {exc.body[:500]}"
                        ) from exc
                    continue

                if exc.status_code == 429:
                    cooldown = (
                        exc.retry_after
                        if exc.retry_after is not None
                        else min(30.0, max(self.retry_backoff_sec, 1.0) * (2 ** min(attempt, 5)))
                    )
                    self.key_rotator.mark_cooldown(api_key, cooldown)
                    if has_multiple_keys and attempt + 1 < total_attempts:
                        continue

                if exc.status_code >= 500 and has_multiple_keys:
                    self.key_rotator.mark_cooldown(
                        api_key,
                        min(8.0, max(self.retry_backoff_sec, 0.5) * (1.5 ** min(attempt, 4))),
                    )

                if attempt + 1 < total_attempts and self.retry_backoff_sec > 0:
                    exp_wait = min(20.0, self.retry_backoff_sec * (1.5 ** min(attempt, 7)))
                    jittered = exp_wait * (0.8 + 0.4 * random.random())
                    _sleep_cancellable(jittered, effective_stop)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < total_attempts and self.retry_backoff_sec > 0:
                    exp_wait = min(20.0, self.retry_backoff_sec * (1.5 ** min(attempt, 7)))
                    jittered = exp_wait * (0.8 + 0.4 * random.random())
                    _sleep_cancellable(jittered, effective_stop)

        raise ModelApiError(
            f"Model API call failed after {total_attempts} attempts: {last_error}"
        ) from last_error