"""OpenAI/DeepSeek-compatible HTTP chat client with retries and cost accounting."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx
from pydantic import SecretStr

from mini_agent.config import Settings
from mini_agent.llm.base import LLMError, LLMResponse
from mini_agent.schemas import TokenUsage, ToolCallRecord
from mini_agent.trace.pricing import estimate_cost_usd

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _resolve_secret(value: str | SecretStr | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, SecretStr):
        raw = value.get_secret_value()
    else:
        raw = value
    stripped = raw.strip()
    return stripped or None


def _build_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _is_local_endpoint(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _parse_retry_after(headers: httpx.Headers, cap_s: float) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        delay = float(raw.strip())
    except ValueError:
        return None
    if delay < 0:
        return None
    return min(delay, cap_s)


def _extract_cached_tokens(raw_usage: dict[str, Any], prompt_tokens: int) -> int:
    cached: Any = raw_usage.get("prompt_cache_hit_tokens")
    if cached is None:
        details = raw_usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = details.get("cached_tokens")
    if cached is None:
        cached = raw_usage.get("cached_tokens")
    try:
        value = int(cached or 0)
    except (TypeError, ValueError):
        value = 0
    return max(0, min(value, prompt_tokens))


def _safe_int(value: Any) -> int:
    try:
        parsed = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


def _compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    try:
        return estimate_cost_usd(model, prompt_tokens, completion_tokens)
    except KeyError:
        return 0.0


def _parse_tool_calls(raw_calls: Any) -> list[ToolCallRecord]:
    if not raw_calls:
        return []
    if not isinstance(raw_calls, list):
        raise LLMError("Malformed LLM response: tool_calls must be a list")

    parsed: list[ToolCallRecord] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            raise LLMError("Malformed LLM response: each tool_call must be an object")
        func = item.get("function")
        if not isinstance(func, dict) or not func.get("name"):
            raise LLMError("Malformed LLM response: tool_call missing function.name")
        call_id = str(item.get("id") or f"call_{uuid4().hex[:12]}")
        raw_args = func.get("arguments", "{}")
        if isinstance(raw_args, dict):
            arguments = raw_args
        elif raw_args is None or raw_args == "":
            arguments = {}
        elif isinstance(raw_args, str):
            try:
                decoded = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise LLMError(
                    f"Malformed tool_call arguments JSON for {func['name']}: {exc}"
                ) from exc
            if not isinstance(decoded, dict):
                raise LLMError(
                    f"Malformed tool_call arguments for {func['name']}: expected JSON object"
                )
            arguments = decoded
        else:
            raise LLMError(
                f"Malformed tool_call arguments type for {func['name']}: {type(raw_args).__name__}"
            )
        parsed.append(ToolCallRecord(id=call_id, name=str(func["name"]), arguments=arguments))
    return parsed


class OpenAICompatLLM:
    """Synchronous OpenAI/DeepSeek-compatible chat client backed by httpx."""

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        model: str | None = None,
        settings: Settings | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 8.0,
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        cfg = settings if settings is not None else Settings()
        resolved_key = _resolve_secret(api_key if api_key is not None else cfg.api_key)
        resolved_base = (base_url if base_url is not None else cfg.base_url).strip()
        resolved_model = (model if model is not None else cfg.model).strip()

        if not resolved_base:
            raise ValueError("base_url must not be empty")
        if not resolved_model:
            raise ValueError("model must not be empty")
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative")

        self._api_key = resolved_key
        self.base_url = resolved_base
        self.model = resolved_model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_headers = dict(extra_headers or {})
        self._sleep = sleep_fn
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout_s)

    def configure(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        """Dynamically update endpoint, credentials or model at runtime."""
        if api_key is not None:
            self._api_key = _resolve_secret(api_key)
        if base_url is not None:
            cleaned = base_url.strip()
            if not cleaned:
                raise ValueError("base_url must not be empty")
            self.base_url = cleaned
        if model is not None:
            cleaned_model = model.strip()
            if not cleaned_model:
                raise ValueError("model must not be empty")
            self.model = cleaned_model
        if temperature is not None:
            self.temperature = temperature

    def close(self) -> None:
        """Close the internally managed httpx.Client, if any."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatLLM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        url = _build_completions_url(self.base_url)
        if self._api_key is None and self._owns_client and not _is_local_endpoint(url):
            raise LLMError(
                "Missing API key for OpenAI-compatible endpoint. "
                "Set DEEPSEEK_API_KEY, LLM_API_KEY or OPENAI_API_KEY."
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers: dict[str, str] = {"Content-Type": "application/json", **self.extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_s,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2**attempt))
                    self._sleep(delay)
                    continue
                raise LLMError(
                    f"LLM request failed after {attempt + 1} attempts: {exc}"
                ) from exc

            if response.status_code in _RETRYABLE_STATUS_CODES:
                body_preview = response.text[:300]
                last_error = LLMError(f"HTTP {response.status_code}: {body_preview}")
                if attempt < self.max_retries:
                    retry_after = _parse_retry_after(response.headers, self.backoff_max_s)
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(self.backoff_max_s, self.backoff_base_s * (2**attempt))
                    )
                    self._sleep(delay)
                    continue
                raise LLMError(
                    f"LLM request failed with HTTP {response.status_code} "
                    f"after {attempt + 1} attempts: {body_preview}"
                )

            if response.status_code >= 400:
                raise LLMError(f"LLM API error HTTP {response.status_code}: {response.text[:400]}")

            return self._parse_response(response)

        raise LLMError(f"LLM request exhausted retries: {last_error}")

    def _parse_response(self, response: httpx.Response) -> LLMResponse:
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"Invalid JSON from LLM endpoint: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMError("Malformed LLM response: expected top-level JSON object")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Malformed LLM response: choices list is missing or empty")

        first_choice = choices[0]
        if not isinstance(first_choice, dict) or not isinstance(first_choice.get("message"), dict):
            raise LLMError("Malformed LLM response: choices[0].message is missing")

        message = first_choice["message"]
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        tool_calls = _parse_tool_calls(message.get("tool_calls"))

        raw_usage = data.get("usage")
        usage_dict = raw_usage if isinstance(raw_usage, dict) else {}
        prompt_tokens = _safe_int(usage_dict.get("prompt_tokens"))
        completion_tokens = _safe_int(usage_dict.get("completion_tokens"))
        cached_tokens = _extract_cached_tokens(usage_dict, prompt_tokens)
        cost_usd = _compute_cost(self.model, prompt_tokens, completion_tokens)

        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            estimated_cost_usd=cost_usd,
        )
        return LLMResponse(content=content, tool_calls=tool_calls, usage=usage)
