"""LLM client (architecture §6.5, §6.8, D8, D13, D21).

- `LLMClient` protocol: `complete(system, user) -> dict` (the parsed JSON object).
- `GroqClient`: Groq through its OpenAI-compatible API (`openai` SDK, `base_url=LLM_BASE_URL`),
  JSON mode, temperature LLM_TEMPERATURE. For reasoning models (LLM_MODEL contains
  LLM_REASONING_MODEL_PATTERN, e.g. "gpt-oss") it sends `reasoning_effort=LLM_REASONING_EFFORT`
  and `max_tokens=LLM_MAX_TOKENS` leaves room for the hidden reasoning.
- Retries live here only (the SDK's own retries are off): 429, 5xx, timeouts and connection
  errors back off exponentially with jitter, honouring `retry-after`, up to LLM_MAX_RETRIES;
  a `retry-after` above LLM_MAX_RETRY_AFTER_SECONDS (a daily token limit) fails fast. Then
  `LLMUnavailable` is raised and the pipeline shows the "busy" message.
- Empty content with finish_reason="length" is retried LLM_EMPTY_RETRIES times, then raises
  `LLMEmptyResponse` (the pipeline shows the generic error message).
- Invalid JSON raises `LLMBadResponse`; the generator turns it into found=False.
- `FakeLLMClient` returns canned dicts for tests and records every call.

`GROQ_API_KEY` / `LLM_MODEL` come from `st.secrets` when available, else the environment (.env).
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any, Protocol

import openai

from config.settings import (
    LLM_BACKOFF_BASE,
    LLM_BACKOFF_JITTER,
    LLM_BASE_URL,
    LLM_EMPTY_RETRIES,
    LLM_MAX_RETRIES,
    LLM_MAX_RETRY_AFTER_SECONDS,
    LLM_MAX_TOKENS,
    LLM_REASONING_EFFORT,
    LLM_REASONING_MODEL_PATTERN,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
)

log = logging.getLogger("indmoney.llm")


class LLMError(RuntimeError):
    """Base class for LLM failures."""


class LLMConfigError(LLMError):
    """GROQ_API_KEY or LLM_MODEL missing."""


class LLMUnavailable(LLMError):
    """Rate limited, timed out, or the service is down (after backoff). `daily_limit`: a
    tokens/requests-per-day limit was hit, so retrying soon won't help."""

    def __init__(self, message: str, daily_limit: bool = False) -> None:
        super().__init__(message)
        self.daily_limit = daily_limit


class LLMEmptyResponse(LLMError):
    """Empty content (finish_reason="length"): the reasoning used up max_tokens."""


class LLMBadResponse(LLMError):
    """The response was not a valid JSON object."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> dict: ...


def _secret(name: str) -> str:
    """st.secrets first (hosted), then the environment (.env loaded by config.settings)."""
    try:
        import streamlit as st

        value = st.secrets.get(name)  # raises if no secrets file exists
        if value:
            return str(value)
    except Exception:  # not running under Streamlit, or no secrets.toml
        pass
    return os.environ.get(name, "")


def _is_daily_limit(err: Exception) -> bool:
    text = str(err).lower()
    return "per day" in text or "tpd" in text or "rpd" in text


def _retry_after(err: Exception) -> float | None:
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class GroqClient:
    """Groq chat completions in JSON mode, with one retry policy."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = LLM_BASE_URL,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        api_key = api_key or _secret("GROQ_API_KEY")
        model = model or _secret("LLM_MODEL")
        if not api_key:
            raise LLMConfigError("GROQ_API_KEY is not set (add it to .env or Streamlit secrets)")
        if not model:
            raise LLMConfigError("LLM_MODEL is not set (add a Groq model id to .env or Streamlit secrets)")
        self.model = model
        self._sleep = sleep
        self._client = openai.OpenAI(
            api_key=api_key, base_url=base_url, max_retries=0, timeout=LLM_TIMEOUT_SECONDS
        )
        self.calls = 0  # requests sent, including retries (for eval accounting)
        self.usage_tokens = 0

    @property
    def is_reasoning_model(self) -> bool:
        return bool(LLM_REASONING_MODEL_PATTERN) and LLM_REASONING_MODEL_PATTERN in self.model

    def _request(self, system: str, user: str) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
        if self.is_reasoning_model:
            kwargs["reasoning_effort"] = LLM_REASONING_EFFORT
        self.calls += 1
        return self._client.chat.completions.create(**kwargs)

    def _backoff(self, attempt: int, err: Exception) -> None:
        """Sleep before retry `attempt` (0-based), or raise LLMUnavailable when out of budget."""
        retry_after = _retry_after(err)
        daily = _is_daily_limit(err)
        if attempt >= LLM_MAX_RETRIES or daily or (retry_after or 0) > LLM_MAX_RETRY_AFTER_SECONDS:
            raise LLMUnavailable(f"{type(err).__name__} after {attempt} retries", daily_limit=daily) from err
        delay = retry_after if retry_after is not None else (
            LLM_BACKOFF_BASE * 2**attempt + random.uniform(0, LLM_BACKOFF_JITTER)
        )
        log.warning("llm retry %d in %.1fs (%s)", attempt + 1, delay, type(err).__name__)
        self._sleep(delay)

    def complete(self, system: str, user: str) -> dict:
        attempt = 0
        empty = 0
        while True:
            try:
                response = self._request(system, user)
            except openai.RateLimitError as err:
                self._backoff(attempt, err)
                attempt += 1
                continue
            except (openai.APITimeoutError, openai.APIConnectionError) as err:
                self._backoff(attempt, err)
                attempt += 1
                continue
            except openai.APIStatusError as err:
                if err.status_code >= 500:
                    self._backoff(attempt, err)
                    attempt += 1
                    continue
                if err.status_code == 400 and "json" in str(err).lower():
                    raise LLMBadResponse("json_validate_failed") from err  # Groq JSON-mode failure
                raise
            usage = getattr(response, "usage", None)
            self.usage_tokens += getattr(usage, "total_tokens", 0) or 0
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            if not content:
                if choice.finish_reason == "length" and empty < LLM_EMPTY_RETRIES:
                    empty += 1
                    log.warning("llm empty response (finish_reason=length), retry %d", empty)
                    continue
                raise LLMEmptyResponse(f"empty content, finish_reason={choice.finish_reason}")
            try:
                data = json.loads(content)
            except json.JSONDecodeError as err:
                raise LLMBadResponse("response is not valid JSON") from err
            if not isinstance(data, dict):
                raise LLMBadResponse("response JSON is not an object")
            return data


class FakeLLMClient:
    """Test double: returns canned responses in order (the last one repeats) and records calls.

    A response may be a dict, or an Exception instance to raise.
    """

    def __init__(self, responses: Iterable[dict | Exception] | dict | Exception) -> None:
        if isinstance(responses, (dict, Exception)):
            responses = [responses]
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> dict:
        self.calls.append((system, user))
        item = self.responses[min(len(self.calls), len(self.responses)) - 1]
        if isinstance(item, Exception):
            raise item
        return dict(item)


@lru_cache(maxsize=1)
def get_llm_client() -> GroqClient:
    """The process-wide Groq client (the UI also caches it with st.cache_resource)."""
    return GroqClient()
