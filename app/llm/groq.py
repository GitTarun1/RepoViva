"""Groq Chat Completions adapter behind LLMClient (plain httpx, 429 Retry-After backoff)."""

from collections.abc import Callable
import random
import time

import httpx

from app.config import Settings
from app.llm.base import LLMConfigError, LLMError, LLMRateLimitError, LLMResponse
from app.security import mask_secrets, redact_log_message

MAX_COMPLETION_TOKENS = 3000


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
        return max(0.0, seconds)
    except ValueError:
        return None


class GroqClient:
    """Calls Groq's OpenAI-compatible Chat Completions endpoint using env-configured model."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = settings.groq_api_key.strip()
        self._model = settings.groq_model.strip()
        self._base_url = settings.groq_base_url.rstrip("/")
        self._reasoning_effort = (settings.groq_reasoning_effort or "").strip() or None
        self._timeout = settings.groq_timeout_seconds
        self._max_retries = settings.groq_max_retries
        self._max_retry_wait_seconds = settings.groq_max_retry_wait_seconds
        self._http_client = http_client
        self._sleep_fn = sleep_fn

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMConfigError(
                "GROQ_API_KEY is not set. Add it to your .env file or environment variables."
            )
        if not self._model:
            raise LLMConfigError("GROQ_MODEL is not set.")

        # Defense in depth: mask secrets right before any outbound call to Groq.
        safe_system = mask_secrets(system_prompt)
        safe_user = mask_secrets(user_prompt)

        payload: dict = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": safe_system},
                {"role": "user", "content": safe_user},
            ],
            "temperature": 0.1,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self._timeout)
        try:
            response: httpx.Response | None = None
            for attempt in range(self._max_retries + 1):
                try:
                    response = client.post(url, headers=headers, json=payload)
                except httpx.HTTPError as exc:
                    raise LLMError(f"Groq request failed: {redact_log_message(str(exc))}") from exc

                if response.status_code != 429:
                    break

                retry_after = _parse_retry_after(response.headers.get("retry-after"))
                detail = redact_log_message(response.text, max_length=300)
                if retry_after is not None and retry_after > self._max_retry_wait_seconds:
                    raise LLMRateLimitError(
                        f"Groq rate limit requested wait of {retry_after}s "
                        f"(exceeds max wait {self._max_retry_wait_seconds}s): {detail}",
                        retry_after_seconds=retry_after,
                    )
                if attempt >= self._max_retries:
                    raise LLMRateLimitError(
                        f"Groq API returned HTTP 429 after {self._max_retries} retries: {detail}",
                        retry_after_seconds=retry_after,
                    )

                wait_seconds = (
                    retry_after
                    if retry_after is not None
                    else min(
                        (2.0 ** attempt) + random.uniform(0.0, 0.5),
                        self._max_retry_wait_seconds,
                    )
                )
                self._sleep_fn(wait_seconds)
        finally:
            if owns_client:
                client.close()

        assert response is not None
        if response.status_code >= 400:
            detail = redact_log_message(response.text, max_length=300)
            raise LLMError(f"Groq API returned HTTP {response.status_code}: {detail}")

        try:
            body = response.json()
            choice_text = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Groq response structure: {exc}") from exc

        return LLMResponse(
            text=choice_text or "",
            model=body.get("model", self._model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
