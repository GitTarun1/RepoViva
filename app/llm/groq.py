"""Groq Chat Completions adapter behind LLMClient (plain httpx, no LangChain)."""

import httpx

from app.config import Settings
from app.llm.base import LLMConfigError, LLMError, LLMResponse
from app.security import mask_secrets, redact_log_message


class GroqClient:
    """Calls Groq's OpenAI-compatible Chat Completions endpoint using env-configured model."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = settings.groq_api_key.strip()
        self._model = settings.groq_model.strip()
        self._base_url = settings.groq_base_url.rstrip("/")
        self._reasoning_effort = (settings.groq_reasoning_effort or "").strip() or None
        self._timeout = settings.groq_timeout_seconds
        self._http_client = http_client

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
            "max_completion_tokens": 1024,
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
            response = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Groq request failed: {redact_log_message(str(exc))}") from exc
        finally:
            if owns_client:
                client.close()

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
