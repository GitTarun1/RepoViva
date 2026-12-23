"""Minimal LLM interface so providers (Groq, Ollama, fakes) are trivially swappable."""

from typing import Protocol
from pydantic import BaseModel


class LLMError(RuntimeError):
    """Base error raised when an LLM call fails or is misconfigured."""


class LLMConfigError(LLMError):
    """Raised when required LLM configuration (such as API key) is missing."""


class LLMOutputError(LLMError):
    """Raised when the LLM returns empty output or invalid structured JSON."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider returns HTTP 429 and retries are exhausted or wait is too long."""

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class LLMResponse(BaseModel):
    """Normalized response returned by every LLMClient implementation."""

    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


class LLMClient(Protocol):
    """Single small interface hiding the LLM provider from the rest of the app."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Send system and user prompts and return a normalized LLMResponse."""
        ...
