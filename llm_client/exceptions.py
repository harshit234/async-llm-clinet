"""
Custom exception hierarchy for the Async LLM Client.

Provides fine-grained error types that callers can catch independently,
with rich metadata (status code, provider name, retry-after hints).
"""

from typing import Optional


class LLMClientError(Exception):
    """Base exception for all LLM client errors."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        provider: Optional[str] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.provider = provider
        super().__init__(self.message)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"message={self.message!r}, "
            f"status_code={self.status_code}, "
            f"provider={self.provider!r})"
        )


class RateLimitError(LLMClientError):
    """Raised when the provider returns a 429 Too Many Requests response."""

    def __init__(
        self,
        message: str,
        retry_after: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(message, status_code=429, **kwargs)
        self.retry_after = retry_after  # seconds to wait before retrying


class AuthenticationError(LLMClientError):
    """Raised when API key / credentials are invalid (401 / 403)."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, status_code=401, **kwargs)


class ProviderError(LLMClientError):
    """Raised when the upstream provider returns a 5xx server error."""

    pass


class TimeoutError(LLMClientError):
    """Raised when the request times out."""

    pass


class ValidationError(LLMClientError):
    """Raised when the request payload fails local validation."""

    pass


class StreamError(LLMClientError):
    """Raised when an error occurs while reading a streaming response."""

    pass
