"""
Async HTTP Client for LLM APIs
Supports OpenAI, Anthropic (Claude), Google Gemini, and custom providers.
"""

from .client import AsyncLLMClient
from .models import (
    LLMRequest,
    LLMResponse,
    Message,
    StreamChunk,
    ProviderConfig,
)
from .providers import Provider
from .exceptions import (
    LLMClientError,
    RateLimitError,
    AuthenticationError,
    ProviderError,
    TimeoutError,
    StreamError,
    ValidationError,
)

__all__ = [
    "AsyncLLMClient",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "StreamChunk",
    "ProviderConfig",
    "Provider",
    "LLMClientError",
    "RateLimitError",
    "AuthenticationError",
    "ProviderError",
    "TimeoutError",
    "StreamError",
    "ValidationError",
]

__version__ = "1.0.0"
