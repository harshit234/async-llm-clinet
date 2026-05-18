"""
Core data models for requests, responses, and configuration.

Uses Python dataclasses (zero dependencies) to keep the library lightweight.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class FinishReason(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    TOOL_CALLS = "tool_calls"
    ERROR = "error"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Core message / request / response models
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """A single chat message."""

    role: Role
    content: str
    name: Optional[str] = None  # optional sender name

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str) -> "Message":
        return cls(role=Role.ASSISTANT, content=content)


@dataclass
class LLMRequest:
    """Unified request payload for any LLM provider."""

    messages: List[Message]
    model: str
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 1.0
    stream: bool = False
    stop: Optional[List[str]] = None
    # Extra provider-specific parameters (passed through as-is)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be in [0, 2], got {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.max_tokens <= 0:
            raise ValueError(f"max_tokens must be > 0, got {self.max_tokens}")
        if not self.messages:
            raise ValueError("messages list cannot be empty")


@dataclass
class Usage:
    """Token usage statistics returned by the provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Usage":
        return cls(
            prompt_tokens=data.get("prompt_tokens", 0),
            completion_tokens=data.get("completion_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


@dataclass
class LLMResponse:
    """Unified response from any LLM provider."""

    content: str
    model: str
    provider: str
    finish_reason: FinishReason = FinishReason.STOP
    usage: Optional[Usage] = None
    response_id: Optional[str] = None
    latency_ms: float = 0.0
    raw: Optional[Dict[str, Any]] = None  # original provider JSON

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", "\\n")
        return (
            f"LLMResponse(provider={self.provider!r}, model={self.model!r}, "
            f"finish_reason={self.finish_reason.value!r}, "
            f"latency_ms={self.latency_ms:.1f}, content={preview!r}...)"
        )


@dataclass
class StreamChunk:
    """A single chunk from a streaming response."""

    delta: str  # incremental text for this chunk
    provider: str
    model: str
    finish_reason: Optional[FinishReason] = None
    chunk_index: int = 0
    raw: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Provider configuration
# ---------------------------------------------------------------------------


@dataclass
class ProviderConfig:
    """Configuration for a single LLM provider."""

    api_key: str
    base_url: str
    # Optional per-provider defaults
    default_model: str = ""
    timeout: float = 60.0  # seconds
    max_retries: int = 3
    retry_min_wait: float = 1.0  # seconds
    retry_max_wait: float = 60.0  # seconds
    # Rate-limiting: requests per minute (0 = unlimited)
    requests_per_minute: int = 0
    # Extra headers to send with every request
    extra_headers: Dict[str, str] = field(default_factory=dict)
    # Optional HTTP proxy URL
    proxy: Optional[str] = None
