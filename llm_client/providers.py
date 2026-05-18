"""
Provider enum and provider-specific request/response adapters.

Each provider adapter converts a generic LLMRequest into the provider's
native payload format, and parses the provider's native response back into
the unified LLMResponse / StreamChunk models.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, Optional

from .models import (
    FinishReason,
    LLMRequest,
    LLMResponse,
    StreamChunk,
    Usage,
)


# ---------------------------------------------------------------------------
# Provider enum
# ---------------------------------------------------------------------------


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    CUSTOM = "custom"


# ---------------------------------------------------------------------------
# Helper: map provider finish-reason strings → FinishReason enum
# ---------------------------------------------------------------------------

_FINISH_MAP: Dict[str, FinishReason] = {
    # OpenAI
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "content_filter": FinishReason.CONTENT_FILTER,
    "tool_calls": FinishReason.TOOL_CALLS,
    # Anthropic
    "end_turn": FinishReason.STOP,
    "max_tokens": FinishReason.LENGTH,
    "stop_sequence": FinishReason.STOP,
    # Gemini
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.CONTENT_FILTER,
    "OTHER": FinishReason.UNKNOWN,
}


def _map_finish(reason: Optional[str]) -> FinishReason:
    if reason is None:
        return FinishReason.UNKNOWN
    return _FINISH_MAP.get(reason, FinishReason.UNKNOWN)


# ---------------------------------------------------------------------------
# OpenAI adapter
# ---------------------------------------------------------------------------


class OpenAIAdapter:
    """Adapter for the OpenAI Chat Completions API (also works for any
    OpenAI-compatible endpoint, e.g. Together AI, Anyscale, local Ollama)."""

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    DEFAULT_MODEL = "gpt-4o"

    @staticmethod
    def build_headers(api_key: str, extra: Dict[str, str]) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            **extra,
        }

    @staticmethod
    def build_payload(request: LLMRequest) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": [m.to_dict() for m in request.messages],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": request.stream,
        }
        if request.stop:
            payload["stop"] = request.stop
        payload.update(request.extra)
        return payload

    @staticmethod
    def build_url(base_url: str) -> str:
        return f"{base_url.rstrip('/')}/chat/completions"

    @staticmethod
    def parse_response(data: Dict[str, Any], latency_ms: float) -> LLMResponse:
        choice = data["choices"][0]
        return LLMResponse(
            content=choice["message"]["content"] or "",
            model=data.get("model", ""),
            provider=Provider.OPENAI,
            finish_reason=_map_finish(choice.get("finish_reason")),
            usage=Usage.from_dict(data.get("usage", {})),
            response_id=data.get("id"),
            latency_ms=latency_ms,
            raw=data,
        )

    @staticmethod
    def parse_stream_chunk(line: str, index: int) -> Optional[StreamChunk]:
        """Parse a single SSE `data: ...` line from OpenAI."""
        line = line.strip()
        if not line or line == "data: [DONE]":
            return None
        if line.startswith("data: "):
            line = line[6:]
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return None
        choice = data.get("choices", [{}])[0]
        delta = choice.get("delta", {}).get("content") or ""
        finish = _map_finish(choice.get("finish_reason"))
        return StreamChunk(
            delta=delta,
            provider=Provider.OPENAI,
            model=data.get("model", ""),
            finish_reason=finish if choice.get("finish_reason") else None,
            chunk_index=index,
            raw=data,
        )


# ---------------------------------------------------------------------------
# Anthropic adapter
# ---------------------------------------------------------------------------


class AnthropicAdapter:
    """Adapter for the Anthropic Messages API."""

    DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
    DEFAULT_MODEL = "claude-sonnet-4-5"
    API_VERSION = "2023-06-01"

    @staticmethod
    def build_headers(api_key: str, extra: Dict[str, str]) -> Dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": AnthropicAdapter.API_VERSION,
            "Content-Type": "application/json",
            **extra,
        }

    @staticmethod
    def build_payload(request: LLMRequest) -> Dict[str, Any]:
        """
        Anthropic separates the system prompt from the conversation messages.
        """
        system_content = ""
        messages = []
        for msg in request.messages:
            if msg.role.value == "system":
                system_content = msg.content
            else:
                messages.append({"role": msg.role.value, "content": msg.content})

        payload: Dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "stream": request.stream,
        }
        if system_content:
            payload["system"] = system_content
        if request.stop:
            payload["stop_sequences"] = request.stop
        payload.update(request.extra)
        return payload

    @staticmethod
    def build_url(base_url: str) -> str:
        return f"{base_url.rstrip('/')}/messages"

    @staticmethod
    def parse_response(data: Dict[str, Any], latency_ms: float) -> LLMResponse:
        content_blocks = data.get("content", [])
        text = " ".join(
            block.get("text", "")
            for block in content_blocks
            if block.get("type") == "text"
        )
        usage_data = data.get("usage", {})
        usage = Usage(
            prompt_tokens=usage_data.get("input_tokens", 0),
            completion_tokens=usage_data.get("output_tokens", 0),
            total_tokens=(
                usage_data.get("input_tokens", 0)
                + usage_data.get("output_tokens", 0)
            ),
        )
        return LLMResponse(
            content=text,
            model=data.get("model", ""),
            provider=Provider.ANTHROPIC,
            finish_reason=_map_finish(data.get("stop_reason")),
            usage=usage,
            response_id=data.get("id"),
            latency_ms=latency_ms,
            raw=data,
        )

    @staticmethod
    def parse_stream_chunk(line: str, index: int) -> Optional[StreamChunk]:
        """Parse Anthropic SSE stream events."""
        line = line.strip()
        if not line or not line.startswith("data: "):
            return None
        try:
            data = json.loads(line[6:])
        except json.JSONDecodeError:
            return None

        event_type = data.get("type", "")
        delta_text = ""
        finish_reason = None

        if event_type == "content_block_delta":
            delta_text = data.get("delta", {}).get("text", "")
        elif event_type == "message_delta":
            finish_reason = _map_finish(
                data.get("delta", {}).get("stop_reason")
            )

        if not delta_text and finish_reason is None:
            return None

        return StreamChunk(
            delta=delta_text,
            provider=Provider.ANTHROPIC,
            model="",
            finish_reason=finish_reason,
            chunk_index=index,
            raw=data,
        )


# ---------------------------------------------------------------------------
# Google Gemini adapter
# ---------------------------------------------------------------------------


class GeminiAdapter:
    """Adapter for the Google Gemini generateContent API."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    DEFAULT_MODEL = "gemini-2.0-flash"

    @staticmethod
    def build_headers(api_key: str, extra: Dict[str, str]) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            **extra,
        }

    @staticmethod
    def build_payload(request: LLMRequest) -> Dict[str, Any]:
        contents = []
        system_instruction = None
        for msg in request.messages:
            if msg.role.value == "system":
                system_instruction = {"parts": [{"text": msg.content}]}
            else:
                role = "user" if msg.role.value == "user" else "model"
                contents.append(
                    {"role": role, "parts": [{"text": msg.content}]}
                )

        generation_config: Dict[str, Any] = {
            "maxOutputTokens": request.max_tokens,
            "temperature": request.temperature,
            "topP": request.top_p,
        }
        if request.stop:
            generation_config["stopSequences"] = request.stop

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_instruction:
            payload["systemInstruction"] = system_instruction
        payload.update(request.extra)
        return payload

    @staticmethod
    def build_url(base_url: str, model: str, stream: bool = False) -> str:
        action = "streamGenerateContent" if stream else "generateContent"
        return f"{base_url.rstrip('/')}/models/{model}:{action}"

    @staticmethod
    def parse_response(
        data: Dict[str, Any], latency_ms: float, model: str
    ) -> LLMResponse:
        candidates = data.get("candidates", [{}])
        candidate = candidates[0] if candidates else {}
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        usage_meta = data.get("usageMetadata", {})
        usage = Usage(
            prompt_tokens=usage_meta.get("promptTokenCount", 0),
            completion_tokens=usage_meta.get("candidatesTokenCount", 0),
            total_tokens=usage_meta.get("totalTokenCount", 0),
        )
        return LLMResponse(
            content=text,
            model=model,
            provider=Provider.GEMINI,
            finish_reason=_map_finish(candidate.get("finishReason")),
            usage=usage,
            latency_ms=latency_ms,
            raw=data,
        )

    @staticmethod
    def parse_stream_chunk(
        data: Dict[str, Any], index: int, model: str
    ) -> Optional[StreamChunk]:
        """Gemini streams JSON objects, one per line (NDJSON-like)."""
        candidates = data.get("candidates", [{}])
        candidate = candidates[0] if candidates else {}
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        finish_reason_str = candidate.get("finishReason")
        finish = _map_finish(finish_reason_str) if finish_reason_str else None
        if not text and finish is None:
            return None
        return StreamChunk(
            delta=text,
            provider=Provider.GEMINI,
            model=model,
            finish_reason=finish,
            chunk_index=index,
            raw=data,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_adapter(provider: Provider):
    """Return the adapter class for a given provider."""
    return {
        Provider.OPENAI: OpenAIAdapter,
        Provider.ANTHROPIC: AnthropicAdapter,
        Provider.GEMINI: GeminiAdapter,
        Provider.CUSTOM: OpenAIAdapter,  # custom providers use OpenAI-compat format
    }[provider]
