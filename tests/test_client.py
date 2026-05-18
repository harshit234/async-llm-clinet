"""
Test suite for the async-llm-client library.

Uses aioresponses to mock HTTP calls and pytest-asyncio for async tests.
"""

from __future__ import annotations

import asyncio
import json
import pytest
import pytest_asyncio
from aioresponses import aioresponses

from llm_client import (
    AsyncLLMClient,
    LLMRequest,
    LLMResponse,
    Message,
    Provider,
    ProviderConfig,
    StreamChunk,
    LLMClientError,
    RateLimitError,
    AuthenticationError,
    ProviderError,
    TimeoutError,
    ValidationError,
)
from llm_client.models import Role, FinishReason, Usage
from llm_client.rate_limiter import TokenBucketRateLimiter, RateLimiterRegistry
from llm_client.retry import retry_async
from llm_client.providers import (
    OpenAIAdapter,
    AnthropicAdapter,
    GeminiAdapter,
    get_adapter,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def client():
    """Create a configured AsyncLLMClient for testing."""
    c = AsyncLLMClient()
    c.configure(
        Provider.OPENAI,
        ProviderConfig(
            api_key="sk-test-key",
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o",
        ),
    )
    c.configure(
        Provider.ANTHROPIC,
        ProviderConfig(
            api_key="test-anthropic-key",
            base_url="https://api.anthropic.com/v1",
            default_model="claude-sonnet-4-5",
        ),
    )
    c.configure(
        Provider.GEMINI,
        ProviderConfig(
            api_key="test-gemini-key",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            default_model="gemini-2.0-flash",
        ),
    )
    async with c:
        yield c


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestMessage:
    def test_user_factory(self):
        msg = Message.user("hello")
        assert msg.role == Role.USER
        assert msg.content == "hello"

    def test_system_factory(self):
        msg = Message.system("You are a bot")
        assert msg.role == Role.SYSTEM

    def test_assistant_factory(self):
        msg = Message.assistant("Hi!")
        assert msg.role == Role.ASSISTANT

    def test_to_dict(self):
        msg = Message.user("hello")
        d = msg.to_dict()
        assert d == {"role": "user", "content": "hello"}

    def test_to_dict_with_name(self):
        msg = Message(role=Role.USER, content="hi", name="tester")
        d = msg.to_dict()
        assert d["name"] == "tester"


class TestLLMRequest:
    def test_valid_creation(self):
        req = LLMRequest(
            messages=[Message.user("hello")],
            model="gpt-4o",
        )
        assert req.temperature == 0.7
        assert req.max_tokens == 1024

    def test_invalid_temperature(self):
        with pytest.raises(ValueError, match="temperature"):
            LLMRequest(
                messages=[Message.user("hello")],
                model="gpt-4o",
                temperature=3.0,
            )

    def test_invalid_top_p(self):
        with pytest.raises(ValueError, match="top_p"):
            LLMRequest(
                messages=[Message.user("hello")],
                model="gpt-4o",
                top_p=0.0,
            )

    def test_invalid_max_tokens(self):
        with pytest.raises(ValueError, match="max_tokens"):
            LLMRequest(
                messages=[Message.user("hello")],
                model="gpt-4o",
                max_tokens=-1,
            )

    def test_empty_messages(self):
        with pytest.raises(ValueError, match="messages"):
            LLMRequest(messages=[], model="gpt-4o")


class TestUsage:
    def test_from_dict(self):
        u = Usage.from_dict(
            {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        )
        assert u.prompt_tokens == 10
        assert u.total_tokens == 30

    def test_from_empty_dict(self):
        u = Usage.from_dict({})
        assert u.prompt_tokens == 0


# ---------------------------------------------------------------------------
# Exception tests
# ---------------------------------------------------------------------------


class TestExceptions:
    def test_base_error(self):
        err = LLMClientError("boom", status_code=500, provider="openai")
        assert err.message == "boom"
        assert err.status_code == 500
        assert err.provider == "openai"
        assert "LLMClientError" in repr(err)

    def test_rate_limit_error(self):
        err = RateLimitError("slow down", retry_after=30.0, provider="openai")
        assert err.status_code == 429
        assert err.retry_after == 30.0

    def test_auth_error(self):
        err = AuthenticationError("bad key", provider="anthropic")
        assert err.status_code == 401


# ---------------------------------------------------------------------------
# Provider adapter tests
# ---------------------------------------------------------------------------


class TestOpenAIAdapter:
    def test_build_headers(self):
        headers = OpenAIAdapter.build_headers("sk-test", {})
        assert headers["Authorization"] == "Bearer sk-test"
        assert headers["Content-Type"] == "application/json"

    def test_build_payload(self):
        req = LLMRequest(
            messages=[Message.user("hi")],
            model="gpt-4o",
            stream=False,
        )
        payload = OpenAIAdapter.build_payload(req)
        assert payload["model"] == "gpt-4o"
        assert len(payload["messages"]) == 1
        assert payload["stream"] is False

    def test_build_url(self):
        url = OpenAIAdapter.build_url("https://api.openai.com/v1")
        assert url == "https://api.openai.com/v1/chat/completions"

    def test_parse_response(self):
        data = {
            "id": "chatcmpl-123",
            "model": "gpt-4o",
            "choices": [
                {
                    "message": {"content": "Hello world"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 10,
                "total_tokens": 15,
            },
        }
        resp = OpenAIAdapter.parse_response(data, 150.0)
        assert resp.content == "Hello world"
        assert resp.finish_reason == FinishReason.STOP
        assert resp.usage.total_tokens == 15
        assert resp.latency_ms == 150.0

    def test_parse_stream_chunk(self):
        line = 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}],"model":"gpt-4o"}'
        chunk = OpenAIAdapter.parse_stream_chunk(line, 0)
        assert chunk is not None
        assert chunk.delta == "Hi"
        assert chunk.chunk_index == 0

    def test_parse_stream_done(self):
        chunk = OpenAIAdapter.parse_stream_chunk("data: [DONE]", 0)
        assert chunk is None


class TestAnthropicAdapter:
    def test_build_headers(self):
        headers = AnthropicAdapter.build_headers("test-key", {})
        assert headers["x-api-key"] == "test-key"
        assert "anthropic-version" in headers

    def test_system_message_extraction(self):
        req = LLMRequest(
            messages=[
                Message.system("You are helpful"),
                Message.user("hi"),
            ],
            model="claude-sonnet-4-5",
        )
        payload = AnthropicAdapter.build_payload(req)
        assert payload["system"] == "You are helpful"
        # System message should not appear in messages list
        assert len(payload["messages"]) == 1

    def test_build_url(self):
        url = AnthropicAdapter.build_url("https://api.anthropic.com/v1")
        assert url == "https://api.anthropic.com/v1/messages"

    def test_parse_response(self):
        data = {
            "id": "msg-123",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "Hello from Claude"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }
        resp = AnthropicAdapter.parse_response(data, 200.0)
        assert resp.content == "Hello from Claude"
        assert resp.finish_reason == FinishReason.STOP
        assert resp.usage.prompt_tokens == 10


class TestGeminiAdapter:
    def test_build_url_generate(self):
        url = GeminiAdapter.build_url(
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-2.0-flash",
            stream=False,
        )
        assert "generateContent" in url
        assert "gemini-2.0-flash" in url

    def test_build_url_stream(self):
        url = GeminiAdapter.build_url(
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-2.0-flash",
            stream=True,
        )
        assert "streamGenerateContent" in url

    def test_parse_response(self):
        data = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "Hello from Gemini"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 15,
                "totalTokenCount": 20,
            },
        }
        resp = GeminiAdapter.parse_response(data, 100.0, "gemini-2.0-flash")
        assert resp.content == "Hello from Gemini"
        assert resp.usage.total_tokens == 20


class TestGetAdapter:
    def test_openai(self):
        assert get_adapter(Provider.OPENAI) is OpenAIAdapter

    def test_anthropic(self):
        assert get_adapter(Provider.ANTHROPIC) is AnthropicAdapter

    def test_gemini(self):
        assert get_adapter(Provider.GEMINI) is GeminiAdapter

    def test_custom_uses_openai(self):
        assert get_adapter(Provider.CUSTOM) is OpenAIAdapter


# ---------------------------------------------------------------------------
# Rate limiter tests
# ---------------------------------------------------------------------------


class TestTokenBucketRateLimiter:
    @pytest.mark.asyncio
    async def test_unlimited(self):
        rl = TokenBucketRateLimiter(0)
        await rl.acquire()  # Should return immediately

    @pytest.mark.asyncio
    async def test_limited(self):
        rl = TokenBucketRateLimiter(600)  # 10/sec
        # Should be fast — we have 600 tokens in the bucket
        for _ in range(5):
            await rl.acquire()


class TestRateLimiterRegistry:
    def test_get_or_create(self):
        registry = RateLimiterRegistry()
        rl1 = registry.get_or_create("openai", 60)
        rl2 = registry.get_or_create("openai", 60)
        assert rl1 is rl2  # Same instance

    @pytest.mark.asyncio
    async def test_acquire(self):
        registry = RateLimiterRegistry()
        registry.get_or_create("openai", 600)
        await registry.acquire("openai")  # Should work


# ---------------------------------------------------------------------------
# Retry tests
# ---------------------------------------------------------------------------


class TestRetryAsync:
    @pytest.mark.asyncio
    async def test_succeeds_first_try(self):
        call_count = 0

        async def good():
            nonlocal call_count
            call_count += 1
            return "ok"

        result = await retry_async(good, max_retries=3, min_wait=0.01)
        assert result == "ok"
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_retries_then_succeeds(self):
        call_count = 0

        async def flaky():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ProviderError("server error", status_code=500)
            return "recovered"

        result = await retry_async(flaky, max_retries=3, min_wait=0.01)
        assert result == "recovered"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_max_retries_exceeded(self):
        async def always_fails():
            raise ProviderError("server error", status_code=500)

        with pytest.raises(ProviderError):
            await retry_async(always_fails, max_retries=2, min_wait=0.01)

    @pytest.mark.asyncio
    async def test_non_retryable_not_retried(self):
        call_count = 0

        async def auth_fail():
            nonlocal call_count
            call_count += 1
            raise AuthenticationError("bad key")

        with pytest.raises(AuthenticationError):
            await retry_async(auth_fail, max_retries=3, min_wait=0.01)
        assert call_count == 1  # Not retried


# ---------------------------------------------------------------------------
# Integration tests (mocked HTTP)
# ---------------------------------------------------------------------------


OPENAI_RESPONSE = {
    "id": "chatcmpl-test",
    "model": "gpt-4o",
    "choices": [
        {
            "message": {"role": "assistant", "content": "Hello from OpenAI!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
}

ANTHROPIC_RESPONSE = {
    "id": "msg-test",
    "model": "claude-sonnet-4-5",
    "content": [{"type": "text", "text": "Hello from Anthropic!"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 5, "output_tokens": 10},
}

GEMINI_RESPONSE = {
    "candidates": [
        {
            "content": {"parts": [{"text": "Hello from Gemini!"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 5,
        "candidatesTokenCount": 10,
        "totalTokenCount": 15,
    },
}


class TestAsyncLLMClientComplete:
    @pytest.mark.asyncio
    async def test_openai_complete(self, client):
        with aioresponses() as mocked:
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                payload=OPENAI_RESPONSE,
            )
            resp = await client.complete(
                provider=Provider.OPENAI,
                messages=[Message.user("Hello")],
            )
            assert resp.content == "Hello from OpenAI!"
            assert resp.provider == Provider.OPENAI
            assert resp.finish_reason == FinishReason.STOP
            assert resp.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_anthropic_complete(self, client):
        with aioresponses() as mocked:
            mocked.post(
                "https://api.anthropic.com/v1/messages",
                payload=ANTHROPIC_RESPONSE,
            )
            resp = await client.complete(
                provider=Provider.ANTHROPIC,
                messages=[Message.user("Hello")],
            )
            assert resp.content == "Hello from Anthropic!"
            assert resp.provider == Provider.ANTHROPIC

    @pytest.mark.asyncio
    async def test_gemini_complete(self, client):
        with aioresponses() as mocked:
            url = (
                "https://generativelanguage.googleapis.com/v1beta"
                "/models/gemini-2.0-flash:generateContent"
            )
            mocked.post(url, payload=GEMINI_RESPONSE)
            resp = await client.complete(
                provider=Provider.GEMINI,
                messages=[Message.user("Hello")],
            )
            assert resp.content == "Hello from Gemini!"
            assert resp.provider == Provider.GEMINI

    @pytest.mark.asyncio
    async def test_quick_complete(self, client):
        with aioresponses() as mocked:
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                payload=OPENAI_RESPONSE,
            )
            text = await client.quick_complete(
                "Hello", provider=Provider.OPENAI
            )
            assert text == "Hello from OpenAI!"


class TestAsyncLLMClientErrors:
    @pytest.mark.asyncio
    async def test_unconfigured_provider(self, client):
        with pytest.raises(LLMClientError, match="not configured"):
            await client.complete(
                provider=Provider.CUSTOM,
                messages=[Message.user("Hello")],
            )

    @pytest.mark.asyncio
    async def test_rate_limit_error(self, client):
        with aioresponses() as mocked:
            # Mock all retry attempts to return 429
            for _ in range(4):  # 1 initial + 3 retries
                mocked.post(
                    "https://api.openai.com/v1/chat/completions",
                    status=429,
                    body="Rate limited",
                )
            with pytest.raises(RateLimitError):
                await client.complete(
                    provider=Provider.OPENAI,
                    messages=[Message.user("Hello")],
                )

    @pytest.mark.asyncio
    async def test_auth_error(self, client):
        with aioresponses() as mocked:
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                status=401,
                body="Invalid API key",
            )
            with pytest.raises(AuthenticationError):
                await client.complete(
                    provider=Provider.OPENAI,
                    messages=[Message.user("Hello")],
                )

    @pytest.mark.asyncio
    async def test_server_error_retried(self, client):
        with aioresponses() as mocked:
            # First two calls fail with 500, third succeeds
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                status=500,
                body="Internal error",
            )
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                status=500,
                body="Internal error",
            )
            mocked.post(
                "https://api.openai.com/v1/chat/completions",
                payload=OPENAI_RESPONSE,
            )
            resp = await client.complete(
                provider=Provider.OPENAI,
                messages=[Message.user("Hello")],
            )
            assert resp.content == "Hello from OpenAI!"
