"""
AsyncLLMClient — the core async HTTP client for LLM APIs.

Provides a unified interface for sending requests to OpenAI, Anthropic,
Google Gemini, and any OpenAI-compatible custom endpoint.  Features:

- Async/await first design (powered by aiohttp)
- Streaming support via async generators
- Automatic retry with exponential back-off
- Token-bucket rate limiting per provider
- Connection pooling & keep-alive via shared aiohttp sessions
- Context-manager lifecycle (``async with``)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Union,
)

import aiohttp

from .exceptions import (
    AuthenticationError,
    LLMClientError,
    ProviderError,
    RateLimitError,
    StreamError,
    TimeoutError,
)
from .models import (
    LLMRequest,
    LLMResponse,
    Message,
    ProviderConfig,
    StreamChunk,
)
from .providers import (
    AnthropicAdapter,
    GeminiAdapter,
    OpenAIAdapter,
    Provider,
    get_adapter,
)
from .rate_limiter import RateLimiterRegistry
from .retry import retry_async

logger = logging.getLogger(__name__)


class AsyncLLMClient:
    """
    Production-grade async HTTP client for LLM APIs.

    Usage::

        async with AsyncLLMClient() as client:
            client.configure(Provider.OPENAI, ProviderConfig(
                api_key="sk-...",
                base_url="https://api.openai.com/v1",
            ))
            response = await client.complete(
                provider=Provider.OPENAI,
                messages=[Message.user("Hello!")],
                model="gpt-4o",
            )
            print(response.content)

    Streaming::

        async for chunk in client.stream(
            provider=Provider.OPENAI,
            messages=[Message.user("Tell me a joke")],
            model="gpt-4o",
        ):
            print(chunk.delta, end="", flush=True)
    """

    def __init__(
        self,
        *,
        default_timeout: float = 60.0,
        connector_limit: int = 100,
        connector_limit_per_host: int = 10,
    ):
        self._configs: Dict[Provider, ProviderConfig] = {}
        self._session: Optional[aiohttp.ClientSession] = None
        self._rate_registry = RateLimiterRegistry()
        self._default_timeout = default_timeout
        self._connector_limit = connector_limit
        self._connector_limit_per_host = connector_limit_per_host
        self._closed = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "AsyncLLMClient":
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=self._connector_limit,
                limit_per_host=self._connector_limit_per_host,
                enable_cleanup_closed=True,
            )
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def close(self) -> None:
        """Close the underlying HTTP session and release resources."""
        if self._session and not self._session.closed:
            await self._session.close()
            # Allow underlying connections to close gracefully
            await asyncio.sleep(0.25)
        self._closed = True

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def configure(self, provider: Provider, config: ProviderConfig) -> None:
        """Register a provider configuration."""
        self._configs[provider] = config
        if config.requests_per_minute > 0:
            self._rate_registry.get_or_create(
                provider.value, config.requests_per_minute
            )

    def get_config(self, provider: Provider) -> ProviderConfig:
        """Retrieve the config for a provider, or raise."""
        if provider not in self._configs:
            raise LLMClientError(
                f"Provider {provider.value!r} is not configured. "
                f"Call client.configure({provider.value!r}, ...) first.",
                provider=provider.value,
            )
        return self._configs[provider]

    # ------------------------------------------------------------------
    # Public API — completion
    # ------------------------------------------------------------------

    async def complete(
        self,
        *,
        provider: Provider,
        messages: List[Message],
        model: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        on_retry: Optional[Callable] = None,
    ) -> LLMResponse:
        """
        Send a chat-completion request and return the full response.

        The request is automatically retried on transient failures
        (rate-limit, server-error, timeout) using the configured
        retry policy.
        """
        config = self.get_config(provider)
        resolved_model = model or config.default_model
        if not resolved_model:
            adapter_cls = get_adapter(provider)
            resolved_model = adapter_cls.DEFAULT_MODEL

        request = LLMRequest(
            messages=messages,
            model=resolved_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=False,
            stop=stop,
            extra=extra or {},
        )

        return await retry_async(
            self._do_complete,
            provider,
            config,
            request,
            max_retries=config.max_retries,
            min_wait=config.retry_min_wait,
            max_wait=config.retry_max_wait,
            on_retry=on_retry,
        )

    async def _do_complete(
        self,
        provider: Provider,
        config: ProviderConfig,
        request: LLMRequest,
    ) -> LLMResponse:
        """Execute a single (non-streaming) completion request."""
        await self._rate_registry.acquire(provider.value)
        session = await self._ensure_session()
        adapter = get_adapter(provider)

        headers = adapter.build_headers(config.api_key, config.extra_headers)
        payload = adapter.build_payload(request)

        # Gemini uses a different URL pattern
        if provider == Provider.GEMINI:
            url = adapter.build_url(config.base_url, request.model)
        else:
            url = adapter.build_url(config.base_url)

        timeout = aiohttp.ClientTimeout(total=config.timeout)
        t0 = time.perf_counter()

        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
                proxy=config.proxy,
            ) as resp:
                latency_ms = (time.perf_counter() - t0) * 1000
                body = await resp.text()
                self._check_status(resp.status, body, provider)
                data = json.loads(body)

                if provider == Provider.GEMINI:
                    return adapter.parse_response(
                        data, latency_ms, request.model
                    )
                return adapter.parse_response(data, latency_ms)

        except aiohttp.ClientError as exc:
            raise TimeoutError(
                f"HTTP error communicating with {provider.value}: {exc}",
                provider=provider.value,
            ) from exc
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Request to {provider.value} timed out after {config.timeout}s",
                provider=provider.value,
            ) from exc

    # ------------------------------------------------------------------
    # Public API — streaming
    # ------------------------------------------------------------------

    async def stream(
        self,
        *,
        provider: Provider,
        messages: List[Message],
        model: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a chat-completion response, yielding ``StreamChunk`` objects.

        Note: Streaming requests are NOT automatically retried because the
        caller may have already consumed partial output.
        """
        config = self.get_config(provider)
        resolved_model = model or config.default_model
        if not resolved_model:
            adapter_cls = get_adapter(provider)
            resolved_model = adapter_cls.DEFAULT_MODEL

        request = LLMRequest(
            messages=messages,
            model=resolved_model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
            stop=stop,
            extra=extra or {},
        )

        await self._rate_registry.acquire(provider.value)
        session = await self._ensure_session()
        adapter = get_adapter(provider)

        headers = adapter.build_headers(config.api_key, config.extra_headers)
        payload = adapter.build_payload(request)

        if provider == Provider.GEMINI:
            url = adapter.build_url(
                config.base_url, request.model, stream=True
            )
            # Gemini streaming uses alt=sse query param
            url += "?alt=sse"
        else:
            url = adapter.build_url(config.base_url)

        timeout = aiohttp.ClientTimeout(
            total=None,  # no total timeout for streaming
            sock_read=config.timeout,
        )

        try:
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
                proxy=config.proxy,
            ) as resp:
                self._check_status(resp.status, "", provider)

                if provider == Provider.GEMINI:
                    async for chunk in self._stream_gemini(
                        resp, adapter, request.model
                    ):
                        yield chunk
                else:
                    async for chunk in self._stream_sse(
                        resp, adapter, provider
                    ):
                        yield chunk

        except aiohttp.ClientError as exc:
            raise StreamError(
                f"Stream error from {provider.value}: {exc}",
                provider=provider.value,
            ) from exc

    async def _stream_sse(
        self,
        resp: aiohttp.ClientResponse,
        adapter,
        provider: Provider,
    ) -> AsyncIterator[StreamChunk]:
        """Parse SSE (Server-Sent Events) streams for OpenAI / Anthropic."""
        index = 0
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace")
            chunk = adapter.parse_stream_chunk(line, index)
            if chunk:
                yield chunk
                index += 1

    async def _stream_gemini(
        self,
        resp: aiohttp.ClientResponse,
        adapter: type,
        model: str,
    ) -> AsyncIterator[StreamChunk]:
        """Parse Gemini's SSE-style JSON stream."""
        index = 0
        buffer = ""
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("data: "):
                line = line[6:]
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                buffer += line
                try:
                    data = json.loads(buffer)
                    buffer = ""
                except json.JSONDecodeError:
                    continue

            chunk = adapter.parse_stream_chunk(data, index, model)
            if chunk:
                yield chunk
                index += 1

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    async def quick_complete(
        self,
        prompt: str,
        *,
        provider: Provider,
        model: Optional[str] = None,
        system: Optional[str] = None,
    ) -> str:
        """
        One-liner convenience method — returns just the text content.

        Usage::

            text = await client.quick_complete(
                "What is Python?", provider=Provider.OPENAI
            )
        """
        msgs: List[Message] = []
        if system:
            msgs.append(Message.system(system))
        msgs.append(Message.user(prompt))
        resp = await self.complete(
            provider=provider, messages=msgs, model=model
        )
        return resp.content

    async def multi_provider_race(
        self,
        *,
        providers: List[Provider],
        messages: List[Message],
        model: Optional[str] = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """
        Fire the same request at multiple providers concurrently and
        return whichever response arrives first.  Useful for latency-
        sensitive workloads with provider redundancy.
        """
        tasks = [
            asyncio.create_task(
                self.complete(
                    provider=p,
                    messages=messages,
                    model=model,
                    max_tokens=max_tokens,
                )
            )
            for p in providers
        ]
        done, pending = await asyncio.wait(
            tasks, return_when=asyncio.FIRST_COMPLETED
        )
        # Cancel the slower tasks
        for t in pending:
            t.cancel()
        # Return the first successful result
        for t in done:
            if not t.exception():
                return t.result()
        # All failed — raise the first exception
        raise list(done)[0].exception()  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_status(
        status: int, body: str, provider: Provider
    ) -> None:
        """Translate HTTP status codes into typed exceptions."""
        if 200 <= status < 300:
            return

        preview = body[:500] if body else "(no body)"

        if status == 429:
            raise RateLimitError(
                f"Rate limited by {provider.value}: {preview}",
                provider=provider.value,
            )
        if status in (401, 403):
            raise AuthenticationError(
                f"Authentication failed for {provider.value}: {preview}",
                provider=provider.value,
            )
        if status >= 500:
            raise ProviderError(
                f"Server error from {provider.value} ({status}): {preview}",
                status_code=status,
                provider=provider.value,
            )
        raise LLMClientError(
            f"Unexpected status {status} from {provider.value}: {preview}",
            status_code=status,
            provider=provider.value,
        )
