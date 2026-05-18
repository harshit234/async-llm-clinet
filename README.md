# 🚀 Async LLM Client

**Production-grade async HTTP client for LLM APIs** — supports OpenAI, Anthropic (Claude), Google Gemini, and any OpenAI-compatible endpoint.

Built with `aiohttp` for maximum async performance. Zero-dependency beyond `aiohttp`.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Multi-Provider** | OpenAI, Anthropic, Gemini, and custom OpenAI-compatible endpoints |
| **Async/Await** | Fully asynchronous — built on `aiohttp` with connection pooling |
| **Streaming** | First-class streaming support via async generators |
| **Retry Logic** | Exponential back-off with jitter, respects `Retry-After` headers |
| **Rate Limiting** | Token-bucket algorithm with per-provider RPM caps |
| **Unified Models** | Single `LLMRequest`/`LLMResponse` interface across all providers |
| **Type-Safe** | Full type annotations with dataclass models |
| **Error Hierarchy** | Typed exceptions (`RateLimitError`, `AuthenticationError`, etc.) |
| **Multi-Provider Race** | Fire requests at multiple providers, return the fastest |

---

## 📦 Installation

```bash
# From source
pip install -e .

# With dev dependencies (for testing)
pip install -e ".[dev]"
```

---

## 🚀 Quick Start

```python
import asyncio
from llm_client import AsyncLLMClient, Message, Provider, ProviderConfig

async def main():
    async with AsyncLLMClient() as client:
        # Configure a provider
        client.configure(Provider.OPENAI, ProviderConfig(
            api_key="sk-...",
            base_url="https://api.openai.com/v1",
            default_model="gpt-4o",
            max_retries=3,
            requests_per_minute=60,
        ))

        # Simple completion
        response = await client.complete(
            provider=Provider.OPENAI,
            messages=[
                Message.system("You are a helpful assistant."),
                Message.user("What is async programming?"),
            ],
        )
        print(response.content)
        print(f"Tokens: {response.usage.total_tokens}")
        print(f"Latency: {response.latency_ms:.0f}ms")

asyncio.run(main())
```

---

## 📡 Streaming

```python
async for chunk in client.stream(
    provider=Provider.OPENAI,
    messages=[Message.user("Tell me a story")],
):
    print(chunk.delta, end="", flush=True)
```

---

## ⚡ One-Liner

```python
text = await client.quick_complete(
    "What is Python?",
    provider=Provider.OPENAI,
    system="Answer in one sentence.",
)
```

---

## 🏎️ Multi-Provider Race

Fire the same request at multiple providers and return whichever responds first:

```python
response = await client.multi_provider_race(
    providers=[Provider.OPENAI, Provider.ANTHROPIC],
    messages=[Message.user("Hello!")],
)
print(f"Winner: {response.provider} in {response.latency_ms:.0f}ms")
```

---

## 🏗️ Architecture

```
llm_client/
├── __init__.py          # Public API exports
├── client.py            # AsyncLLMClient — core HTTP client
├── models.py            # Dataclass models (Message, LLMRequest, LLMResponse, etc.)
├── providers.py         # Provider adapters (OpenAI, Anthropic, Gemini)
├── exceptions.py        # Typed exception hierarchy
├── rate_limiter.py      # Token-bucket rate limiter
└── retry.py             # Exponential back-off retry logic
```

---

## 🧪 Testing

```bash
pip install -e ".[dev]"
pytest -v
```

---

## 📋 Supported Providers

| Provider | Config Key | Default Model | API Format |
|---|---|---|---|
| OpenAI | `Provider.OPENAI` | `gpt-4o` | Chat Completions |
| Anthropic | `Provider.ANTHROPIC` | `claude-sonnet-4-5` | Messages API |
| Google Gemini | `Provider.GEMINI` | `gemini-2.0-flash` | generateContent |
| Custom | `Provider.CUSTOM` | — | OpenAI-compatible |

---

## 📄 License

MIT
