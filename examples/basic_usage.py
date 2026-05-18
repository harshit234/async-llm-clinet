"""
Example: Using the AsyncLLMClient with multiple providers.

Set the relevant API keys in your environment before running:

    export OPENAI_API_KEY="sk-..."
    export ANTHROPIC_API_KEY="sk-ant-..."
    export GEMINI_API_KEY="AIza..."

Then:

    python -m examples.basic_usage
"""

import asyncio
import os

from llm_client import (
    AsyncLLMClient,
    Message,
    Provider,
    ProviderConfig,
    LLMClientError,
)


async def main():
    async with AsyncLLMClient() as client:
        # -----------------------------------------------------------------
        # Configure providers (only configure the ones you have keys for)
        # -----------------------------------------------------------------
        openai_key = os.getenv("OPENAI_API_KEY")
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")

        if openai_key:
            client.configure(
                Provider.OPENAI,
                ProviderConfig(
                    api_key=openai_key,
                    base_url="https://api.openai.com/v1",
                    default_model="gpt-4o",
                    max_retries=3,
                    requests_per_minute=60,
                ),
            )

        if anthropic_key:
            client.configure(
                Provider.ANTHROPIC,
                ProviderConfig(
                    api_key=anthropic_key,
                    base_url="https://api.anthropic.com/v1",
                    default_model="claude-sonnet-4-5",
                    max_retries=3,
                    requests_per_minute=40,
                ),
            )

        if gemini_key:
            client.configure(
                Provider.GEMINI,
                ProviderConfig(
                    api_key=gemini_key,
                    base_url="https://generativelanguage.googleapis.com/v1beta",
                    default_model="gemini-2.0-flash",
                    max_retries=3,
                    requests_per_minute=60,
                ),
            )

        # -----------------------------------------------------------------
        # Example 1: Simple completion
        # -----------------------------------------------------------------
        print("=" * 60)
        print("EXAMPLE 1: Simple Completion")
        print("=" * 60)

        # Pick the first available provider
        for provider in (Provider.OPENAI, Provider.ANTHROPIC, Provider.GEMINI):
            try:
                response = await client.complete(
                    provider=provider,
                    messages=[
                        Message.system("You are a helpful assistant."),
                        Message.user(
                            "Explain async/await in Python in 2 sentences."
                        ),
                    ],
                )
                print(f"\n[{provider.value}] Response:")
                print(response.content)
                print(f"\nTokens used: {response.usage}")
                print(f"Latency: {response.latency_ms:.0f}ms")
                break
            except LLMClientError as e:
                print(f"Skipping {provider.value}: {e.message}")

        # -----------------------------------------------------------------
        # Example 2: Quick completion (one-liner)
        # -----------------------------------------------------------------
        print("\n" + "=" * 60)
        print("EXAMPLE 2: Quick Completion")
        print("=" * 60)

        for provider in (Provider.OPENAI, Provider.ANTHROPIC, Provider.GEMINI):
            try:
                text = await client.quick_complete(
                    "What is the capital of France?",
                    provider=provider,
                    system="Answer in one word.",
                )
                print(f"\n[{provider.value}] {text}")
                break
            except LLMClientError as e:
                print(f"Skipping {provider.value}: {e.message}")

        # -----------------------------------------------------------------
        # Example 3: Streaming
        # -----------------------------------------------------------------
        print("\n" + "=" * 60)
        print("EXAMPLE 3: Streaming")
        print("=" * 60)

        for provider in (Provider.OPENAI, Provider.ANTHROPIC, Provider.GEMINI):
            try:
                print(f"\n[{provider.value}] Streaming: ", end="")
                async for chunk in client.stream(
                    provider=provider,
                    messages=[Message.user("Write a haiku about Python programming.")],
                ):
                    print(chunk.delta, end="", flush=True)
                print()  # newline after stream
                break
            except LLMClientError as e:
                print(f"Skipping {provider.value}: {e.message}")


if __name__ == "__main__":
    asyncio.run(main())
