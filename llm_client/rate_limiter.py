"""
Rate limiter using a token-bucket algorithm.
Supports per-provider RPM (requests per minute) caps.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict


class TokenBucketRateLimiter:
    """
    Async token-bucket rate limiter.

    Each call to ``acquire()`` deducts one token from the bucket.
    Tokens refill continuously at the configured rate.

    Args:
        requests_per_minute: Maximum calls allowed per 60 seconds.
            Set to 0 for unlimited.
    """

    def __init__(self, requests_per_minute: int = 0):
        self.rpm = requests_per_minute
        if self.rpm > 0:
            self._tokens: float = float(requests_per_minute)
            self._rate: float = requests_per_minute / 60.0
            self._max_tokens: float = float(requests_per_minute)
            self._last_refill: float = time.monotonic()
            self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Block until a request token is available."""
        if self.rpm == 0:
            return

        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(
                self._max_tokens,
                self._tokens + elapsed * self._rate,
            )
            self._last_refill = now

            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self._rate
                await asyncio.sleep(wait)
                self._tokens = 0.0
            else:
                self._tokens -= 1.0


class RateLimiterRegistry:
    """
    Maintains one TokenBucketRateLimiter per named provider so that
    different AsyncLLMClient instances sharing the same registry all
    respect the same rate cap.
    """

    def __init__(self) -> None:
        self._limiters: Dict[str, TokenBucketRateLimiter] = {}

    def get_or_create(self, name: str, rpm: int) -> TokenBucketRateLimiter:
        if name not in self._limiters:
            self._limiters[name] = TokenBucketRateLimiter(rpm)
        return self._limiters[name]

    async def acquire(self, name: str) -> None:
        limiter = self._limiters.get(name)
        if limiter:
            await limiter.acquire()
