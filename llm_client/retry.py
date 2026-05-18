"""
Retry logic with exponential back-off and jitter.
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Callable, Optional, Tuple, Type

from .exceptions import LLMClientError, ProviderError, RateLimitError, TimeoutError

logger = logging.getLogger(__name__)

# Exceptions that are safe to retry
RETRYABLE_EXCEPTIONS: Tuple[Type[LLMClientError], ...] = (
    RateLimitError,
    ProviderError,
    TimeoutError,
)


async def retry_async(
    coro_fn: Callable,
    *args,
    max_retries: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 60.0,
    jitter: bool = True,
    on_retry: Optional[Callable[[int, Exception, float], None]] = None,
    **kwargs,
):
    """
    Execute *coro_fn(*args, **kwargs)* with exponential back-off retries.

    Args:
        coro_fn:     Async callable to invoke.
        max_retries: Maximum number of additional attempts after the first failure.
        min_wait:    Initial back-off delay in seconds.
        max_wait:    Maximum back-off delay in seconds.
        jitter:      Add random jitter to the delay to avoid thundering herd.
        on_retry:    Optional hook called before each retry with
                     (attempt_number, exception, wait_seconds).
    """
    attempt = 0
    wait = min_wait

    while True:
        try:
            return await coro_fn(*args, **kwargs)
        except RETRYABLE_EXCEPTIONS as exc:
            attempt += 1
            if attempt > max_retries:
                logger.error(
                    "Max retries (%d) exceeded. Last error: %s", max_retries, exc
                )
                raise

            # Honour Retry-After if the provider told us how long to wait
            if isinstance(exc, RateLimitError) and exc.retry_after:
                delay = exc.retry_after
            else:
                delay = min(wait, max_wait)
                if jitter:
                    delay += random.uniform(0, delay * 0.2)

            logger.warning(
                "Attempt %d/%d failed (%s). Retrying in %.1fs…",
                attempt,
                max_retries,
                exc.__class__.__name__,
                delay,
            )
            if on_retry:
                on_retry(attempt, exc, delay)

            await asyncio.sleep(delay)
            wait = min(wait * 2, max_wait)  # exponential back-off
        except Exception:
            # Non-retryable — re-raise immediately
            raise
