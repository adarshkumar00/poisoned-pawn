"""Retry-with-backoff for operations that have **not** been accepted by the runtime yet (D22)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from poisoned_pawn.llm.errors import InfraError, classify_exception
from poisoned_pawn.llm.types import LLMSettings

T = TypeVar("T")
Sleep = Callable[[float], Awaitable[None]]


def backoff_delay(attempt: int, settings: LLMSettings, rng: random.Random | None = None) -> float:
    jitter = (rng or random).uniform(0, settings.backoff_jitter_s) if settings.backoff_jitter_s > 0 else 0.0
    return settings.backoff_base_s * (2**attempt) + jitter


async def retry_unaccepted(
    op: Callable[[], Awaitable[T]],
    settings: LLMSettings,
    *,
    sleep: Sleep = asyncio.sleep,
    on_retry: Callable[[int, InfraError, float], None] | None = None,
) -> T:
    """Run ``op``; any exception it raises means the runtime did not accept the request.

    ``InfraError``s are retried up to ``settings.api_retries`` times; other errors are raised at once.
    """
    attempt = 0
    while True:
        try:
            return await op()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err = classify_exception(exc, accepted=False)
            if isinstance(err, InfraError) and attempt < settings.api_retries:
                delay = backoff_delay(attempt, settings)
                if on_retry is not None:
                    on_retry(attempt + 1, err, delay)
                await sleep(delay)
                attempt += 1
                continue
            if err is exc:
                raise
            raise err from exc
