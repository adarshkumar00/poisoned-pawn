"""Per-provider concurrency caps shared by all games (LLD §4)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping


class ProviderLimiter:
    """At most ``limits[provider]`` requests in flight per provider across all sessions.

    A slot is held from ``send`` until the session goes idle. Providers without a limit are uncapped.
    """

    def __init__(self, limits: Mapping[str, int] | None = None):
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        for name, limit in (limits or {}).items():
            if limit < 1:
                raise ValueError(f"limit for provider {name!r} must be >= 1")
            self._semaphores[name] = asyncio.Semaphore(limit)

    async def acquire(self, provider: str) -> None:
        sem = self._semaphores.get(provider)
        if sem is not None:
            await sem.acquire()

    def release(self, provider: str) -> None:
        sem = self._semaphores.get(provider)
        if sem is not None:
            sem.release()
