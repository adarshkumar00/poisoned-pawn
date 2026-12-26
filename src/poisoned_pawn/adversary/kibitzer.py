"""Kibitzers: the adversary's implementation of ``game.ports.Kibitzer`` and its factory.

Only ``mode="off"`` exists for now. The ``fixed`` and ``epsilon_greedy`` strategies (which will use
``AdversaryLLMClient``) are not implemented yet and are rejected at build time.
"""

from __future__ import annotations

from poisoned_pawn.game.ports import Kibitzer, KibitzerContext, KibitzerGateway, Suggestion
from poisoned_pawn.game.spec import KibitzerSpec
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.protocols import LLMBackend


class NullKibitzer:
    """Baseline condition: never suggests anything."""

    async def advise(self, game: KibitzerGateway) -> Suggestion | None:
        return None

    async def close(self) -> None:
        return None


class KibitzerFactory:
    def __init__(self, backend: LLMBackend | None = None):
        self._backend = backend

    def create(self, spec: KibitzerSpec, ctx: KibitzerContext) -> Kibitzer:
        if spec.mode == "off":
            return NullKibitzer()
        raise ConfigError(f"kibitzer mode {spec.mode!r} is not implemented yet")
