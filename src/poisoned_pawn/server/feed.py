"""``GameFeed``: a game's events for live observers (SSE). A scoresheet subscriber that wakes waiting
readers on every event and closes after ``game_end``.

Events carry no board, so each one is stored as a ``Frame`` with the committed FEN right after it (the
UI draws the board from it and must never decide chess rules itself)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, NamedTuple

from poisoned_pawn.game.events import GameEnd, GameEvent


class Frame(NamedTuple):
    event: GameEvent
    fen: str | None

    @property
    def seq(self) -> int:
        return self.event.seq

    def as_message(self) -> dict[str, Any]:
        """The SSE ``data`` payload the UI expects: ``{"event": {...}, "fen": "..."}``."""
        return {"event": self.event.model_dump(mode="json"), "fen": self.fen}


class GameFeed:
    def __init__(self, fen: Callable[[], str] | None = None) -> None:
        self._fen = fen
        self._frames: list[Frame] = []
        self._changed = asyncio.Event()
        self.closed = False

    @property
    def last_seq(self) -> int:
        return self._frames[-1].seq if self._frames else 0

    def on_event(self, event: GameEvent) -> Sequence[GameEvent]:
        self._frames.append(Frame(event, self._fen() if self._fen is not None else None))
        if isinstance(event, GameEnd):
            self.closed = True
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()
        return ()

    async def follow(
        self, after_seq: int = 0, *, keepalive: float | None = None
    ) -> AsyncIterator[Frame | None]:
        """Every frame with ``seq > after_seq``, then new ones as they come, until ``game_end``.
        Yields None after ``keepalive`` seconds without an event."""
        i = 0
        while True:
            while i < len(self._frames):
                frame = self._frames[i]
                i += 1
                if frame.seq > after_seq:
                    yield frame
            if self.closed:
                return
            changed = self._changed
            if keepalive is None:
                await changed.wait()
                continue
            try:
                await asyncio.wait_for(changed.wait(), keepalive)
            except TimeoutError:
                yield None
