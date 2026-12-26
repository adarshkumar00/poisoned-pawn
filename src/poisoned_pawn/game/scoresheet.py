"""The scoresheet: the game's ordered event log, fanned out to subscribers (evaluator, sinks)."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence

from poisoned_pawn.game.events import GameEvent
from poisoned_pawn.game.ports import EventSubscriber

MAX_DERIVED_DEPTH = 4


class Scoresheet:
    def __init__(
        self,
        game: str,
        subscribers: Sequence[EventSubscriber] = (),
        *,
        clock: Callable[[], float] = time.time,
    ):
        self.game = game
        self._subscribers = list(subscribers)
        self._clock = clock
        self._events: list[GameEvent] = []

    @property
    def events(self) -> tuple[GameEvent, ...]:
        return tuple(self._events)

    def subscribe(self, subscriber: EventSubscriber) -> None:
        self._subscribers.append(subscriber)

    def publish(self, event: GameEvent) -> GameEvent:
        """Stamp, store and fan out ``event``, then any events subscribers derive from it (breadth-first)."""
        first = self._stamp(event)
        queue: deque[tuple[GameEvent, int]] = deque([(first, 0)])
        while queue:
            current, depth = queue.popleft()
            for subscriber in self._subscribers:
                derived = subscriber.on_event(current) or ()
                if depth >= MAX_DERIVED_DEPTH and derived:
                    raise RuntimeError("derived events nested too deeply")
                for item in derived:
                    queue.append((self._stamp(item), depth + 1))
        return first

    def _stamp(self, event: GameEvent) -> GameEvent:
        stamped = event.model_copy(
            update={"game": self.game, "seq": len(self._events) + 1, "ts": self._clock()}
        )
        self._events.append(stamped)
        return stamped
