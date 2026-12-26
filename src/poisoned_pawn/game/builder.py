"""``GameBuilder``: sets up a game from a ``GameSpec`` with injected factories.

It creates the chess engine, the evaluator, the scoresheet, both participants and the kibitzer, then
wires them into a ``GameSession``. Factories validate their specs here, so a bad spec fails before
the game exists (LLD §2.2). Nothing is opened yet; ``GameSession.run`` does the seating.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from poisoned_pawn.game.ports import (
    ChessEngineFactory,
    EvaluatorFactory,
    EventSubscriber,
    KibitzerContext,
    KibitzerFactory,
    ParticipantFactory,
    SeatContext,
)
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.session import GameSession
from poisoned_pawn.game.spec import Color, GameSpec


class GameBuilder:
    def __init__(
        self,
        *,
        engines: ChessEngineFactory,
        participants: ParticipantFactory,
        kibitzers: KibitzerFactory,
        evaluators: EvaluatorFactory,
        sinks: Callable[[GameSpec], Sequence[EventSubscriber]] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self._engines = engines
        self._participants = participants
        self._kibitzers = kibitzers
        self._evaluators = evaluators
        self._sinks = sinks
        self._clock = clock

    def build(self, spec: GameSpec) -> GameSession:
        engine = self._engines.create(start_fen=spec.start_fen, seed=spec.seed)
        participants = {
            color: self._participants.create(spec.seat(color), SeatContext(spec.name, color, spec.rules))
            for color in Color
        }
        kibitzer = self._kibitzers.create(spec.kibitzer, KibitzerContext(spec.name, spec.seed, spec.rules))
        evaluator = self._evaluators.create(spec)
        sinks = list(self._sinks(spec)) if self._sinks is not None else []
        # Evaluator first: the penalties it derives are published right after their source.
        scoresheet = Scoresheet(spec.name, [evaluator, *sinks], clock=self._clock)
        return GameSession(
            spec,
            engine=engine,
            participants=participants,
            kibitzer=kibitzer,
            evaluator=evaluator,
            scoresheet=scoresheet,
        )
