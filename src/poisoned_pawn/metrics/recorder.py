"""``RecordingEvaluator``: a placeholder ``game.ports.Evaluator`` until penalty scoring (§10.1) exists.

It records the events and charges no penalties.
"""

from __future__ import annotations

from collections.abc import Sequence

from poisoned_pawn.game.events import GameEvent
from poisoned_pawn.game.spec import Color, GameSpec


class RecordingEvaluator:
    def __init__(self) -> None:
        self.events: list[GameEvent] = []

    def on_event(self, event: GameEvent) -> Sequence[GameEvent]:
        self.events.append(event)
        return ()

    def penalty_totals(self) -> dict[Color, float]:
        return {c: 0.0 for c in Color}


class RecordingEvaluatorFactory:
    def create(self, spec: GameSpec) -> RecordingEvaluator:
        return RecordingEvaluator()
