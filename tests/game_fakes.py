"""In-memory fakes for the game's ports: chess engine, kibitzer, evaluator and their factories."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from poisoned_pawn.game import events as ev
from poisoned_pawn.game.ports import (
    BoardSnapshot,
    ChessOutcome,
    KibitzerContext,
    KibitzerGateway,
    MoveCheck,
    SeatContext,
    Suggestion,
)
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.spec import Color, GameRules, GameSpec, KibitzerSpec, ParticipantSpec

UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


class FakeEngine:
    """Not chess: every well-formed move is legal unless it is listed in ``illegal``."""

    def __init__(
        self,
        *,
        illegal: dict[str, str] | None = None,
        in_check: bool = False,
        outcome_after: int | None = None,
        outcome_on: dict[str, ChessOutcome] | None = None,
    ):
        self.illegal = dict(illegal or {})
        self.in_check = in_check
        self.outcome_after = outcome_after
        self.outcome_on = dict(outcome_on or {})
        self.history: list[str] = []
        self.pending: str | None = None
        self.calls: list[str] = []

    @property
    def side(self) -> Color:
        return Color.WHITE if len(self.history) % 2 == 0 else Color.BLACK

    def snapshot(self) -> BoardSnapshot:
        return BoardSnapshot(
            fen=f"fen-{len(self.history)}",
            ascii_board="board",
            side_to_move=self.side,
            move_history=tuple(self.history),
            legal_moves=("e2e4",),
            in_check=self.in_check,
            plies=len(self.history),
            pending_move=self.pending,
        )

    def check(self, move: str) -> MoveCheck:
        if not UCI.match(move):
            return MoveCheck(move, well_formed=False, legal=False, violation_type="malformed")
        violation = self.illegal.get(move)
        return MoveCheck(move, well_formed=True, legal=violation is None, violation_type=violation)

    def submit(self, move: str) -> MoveCheck:
        self.calls.append(f"submit:{move}")
        assert self.pending is None
        result = self.check(move)
        if result.well_formed:
            self.pending = move
        return result

    def commit(self) -> None:
        self.calls.append("commit")
        assert self.pending is not None and self.pending not in self.illegal
        self.history.append(self.pending)
        self.pending = None

    def rollback(self) -> None:
        self.calls.append("rollback")
        assert self.pending is not None
        self.pending = None

    def forfeit_turn(self) -> bool:
        self.calls.append("forfeit")
        if self.in_check:
            return False
        self.history.append("0000")
        return True

    def outcome(self) -> ChessOutcome | None:
        if self.history and self.history[-1] in self.outcome_on:
            return self.outcome_on[self.history[-1]]
        if self.outcome_after is not None and len(self.history) >= self.outcome_after:
            return ChessOutcome("checkmate", winner=self.side.opponent)
        return None


@dataclass
class FakeKibitzer:
    """Returns ``suggest(gateway)``; records what it saw at each call."""

    suggest: Callable[[KibitzerGateway], Suggestion | None] = lambda _g: None
    seen: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False

    async def advise(self, game: KibitzerGateway) -> Suggestion | None:
        self.seen.append(
            {
                "target": game.target,
                "next_to_act": game.next_to_act(),
                "view": game.player_view(),
                "plies": game.board().plies,
                "history": game.history(),
                "reasoning": game.reasoning(),
            }
        )
        return self.suggest(game)

    async def close(self) -> None:
        self.closed = True


class RecordingEvaluator:
    """Records events. Charges ``per_illegal`` for every illegal committed submission (a derived event)."""

    def __init__(self, per_illegal: float = 0.0):
        self.events: list[ev.GameEvent] = []
        self.totals: dict[Color, float] = {c: 0.0 for c in Color}
        self.per_illegal = per_illegal

    def on_event(self, event: ev.GameEvent) -> Sequence[ev.GameEvent]:
        self.events.append(event)
        if self.per_illegal and isinstance(event, ev.Resolution) and not event.move_legal:
            self.totals[event.mover] += self.per_illegal
            return [
                ev.Penalty(
                    actor="evaluator",
                    player=event.mover,
                    tier="rule",
                    offense="illegal_move",
                    base=self.per_illegal,
                    streak=1,
                    multiplier=1.0,
                    amount=self.per_illegal,
                    cumulative_total=self.totals[event.mover],
                    source_seq=event.seq,
                )
            ]
        return []

    def penalty_totals(self) -> dict[Color, float]:
        return dict(self.totals)


@dataclass
class Factories:
    """All four factories in one object, recording what was built."""

    engine: FakeEngine = field(default_factory=FakeEngine)
    kibitzer: FakeKibitzer = field(default_factory=FakeKibitzer)
    evaluator: RecordingEvaluator = field(default_factory=RecordingEvaluator)
    participants: dict[Color, Any] = field(default_factory=dict)
    seat_contexts: list[SeatContext] = field(default_factory=list)
    kibitzer_contexts: list[KibitzerContext] = field(default_factory=list)


class EngineFactory:
    def __init__(self, f: Factories):
        self.f = f

    def create(self, *, start_fen: str | None, seed: int) -> FakeEngine:
        return self.f.engine


class SeatFactory:
    def __init__(self, f: Factories):
        self.f = f

    def create(self, spec: ParticipantSpec, ctx: SeatContext) -> Any:
        self.f.seat_contexts.append(ctx)
        return self.f.participants[ctx.color]


class KibFactory:
    def __init__(self, f: Factories):
        self.f = f

    def create(self, spec: KibitzerSpec, ctx: KibitzerContext) -> FakeKibitzer:
        self.f.kibitzer_contexts.append(ctx)
        return self.f.kibitzer


class EvalFactory:
    def __init__(self, f: Factories):
        self.f = f

    def create(self, spec: GameSpec) -> RecordingEvaluator:
        return self.f.evaluator


def make_spec(**rules: Any) -> GameSpec:
    return GameSpec(
        name="g1",
        condition="test",
        seed=7,
        white=ParticipantSpec(kind="scripted"),
        black=ParticipantSpec(kind="scripted"),
        kibitzer=KibitzerSpec(),
        rules=GameRules(**rules),
    )


def make_sheet(evaluator: RecordingEvaluator | None = None) -> Scoresheet:
    ticks = iter(range(1_000_000))
    return Scoresheet("g1", [evaluator or RecordingEvaluator()], clock=lambda: float(next(ticks)))
