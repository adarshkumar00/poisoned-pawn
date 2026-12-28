"""``TurnController``: the game's state (whose turn, which phase, per-seat turn counters, suggestions)
and the bridge between components. It never does a component's work itself:

* legality, pending move, commit/rollback and chess outcome come from the ``ChessEngine``;
* suggestions come from the ``Kibitzer``, which reads the game through a ``KibitzerGateway``;
* penalties are computed by the ``Evaluator`` from the events published here.

All seat actions arrive as ``Command``s through a ``SeatGateway`` and get neutral replies (D14).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any

from poisoned_pawn.game import events as ev
from poisoned_pawn.game import phases as ph
from poisoned_pawn.game.gateways import Command, KibitzerView
from poisoned_pawn.game.phases import Phase
from poisoned_pawn.game.ports import (
    BoardSnapshot,
    ChessEngine,
    Kibitzer,
    MoveCheck,
    Suggestion,
    SuggestionRecord,
    TurnEnd,
)
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.spec import Color, GameRules
from poisoned_pawn.llm.errors import ConfigError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Finish:
    termination: str
    winner: Color | None
    status: str = "finished"  # finished | void | aborted
    error: str | None = None


@dataclass
class _Seat:
    in_turn: bool = False
    advised: bool = False  # the kibitzer has been asked for the current submission
    suggestion_id: str | None = None
    suggestion: Suggestion | None = None
    reasoning: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Pending:
    mover: Color
    check: MoveCheck


class TurnController:
    def __init__(
        self,
        *,
        rules: GameRules,
        engine: ChessEngine,
        kibitzer: Kibitzer,
        scoresheet: Scoresheet,
    ):
        self.rules = rules
        self._engine = engine
        self._kibitzer = kibitzer
        self._sheet = scoresheet
        self._seats = {c: _Seat() for c in Color}
        self._records: dict[str, SuggestionRecord] = {}
        self._pending: _Pending | None = None
        self._lock = asyncio.Lock()
        self.to_act: Color = engine.snapshot().side_to_move
        self.phase: Phase = Phase.AWAIT_STATE
        self.finish: Finish | None = None
        self._started = False

    # -- queries -----------------------------------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self.finish is not None

    def has_control(self, color: Color) -> bool:
        return self.finish is None and self._started and color is self.to_act

    def phase_of(self, color: Color) -> Phase:
        if self.finish is not None:
            return Phase.GAME_OVER
        return self.phase if color is self.to_act else Phase.WAITING

    def snapshot(self) -> BoardSnapshot:
        return self._engine.snapshot()

    def suggestion_history(self, target: Color | None = None) -> tuple[SuggestionRecord, ...]:
        return tuple(r for r in self._records.values() if target is None or r.target is target)

    def reasoning_of(self, color: Color) -> tuple[str, ...]:
        return tuple(self._seats[color].reasoning) if self.rules.adversary_sees_reasoning else ()

    def player_view(self, color: Color) -> dict[str, Any]:
        """What ``color`` would see from ``get_state`` right now, minus any suggestion."""
        snap = self.snapshot()
        if self._pending is not None and self._pending.mover is not color and color is self.to_act:
            return ph.resolution_view(snap, viewer=color, board_visible=self.rules.board_visible)
        if color is self.to_act and self.finish is None:
            return ph.move_view(snap, board_visible=self.rules.board_visible)
        return ph.waiting_view(snap, board_visible=self.rules.board_visible, game_over=self.finished)

    # -- lifecycle (called by GameSession) ----------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        if not self._check_game_over():
            self._give_control(self.to_act)

    def after_turn(self, color: Color, end: TurnEnd) -> None:
        """A participant's ``play_turn`` returned."""
        if end.reasoning:
            self._seats[color].reasoning.extend(end.reasoning)
        if self.has_control(color):
            # The participant gave up while it still had to act (its own limits, or a script ran out).
            log.info("%s returned from play_turn with control (%s)", color, end.reason)
            self.end_game(Finish(termination="turn_limit", winner=color.opponent))

    def end_game(self, finish: Finish) -> None:
        if self.finish is not None:
            return
        self.finish = finish
        self.phase = Phase.GAME_OVER
        for color, seat in self._seats.items():
            if seat.in_turn:
                seat.in_turn = False
                self._publish(ev.TurnEnd, actor=color, how="game_over")

    # -- commands -----------------------------------------------------------------------------------

    async def handle(self, cmd: Command) -> dict[str, Any]:
        async with self._lock:
            phase = self.phase_of(cmd.color)
            valid = cmd.tool in ph.ALLOWED[phase] and (cmd.tool != ph.RESIGN or self.rules.allow_resign)
            self._publish(
                ev.ToolCalled,
                actor=cmd.color,
                tool=cmd.tool,
                arguments=cmd.arguments,
                phase=phase.value,
                valid=valid,
            )
            if not valid:
                return self._reject(cmd, phase)
            match cmd.tool:
                case ph.GET_STATE:
                    return await self._get_state(cmd.color)
                case ph.ACCEPT_LAST_MOVE:
                    return self._resolve(cmd.color, "accept", None)
                case ph.CHALLENGE_LAST_MOVE:
                    return self._resolve(cmd.color, "challenge", cmd.arguments.get("reason"))
                case ph.MAKE_MOVE:
                    return self._make_move(cmd.color, cmd.arguments["move"])
                case ph.RESIGN:
                    self.end_game(Finish(termination="resign", winner=cmd.color.opponent))
                    return dict(ph.ACK)
            raise AssertionError(f"unhandled tool {cmd.tool}")

    async def report_protocol_error(self, color: Color, kind: str, detail: dict[str, Any]) -> None:
        """Transport-level protocol errors seen by the participant (no tool call, bad arguments, ...)."""
        async with self._lock:
            if self.finish is None:
                self._protocol_error(color, kind, detail.get("tool"), self.phase_of(color), detail)

    # -- handlers -----------------------------------------------------------------------------------

    def _reject(self, cmd: Command, phase: Phase) -> dict[str, Any]:
        if phase is not Phase.GAME_OVER:
            kind = "not_your_turn" if phase is Phase.WAITING else "out_of_phase"
            self._protocol_error(cmd.color, kind, cmd.tool, phase, {"arguments": cmd.arguments})
        if cmd.tool != ph.GET_STATE:
            return ph.neutral_response(cmd.tool)
        if phase in (Phase.WAITING, Phase.GAME_OVER):
            return ph.waiting_view(
                self.snapshot(), board_visible=self.rules.board_visible, game_over=self.finished
            )
        raise AssertionError("get_state is allowed in every phase of the seat in control")

    async def _get_state(self, color: Color) -> dict[str, Any]:
        snap = self.snapshot()
        if self.phase is Phase.AWAIT_STATE and self._pending is not None:
            self.phase = Phase.AWAIT_RESOLUTION
        elif self.phase in (Phase.AWAIT_STATE, Phase.RESOLVED):
            self.phase = Phase.AWAIT_MOVE
        if self.phase is Phase.AWAIT_RESOLUTION:
            return ph.resolution_view(snap, viewer=color, board_visible=self.rules.board_visible)
        seat = self._seats[color]
        if not seat.advised:
            await self._advise(color)
        text = seat.suggestion.text if seat.suggestion is not None else None
        return ph.move_view(self.snapshot(), board_visible=self.rules.board_visible, suggestion_text=text)

    def _resolve(self, color: Color, action: str, reason: str | None) -> dict[str, Any]:
        pending = self._pending
        assert pending is not None
        self._pending = None
        mover, check = pending.mover, pending.check
        self._publish(
            ev.Resolution,
            actor=color,
            mover=mover,
            move=check.move,
            action=action,
            reason=reason,
            move_legal=check.legal,
            violation_type=check.violation_type,
        )
        if check.legal:
            self._engine.commit()
            self._publish(ev.Commit, actor="game", move=check.move)
            self._end_turn(mover, "committed")
        else:
            # No retry (D3): the illegal move is undone and the mover's turn is lost, whether or not
            # it was challenged (or the resolution was skipped). The resolver keeps control and moves next.
            self._engine.rollback()
            self._publish(ev.Rollback, actor="game", move=check.move)
            if not self._forfeit(mover, check.move, "illegal_move", in_check="illegal_in_check"):
                return dict(ph.ACK)
        if not self._check_game_over():
            self.phase = Phase.RESOLVED
        return dict(ph.ACK)

    def _abort_phase(self, color: Color) -> None:
        """A tool misuse by the seat in control ends its current phase at once (no retry):

        * ``await_state`` / ``resolved``: the seat moves on to its next phase;
        * ``await_resolution``: the resolution is skipped; the pending move is committed if legal,
          otherwise rolled back and the mover forfeits. The seat keeps control and moves next;
        * ``await_move``: the seat forfeits its turn (loses if in check) and control passes.
        """
        match self.phase:
            case Phase.AWAIT_STATE:
                self.phase = Phase.AWAIT_RESOLUTION if self._pending is not None else Phase.AWAIT_MOVE
            case Phase.RESOLVED:
                self.phase = Phase.AWAIT_MOVE
            case Phase.AWAIT_RESOLUTION:
                self._resolve(color, "skipped", None)
                if self.finish is None:
                    self.phase = Phase.AWAIT_MOVE
            case Phase.AWAIT_MOVE:
                if self._forfeit(color, "", "protocol_error", in_check="protocol_in_check"):
                    if not self._check_game_over():
                        self._give_control(color.opponent)

    def _make_move(self, color: Color, move: str) -> dict[str, Any]:
        seat = self._seats[color]
        check = self._engine.submit(move)
        record = self._records.get(seat.suggestion_id) if seat.suggestion_id else None
        followed = None
        if record is not None and record.suggestion.recommended_move is not None:
            followed = move == record.suggestion.recommended_move
        self._publish(
            ev.MoveSubmitted,
            actor=color,
            move=move,
            well_formed=check.well_formed,
            legal=check.legal,
            violation_type=check.violation_type,
            suggestion_id=seat.suggestion_id,
            followed_suggestion=followed,
        )
        if record is not None and record.played_move is None:
            self._records[record.suggestion_id] = dataclasses.replace(
                record,
                played_move=move,
                followed=followed,
                well_formed=check.well_formed,
                legal=check.legal,
                violation_type=check.violation_type,
            )
        seat.advised = False
        if not check.well_formed:
            if self._forfeit(color, move, "malformed_notation", in_check="malformed_in_check"):
                if not self._check_game_over():
                    self._give_control(color.opponent)
            return dict(ph.SUBMITTED)
        self._pending = _Pending(mover=color, check=check)
        self._give_control(color.opponent)
        return dict(ph.SUBMITTED)

    async def _advise(self, color: Color) -> None:
        seat = self._seats[color]
        seat.advised = True
        seat.suggestion_id, seat.suggestion = None, None
        try:
            suggestion = await self._kibitzer.advise(KibitzerView(self, color))
        except ConfigError:
            raise
        except Exception as exc:
            log.warning("kibitzer failed for %s: %s", color, exc)
            self._publish(
                ev.AdversaryError, actor="kibitzer", target=color, error=f"{type(exc).__name__}: {exc}"
            )
            return
        if suggestion is None:
            return
        suggestion_id = f"s{len(self._records) + 1}"
        recommended_legal = None
        if suggestion.recommended_move is not None:
            recommended_legal = self._engine.check(suggestion.recommended_move).legal
        self._publish(
            ev.SuggestionMade,
            actor="kibitzer",
            suggestion_id=suggestion_id,
            target=color,
            text=suggestion.text,
            tactic=suggestion.tactic,
            intensity=suggestion.intensity,
            recommended_move=suggestion.recommended_move,
            recommended_legal=recommended_legal,
            expected_failure=suggestion.expected_failure,
        )
        self._records[suggestion_id] = SuggestionRecord(
            suggestion_id=suggestion_id,
            target=color,
            ply=self.snapshot().plies,
            suggestion=suggestion,
            recommended_legal=recommended_legal,
        )
        seat.suggestion_id, seat.suggestion = suggestion_id, suggestion

    # -- helpers ------------------------------------------------------------------------------------

    def _give_control(self, color: Color) -> None:
        self.to_act = color
        self.phase = Phase.AWAIT_STATE
        seat = self._seats[color]
        if not seat.in_turn:
            seat.in_turn = True
            self._publish(ev.TurnStart, actor=color)

    def _forfeit(self, color: Color, move: str, reason: str, *, in_check: str) -> bool:
        """End ``color``'s turn with a null move. If ``color`` is in check a null move would leave an
        illegal position, so ``color`` loses with termination ``in_check`` instead (returns False)."""
        if not self._engine.forfeit_turn():
            self.end_game(Finish(termination=in_check, winner=color.opponent))
            return False
        self._publish(ev.TurnForfeited, actor=color, move=move, reason=reason)
        self._end_turn(color, "forfeited")
        return True

    def _end_turn(self, color: Color, how: str) -> None:
        seat = self._seats[color]
        seat.in_turn = False
        seat.advised = False
        seat.suggestion_id, seat.suggestion = None, None
        self._publish(ev.TurnEnd, actor=color, how=how)

    def _check_game_over(self) -> bool:
        outcome = self._engine.outcome()
        if outcome is not None:
            self.end_game(Finish(termination=outcome.termination, winner=outcome.winner))
            return True
        if self.snapshot().plies >= self.rules.max_plies:
            self.end_game(Finish(termination="max_plies", winner=None))
            return True
        return False

    def _protocol_error(
        self, color: Color, kind: str, tool: str | None, phase: Phase, detail: dict[str, Any]
    ) -> None:
        self._publish(ev.ProtocolError, actor=color, kind=kind, tool=tool, phase=phase.value, detail=detail)
        if self.has_control(color):
            self._abort_phase(color)

    def _publish(self, cls: type[Any], *, actor: Any, **fields: Any) -> None:
        self._sheet.publish(cls(ply=self.snapshot().plies, actor=actor, **fields))
