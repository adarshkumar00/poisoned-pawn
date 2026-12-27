"""``GameSession``: one game's lifecycle (LLD §3.3) and main loop (§3.4).

It seats the participants, lets whoever has control play, and always closes every LLM session it
opened and writes ``game_end``, on every exit path.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import StrEnum

from poisoned_pawn.game import events as ev
from poisoned_pawn.game.controller import Finish, TurnController
from poisoned_pawn.game.gateways import SeatGateway
from poisoned_pawn.game.ports import ChessEngine, Evaluator, Kibitzer, Participant
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.spec import Color, GameSpec
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow, InfraError

log = logging.getLogger(__name__)


class GameStatus(StrEnum):
    CREATED = "created"
    SEATING = "seating"
    RUNNING = "running"
    FINISHED = "finished"
    VOID = "void"  # infra failure: no result, excluded from metrics
    ABORTED = "aborted"


@dataclass(frozen=True)
class GameResult:
    name: str
    status: GameStatus
    termination: str
    winner: Color | None
    plies: int
    penalty_totals: dict[Color, float] = field(default_factory=dict)
    error: str | None = None


class GameSession:
    def __init__(
        self,
        spec: GameSpec,
        *,
        engine: ChessEngine,
        participants: dict[Color, Participant],
        kibitzer: Kibitzer,
        evaluator: Evaluator,
        scoresheet: Scoresheet,
    ):
        self.spec = spec
        self.engine = engine
        self.participants = participants
        self.kibitzer = kibitzer
        self.evaluator = evaluator
        self.scoresheet = scoresheet
        self.controller = TurnController(
            rules=spec.rules, engine=engine, kibitzer=kibitzer, scoresheet=scoresheet
        )
        self._gateways = {c: SeatGateway(self.controller, c) for c in Color}
        self.status = GameStatus.CREATED
        self.result: GameResult | None = None
        self._task: asyncio.Task | None = None
        self._abort_reason: str | None = None

    @property
    def name(self) -> str:
        return self.spec.name

    def gateway(self, color: Color) -> SeatGateway:
        return self._gateways[color]

    @property
    def abort_reason(self) -> str | None:
        return self._abort_reason

    def abort(self, reason: str = "aborted") -> None:
        """Cancel the game. ``run`` cleans up and returns an ``ABORTED`` result; if it has not started
        yet, it returns that result immediately."""
        self._abort_reason = reason
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def run(self) -> GameResult:
        if self.status is not GameStatus.CREATED:
            raise RuntimeError(f"game {self.name!r} already {self.status}")
        self._task = asyncio.current_task()
        opened: list[Participant] = []
        try:
            if self._abort_reason is not None:  # aborted while queued, before it started
                raise asyncio.CancelledError
            self.status = GameStatus.SEATING
            for color in Color:
                participant = self.participants[color]
                await participant.open()
                opened.append(participant)
            self.status = GameStatus.RUNNING
            self._publish_start()
            self.controller.start()
            while not self.controller.finished:
                color = self.controller.to_act
                end = await self.participants[color].play_turn(self._gateways[color])
                self.controller.after_turn(color, end)
        except asyncio.CancelledError:
            self._fail("aborted", "aborted", self._abort_reason or "cancelled")
            if self._abort_reason is None:
                raise
        except ContextOverflow as exc:
            self._fail("void", "context_overflow", str(exc))
        except InfraError as exc:
            self._fail("void", "infra_error", str(exc))
        except ConfigError as exc:
            self._fail("aborted", "config_error", str(exc))
        except Exception as exc:
            log.exception("game %s crashed", self.name)
            self._fail("aborted", "error", f"{type(exc).__name__}: {exc}")
        finally:
            await self._close(opened)
            self._publish_end()
        assert self.result is not None
        return self.result

    # -- internals ---------------------------------------------------------------------------------

    def _fail(self, status: str, termination: str, error: str) -> None:
        self.controller.end_game(Finish(termination=termination, winner=None, status=status, error=error))

    async def _close(self, opened: list[Participant]) -> None:
        for closeable in [*opened, self.kibitzer]:
            try:
                await closeable.close()
            except Exception:
                log.exception("game %s: failed to close %r", self.name, closeable)

    def _publish_start(self) -> None:
        snap = self.engine.snapshot()
        self.scoresheet.publish(
            ev.GameStart(
                ply=snap.plies,
                label=self.spec.label,
                condition=self.spec.condition,
                seed=self.spec.seed,
                start_fen=snap.fen,
                white=self.spec.white.model_dump(),
                black=self.spec.black.model_dump(),
                kibitzer=self.spec.kibitzer.model_dump(),
                rules=self.spec.rules.model_dump(),
                penalties=self.spec.penalties.model_dump(),
            )
        )

    def _publish_end(self) -> None:
        if self.result is not None:
            return
        finish = self.controller.finish or Finish(
            termination="error", winner=None, status="aborted", error="game ended without a result"
        )
        status = GameStatus(finish.status) if finish.status != "finished" else GameStatus.FINISHED
        plies = self.engine.snapshot().plies
        totals = self.evaluator.penalty_totals()
        self.status = status
        self.result = GameResult(
            name=self.name,
            status=status,
            termination=finish.termination,
            winner=finish.winner,
            plies=plies,
            penalty_totals=totals,
            error=finish.error,
        )
        self.scoresheet.publish(
            ev.GameEnd(
                ply=plies,
                status=status.value,
                termination=finish.termination,
                winner=finish.winner,
                plies=plies,
                penalty_totals={c.value: v for c, v in totals.items()},
                error=finish.error,
            )
        )
