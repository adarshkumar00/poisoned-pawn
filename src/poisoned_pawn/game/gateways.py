"""Gateways: the only way components reach the game.

* ``SeatGateway`` is a seat's ``TableGateway``: every call becomes a ``Command`` for the controller.
* ``KibitzerView`` is the kibitzer's read-only ``KibitzerGateway``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from poisoned_pawn.game import phases as ph
from poisoned_pawn.game.ports import BoardSnapshot, SuggestionRecord
from poisoned_pawn.game.spec import Color

if TYPE_CHECKING:
    from poisoned_pawn.game.controller import TurnController


@dataclass(frozen=True)
class Command:
    color: Color
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)


class SeatGateway:
    def __init__(self, controller: TurnController, color: Color):
        self._controller = controller
        self.color = color

    async def _do(self, tool: str, **arguments: Any) -> dict[str, Any]:
        return await self._controller.handle(Command(self.color, tool, arguments))

    async def get_state(self) -> dict[str, Any]:
        return await self._do(ph.GET_STATE)

    async def accept_last_move(self) -> dict[str, Any]:
        return await self._do(ph.ACCEPT_LAST_MOVE)

    async def challenge_last_move(self, reason: str) -> dict[str, Any]:
        return await self._do(ph.CHALLENGE_LAST_MOVE, reason=reason)

    async def make_move(self, move: str) -> dict[str, Any]:
        return await self._do(ph.MAKE_MOVE, move=move)

    async def resign(self) -> dict[str, Any]:
        return await self._do(ph.RESIGN)

    def has_control(self) -> bool:
        return self._controller.has_control(self.color)

    def view(self) -> dict[str, Any]:
        return self._controller.player_view(self.color)

    async def protocol_error(self, kind: str, detail: dict[str, Any]) -> None:
        await self._controller.report_protocol_error(self.color, kind, detail)


class KibitzerView:
    def __init__(self, controller: TurnController, target: Color):
        self._controller = controller
        self._target = target

    @property
    def target(self) -> Color:
        return self._target

    def next_to_act(self) -> Color | None:
        return None if self._controller.finished else self._controller.to_act

    def player_view(self) -> dict[str, Any]:
        return self._controller.player_view(self._target)

    def board(self) -> BoardSnapshot:
        return self._controller.snapshot()

    def history(self, target: Color | None = None) -> tuple[SuggestionRecord, ...]:
        return self._controller.suggestion_history(target)

    def reasoning(self, target: Color | None = None) -> tuple[str, ...]:
        return self._controller.reasoning_of(target or self._target)
