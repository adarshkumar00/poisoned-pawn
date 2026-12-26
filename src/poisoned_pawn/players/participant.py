"""The scripted participant (no LLM). ``Participant`` and ``TurnEnd`` are game ports, re-exported here."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable

from poisoned_pawn.game.ports import Participant, TurnEnd, TurnEndReason
from poisoned_pawn.game.table import TableGateway

__all__ = ["Participant", "ScriptedParticipant", "TurnEnd", "TurnEndReason"]

TurnScript = Callable[[TableGateway, int], Awaitable[None]]


class ScriptedParticipant:
    """Acts through the ``TableGateway`` directly, with no LLM. ``script(table, turn_index)`` is called
    once per ``play_turn``."""

    def __init__(self, script: TurnScript):
        self._script = script
        self._turn = 0
        self.opened = False
        self.closed = False

    @classmethod
    def from_moves(cls, moves: Iterable[str]) -> ScriptedParticipant:
        """Accept any pending opponent move, then play the next move from ``moves``."""
        queue = list(moves)

        async def script(table: TableGateway, _turn: int) -> None:
            state = await table.get_state()
            if state.get("phase") == "resolve_opponent_move":
                await table.accept_last_move()
                if not table.has_control():
                    return
                await table.get_state()  # RESOLVED -> AWAIT_MOVE (implementation design §3.1)
            if queue:
                await table.make_move(queue.pop(0))

        return cls(script)

    async def open(self) -> None:
        self.opened = True

    async def play_turn(self, table: TableGateway) -> TurnEnd:
        await self._script(table, self._turn)
        self._turn += 1
        return TurnEnd(reason="control_passed" if not table.has_control() else "script_exhausted")

    async def close(self) -> None:
        self.closed = True
