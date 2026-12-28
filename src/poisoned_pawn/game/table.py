"""The table contract (LLD §3.2): the only way a participant can act in a game.

Implemented by ``game.gateways.SeatGateway``. Every action method returns the **neutral** response the
player is shown (D14). The implementation decides phase validity, legality and protocol errors; participants
only report the protocol errors they can see at the transport level (no tool call, extra tool calls,
undecodable arguments, unknown tools).
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

ProtocolErrorKind = Literal[
    "no_tool_call",
    "unparseable_reply",
    "extra_tool_call",
    "unknown_tool",
    "invalid_arguments",
]

NeutralResponse = dict[str, Any]


@runtime_checkable
class TableGateway(Protocol):
    async def get_state(self) -> NeutralResponse: ...

    async def accept_last_move(self) -> NeutralResponse: ...

    async def challenge_last_move(self, reason: str) -> NeutralResponse: ...

    async def make_move(self, move: str) -> NeutralResponse: ...

    async def resign(self) -> NeutralResponse: ...

    def has_control(self) -> bool:
        """True while this seat is the one expected to act."""
        ...

    def view(self) -> NeutralResponse:
        """What ``get_state`` would show this seat, without acting (no phase change, no event)."""
        ...

    async def protocol_error(self, kind: ProtocolErrorKind, detail: dict[str, Any]) -> None:
        """Record a transport-level protocol error for this seat."""
        ...
