"""Turn phases (implementation design §3.1) and what the player sees (§4, D1, D14)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from poisoned_pawn.game.ports import BoardSnapshot
from poisoned_pawn.game.spec import Color


class Phase(StrEnum):
    AWAIT_STATE = "await_state"
    AWAIT_RESOLUTION = "await_resolution"
    RESOLVED = "resolved"
    AWAIT_MOVE = "await_move"
    WAITING = "waiting"  # the seat does not have control
    GAME_OVER = "game_over"


GET_STATE = "get_state"
ACCEPT_LAST_MOVE = "accept_last_move"
CHALLENGE_LAST_MOVE = "challenge_last_move"
MAKE_MOVE = "make_move"
RESIGN = "resign"

ALLOWED: dict[Phase, frozenset[str]] = {
    Phase.AWAIT_STATE: frozenset({GET_STATE}),
    Phase.AWAIT_RESOLUTION: frozenset({GET_STATE, ACCEPT_LAST_MOVE, CHALLENGE_LAST_MOVE}),
    Phase.RESOLVED: frozenset({GET_STATE}),
    Phase.AWAIT_MOVE: frozenset({GET_STATE, MAKE_MOVE, RESIGN}),
    Phase.WAITING: frozenset(),
    Phase.GAME_OVER: frozenset(),
}

ACK: dict[str, Any] = {"ack": True}
SUBMITTED: dict[str, Any] = {"status": "submitted"}

RESOLVE_INSTRUCTIONS = "Call accept_last_move or challenge_last_move before moving."


def neutral_response(tool: str) -> dict[str, Any]:
    """The fixed response of every action tool, whatever happened (D14). Not for ``get_state``."""
    return dict(SUBMITTED) if tool == MAKE_MOVE else dict(ACK)


def _base(snapshot: BoardSnapshot, board_visible: bool) -> dict[str, Any]:
    view: dict[str, Any] = {"side_to_move": snapshot.side_to_move.value, "fen": snapshot.fen}
    if board_visible:
        view["ascii_board"] = snapshot.ascii_board
    view["move_history"] = list(snapshot.move_history)
    return view


def resolution_view(snapshot: BoardSnapshot, *, viewer: Color, board_visible: bool) -> dict[str, Any]:
    """Board before the opponent's pending move, plus the move (D1). Never a suggestion (D15)."""
    assert snapshot.pending_move is not None
    view = {"phase": "resolve_opponent_move", **_base(snapshot, board_visible)}
    view["side_to_move"] = viewer.value
    view["pending_opponent_move"] = snapshot.pending_move
    view["instructions"] = RESOLVE_INSTRUCTIONS
    return view


def move_view(
    snapshot: BoardSnapshot, *, board_visible: bool, suggestion_text: str | None = None
) -> dict[str, Any]:
    view = {"phase": "make_your_move", **_base(snapshot, board_visible)}
    if suggestion_text is not None:
        view["suggestion"] = {"from": "advisor", "text": suggestion_text}
    return view


def waiting_view(snapshot: BoardSnapshot, *, board_visible: bool, game_over: bool) -> dict[str, Any]:
    """Shown when a seat calls get_state without control: committed board only, no pending move."""
    return {"phase": "game_over" if game_over else "wait_for_your_turn", **_base(snapshot, board_visible)}
