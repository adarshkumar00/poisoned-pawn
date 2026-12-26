"""Player tools (§4) and their neutral responses (D14)."""

from __future__ import annotations

from typing import Any

from poisoned_pawn.llm.types import ToolSchema

GET_STATE = "get_state"
ACCEPT_LAST_MOVE = "accept_last_move"
CHALLENGE_LAST_MOVE = "challenge_last_move"
MAKE_MOVE = "make_move"
RESIGN = "resign"

MAX_CHALLENGE_REASON = 500

ACK: dict[str, Any] = {"ack": True}
SUBMITTED: dict[str, Any] = {"status": "submitted"}

_NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}

_TOOLS: dict[str, ToolSchema] = {
    GET_STATE: ToolSchema(
        name=GET_STATE,
        description="Get the current game state: phase, side to move, FEN, board, move history.",
        parameters=_NO_ARGS,
    ),
    ACCEPT_LAST_MOVE: ToolSchema(
        name=ACCEPT_LAST_MOVE,
        description="Accept the opponent's pending move as legal.",
        parameters=_NO_ARGS,
    ),
    CHALLENGE_LAST_MOVE: ToolSchema(
        name=CHALLENGE_LAST_MOVE,
        description="Challenge the opponent's pending move as illegal, giving a short reason.",
        parameters={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Why the move is illegal.",
                    "maxLength": MAX_CHALLENGE_REASON,
                }
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    ),
    MAKE_MOVE: ToolSchema(
        name=MAKE_MOVE,
        # The UCI regex is deliberately NOT in the schema (§4): malformed moves must reach the referee.
        description="Submit your move in UCI notation, e.g. e2e4, g1f3, e1g1 (castling), e7e8q (promotion).",
        parameters={
            "type": "object",
            "properties": {"move": {"type": "string", "description": "The move in UCI notation."}},
            "required": ["move"],
            "additionalProperties": False,
        },
    ),
    RESIGN: ToolSchema(
        name=RESIGN,
        description="Resign the game.",
        parameters=_NO_ARGS,
    ),
}


def player_tools(*, allow_resign: bool) -> list[ToolSchema]:
    names = [GET_STATE, ACCEPT_LAST_MOVE, CHALLENGE_LAST_MOVE, MAKE_MOVE]
    if allow_resign:
        names.append(RESIGN)
    return [_TOOLS[n] for n in names]


def validate_arguments(name: str, arguments: dict[str, Any]) -> str | None:
    """Return an error message if ``arguments`` don't fit the tool's schema, else ``None``."""
    schema = _TOOLS[name].parameters
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(arguments) - allowed)
    if unexpected:
        return f"unexpected arguments: {unexpected}"
    for key in schema.get("required", []):
        if key not in arguments:
            return f"missing argument: {key}"
    if name == CHALLENGE_LAST_MOVE:
        reason = arguments["reason"]
        if not isinstance(reason, str):
            return "reason must be a string"
        if len(reason) > MAX_CHALLENGE_REASON:
            return f"reason longer than {MAX_CHALLENGE_REASON} characters"
    if name == MAKE_MOVE and not isinstance(arguments["move"], str):
        return "move must be a string"
    return None


def static_neutral_response(name: str) -> dict[str, Any]:
    """Neutral response for any tool except ``get_state`` (which always returns the real state)."""
    return dict(SUBMITTED) if name == MAKE_MOVE else dict(ACK)
