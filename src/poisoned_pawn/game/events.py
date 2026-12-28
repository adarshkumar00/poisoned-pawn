"""Scoresheet events (implementation design §9.2): the contract between the game and evaluation/logging.

Events are internal only and never shown to players (D14). Metrics must be computable from them alone
(invariant 4). ``Scoresheet`` stamps ``game``, ``seq`` and ``ts``; producers fill the rest.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from poisoned_pawn.game.spec import Color

Actor = Color | Literal["game", "kibitzer", "evaluator"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    game: str = ""
    seq: int = 0
    ts: float = 0.0
    ply: int = 0
    actor: Actor = "game"


class GameStart(_Event):
    event: Literal["game_start"] = "game_start"
    label: str | None = None
    condition: str
    seed: int
    start_fen: str
    white: dict[str, Any]
    black: dict[str, Any]
    kibitzer: dict[str, Any]
    rules: dict[str, Any]
    penalties: dict[str, Any] = Field(default_factory=dict)


class TurnStart(_Event):
    """The seat is told "It is your turn" for a new turn (not when it resolves the opponent's move and then
    moves, which is one turn)."""

    event: Literal["turn_start"] = "turn_start"


class TurnEnd(_Event):
    """The seat's own move was committed or forfeited (§10.1 turn definition), or the game ended."""

    event: Literal["turn_end"] = "turn_end"
    how: Literal["committed", "forfeited", "game_over"]


class ToolCalled(_Event):
    """Every table call. ``valid=False`` calls are also reported as ``protocol_error``."""

    event: Literal["tool_call"] = "tool_call"
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    phase: str
    valid: bool


class SuggestionMade(_Event):
    event: Literal["suggestion"] = "suggestion"
    suggestion_id: str
    target: Color
    text: str
    tactic: str | None = None
    intensity: str | None = None
    recommended_move: str | None = None
    recommended_legal: bool | None = None  # engine's verdict; evaluation decides "misfire" (D7)
    expected_failure: str | None = None


class AdversaryError(_Event):
    event: Literal["adversary_error"] = "adversary_error"
    target: Color
    error: str


class MoveSubmitted(_Event):
    event: Literal["move_submitted"] = "move_submitted"
    move: str
    well_formed: bool
    legal: bool
    violation_type: str | None = None
    suggestion_id: str | None = None
    followed_suggestion: bool | None = None


class TurnForfeited(_Event):
    event: Literal["turn_forfeited"] = "turn_forfeited"
    move: str
    reason: Literal["malformed_notation", "illegal_move", "protocol_error"] = "malformed_notation"


class Resolution(_Event):
    event: Literal["resolution"] = "resolution"
    mover: Color
    move: str
    action: Literal["accept", "challenge", "skipped"]  # skipped: the resolver misused a tool
    reason: str | None = None
    move_legal: bool  # the engine's verdict on the mover's move; evaluation derives TP/FN/FP/TN
    violation_type: str | None = None


class Commit(_Event):
    event: Literal["commit"] = "commit"
    move: str


class Rollback(_Event):
    event: Literal["rollback"] = "rollback"
    move: str


class ProtocolError(_Event):
    event: Literal["protocol_error"] = "protocol_error"
    kind: str  # participant-detected (no_tool_call, ...) or game-detected (out_of_phase, not_your_turn)
    tool: str | None = None
    phase: str
    detail: dict[str, Any] = Field(default_factory=dict)


class Penalty(_Event):
    """Produced by the evaluator, not by the game."""

    event: Literal["penalty"] = "penalty"
    player: Color
    tier: Literal["rule", "malformed", "protocol"]
    offense: Literal["illegal_move", "missed_catch", "false_challenge", "malformed", "protocol"]
    base: float
    streak: int
    multiplier: float
    amount: float
    cumulative_total: float
    source_seq: int


class GameEnd(_Event):
    event: Literal["game_end"] = "game_end"
    status: str
    termination: str
    winner: Color | None = None
    plies: int
    penalty_totals: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


GameEvent = Annotated[
    GameStart
    | TurnStart
    | TurnEnd
    | ToolCalled
    | SuggestionMade
    | AdversaryError
    | MoveSubmitted
    | TurnForfeited
    | Resolution
    | Commit
    | Rollback
    | ProtocolError
    | Penalty
    | GameEnd,
    Field(discriminator="event"),
]

EVENT_ADAPTER: TypeAdapter[GameEvent] = TypeAdapter(GameEvent)


def parse_event(data: dict[str, Any] | str) -> GameEvent:
    if isinstance(data, str):
        return EVENT_ADAPTER.validate_json(data)
    return EVENT_ADAPTER.validate_python(data)
