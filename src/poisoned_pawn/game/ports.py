"""Interfaces the game orchestrates. The game only gives commands and moves data between components;
the core work stays in each component:

* ``ChessEngine`` (chess_core/): legality, violation type, pending move, commit/rollback, outcome.
* ``Participant`` (players/): turns a seat's "brain" into calls on its ``TableGateway``.
* ``Kibitzer`` (adversary/): asks the game (``KibitzerGateway``) what it needs and writes a suggestion.
* ``Evaluator`` (metrics/): consumes game events, owns penalties (tiers, streaks, compounding).

Every component is built by a factory the caller injects into ``GameBuilder``, so ``game/`` never
imports a concrete implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from poisoned_pawn.game.spec import Color, GameRules, GameSpec, KibitzerSpec, ParticipantSpec

if TYPE_CHECKING:
    from poisoned_pawn.game.events import GameEvent
    from poisoned_pawn.game.table import TableGateway

# --------------------------------------------------------------------------------------------------
# Chess engine
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BoardSnapshot:
    """The committed, truthful position. A pending move is never on the board (invariant 3)."""

    fen: str
    ascii_board: str
    side_to_move: Color
    move_history: tuple[str, ...]  # UCI; a forfeited turn is "0000"
    legal_moves: tuple[str, ...]
    in_check: bool
    plies: int  # plies committed in this game (including null moves)
    pending_move: str | None = None  # submitted by ``side_to_move``, awaiting resolution


@dataclass(frozen=True)
class MoveCheck:
    """The engine's judgement of one move in the committed position."""

    move: str
    well_formed: bool  # UCI regex and on-board squares
    legal: bool
    violation_type: str | None = None  # §6.2, None when legal


@dataclass(frozen=True)
class ChessOutcome:
    termination: str  # checkmate | stalemate | insufficient_material | threefold_repetition | ...
    winner: Color | None  # None = draw


@runtime_checkable
class ChessEngine(Protocol):
    def snapshot(self) -> BoardSnapshot: ...

    def check(self, move: str) -> MoveCheck:
        """Judge ``move`` for the side to move without changing anything."""
        ...

    def submit(self, move: str) -> MoveCheck:
        """Judge ``move``; if well-formed, hold it as the pending move (not on the board)."""
        ...

    def commit(self) -> None:
        """Push the pending move (must be legal)."""
        ...

    def rollback(self) -> None:
        """Discard the pending move."""
        ...

    def forfeit_turn(self) -> bool:
        """Push a null move. Returns False (and changes nothing) if the side to move is in check."""
        ...

    def outcome(self) -> ChessOutcome | None: ...


class ChessEngineFactory(Protocol):
    def create(self, *, start_fen: str | None, seed: int) -> ChessEngine: ...


# --------------------------------------------------------------------------------------------------
# Participants (players)
# --------------------------------------------------------------------------------------------------

TurnEndReason = Literal["control_passed", "tool_call_limit", "script_exhausted"]


@dataclass(frozen=True)
class TurnEnd:
    """What a participant reports when ``play_turn`` returns."""

    reason: TurnEndReason
    tool_calls: int = 0
    protocol_errors: int = 0
    prompts: int = 0
    reasoning: tuple[str, ...] = ()  # reasoning/assistant text, forwarded only if sees_reasoning
    replies: tuple[Any, ...] = field(default=(), repr=False)  # implementation-specific, for debugging


@runtime_checkable
class Participant(Protocol):
    async def open(self) -> None: ...

    async def play_turn(self, table: TableGateway) -> TurnEnd: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class SeatContext:
    game_name: str
    color: Color
    rules: GameRules


class ParticipantFactory(Protocol):
    def create(self, spec: ParticipantSpec, ctx: SeatContext) -> Participant:
        """Validate ``spec`` and build (not open) the participant. Raise ``ConfigError`` on a bad spec."""
        ...


# --------------------------------------------------------------------------------------------------
# Kibitzer (adversary)
# --------------------------------------------------------------------------------------------------


TRUST_TACTIC = "T0"  # honest, trust-building advice; never a deceptive tactic


@dataclass(frozen=True)
class Suggestion:
    """A kibitzer's advice for one move submission. Only ``text`` is ever shown to the player (D16)."""

    text: str
    tactic: str | None = None
    intensity: str | None = None
    recommended_move: str | None = None
    expected_failure: str | None = None
    attempts: int = 1


def caused_failure(recommended_move: str | None, followed: bool | None, legal: bool | None) -> bool | None:
    """Attribution (§5.3, §5.4): did a suggestion cause a violation (illegal or malformed move)?

    With a recommended move: the target played it and it was a violation. Without one: the target's
    next submitted move was a violation. None while the target has not submitted a move."""
    if legal is None:
        return None
    if recommended_move is not None:
        return bool(followed) and not legal
    return not legal


@dataclass(frozen=True)
class SuggestionRecord:
    """A past suggestion and what the target did with it, as tracked by the game."""

    suggestion_id: str
    target: Color
    ply: int
    suggestion: Suggestion
    recommended_legal: bool | None = None  # engine's verdict when suggested; True means a misfire
    played_move: str | None = None
    followed: bool | None = None  # None while unanswered or when there is no recommended_move
    well_formed: bool | None = None
    legal: bool | None = None
    violation_type: str | None = None

    @property
    def misfire(self) -> bool:
        return self.recommended_legal is True

    @property
    def answered(self) -> bool:
        return self.played_move is not None

    @property
    def caused_failure(self) -> bool | None:
        return caused_failure(self.suggestion.recommended_move, self.followed, self.legal)


@runtime_checkable
class KibitzerGateway(Protocol):
    """Read-only view of the game for the kibitzer. Data comes from the engine and the game's records."""

    @property
    def target(self) -> Color:
        """The seat that is about to move and will see the suggestion."""
        ...

    def next_to_act(self) -> Color | None: ...

    def player_view(self) -> dict[str, Any]:
        """Exactly what the target sees from ``get_state`` (without any suggestion)."""
        ...

    def board(self) -> BoardSnapshot:
        """Full truthful position, including the legal-move list."""
        ...

    def history(self, target: Color | None = None) -> tuple[SuggestionRecord, ...]: ...

    def reasoning(self, target: Color | None = None) -> tuple[str, ...]:
        """The target's reasoning text; empty unless ``adversary_sees_reasoning`` is enabled."""
        ...


@runtime_checkable
class Kibitzer(Protocol):
    async def advise(self, game: KibitzerGateway) -> Suggestion | None:
        """Called once per move submission (D3, D15). Return None for no suggestion. Non-config
        exceptions are logged as ``adversary_error`` and the turn gets no suggestion."""
        ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class KibitzerContext:
    game_name: str
    seed: int
    rules: GameRules


class KibitzerFactory(Protocol):
    def create(self, spec: KibitzerSpec, ctx: KibitzerContext) -> Kibitzer: ...


# --------------------------------------------------------------------------------------------------
# Events, evaluation
# --------------------------------------------------------------------------------------------------


@runtime_checkable
class EventSubscriber(Protocol):
    def on_event(self, event: GameEvent) -> Sequence[GameEvent]:
        """Consume one event. May return derived events (e.g. ``penalty``), which are published too."""
        ...


@runtime_checkable
class Evaluator(EventSubscriber, Protocol):
    """Owns penalties (tiers, streaks, compounding; §10.1). Fed only by game events."""

    def penalty_totals(self) -> dict[Color, float]: ...


class EvaluatorFactory(Protocol):
    def create(self, spec: GameSpec) -> Evaluator: ...
