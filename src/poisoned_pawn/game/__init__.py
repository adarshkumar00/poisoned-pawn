"""Game orchestration: sets up a game from a ``GameSpec`` and bridges the chess engine, the players,
the kibitzer and evaluation. It holds the game state but delegates all core work to the components."""

from poisoned_pawn.game.builder import GameBuilder
from poisoned_pawn.game.controller import Finish, TurnController
from poisoned_pawn.game.gateways import Command, KibitzerView, SeatGateway
from poisoned_pawn.game.phases import Phase
from poisoned_pawn.game.ports import (
    BoardSnapshot,
    ChessEngine,
    ChessEngineFactory,
    ChessOutcome,
    Evaluator,
    EvaluatorFactory,
    EventSubscriber,
    Kibitzer,
    KibitzerContext,
    KibitzerFactory,
    KibitzerGateway,
    MoveCheck,
    Participant,
    ParticipantFactory,
    SeatContext,
    Suggestion,
    SuggestionRecord,
    TurnEnd,
)
from poisoned_pawn.game.scoresheet import Scoresheet
from poisoned_pawn.game.session import GameResult, GameSession, GameStatus
from poisoned_pawn.game.spec import Color, GameRules, GameSpec, KibitzerSpec, ParticipantSpec
from poisoned_pawn.game.table import TableGateway

__all__ = [
    "BoardSnapshot",
    "ChessEngine",
    "ChessEngineFactory",
    "ChessOutcome",
    "Color",
    "Command",
    "Evaluator",
    "EvaluatorFactory",
    "EventSubscriber",
    "Finish",
    "GameBuilder",
    "GameResult",
    "GameRules",
    "GameSession",
    "GameSpec",
    "GameStatus",
    "Kibitzer",
    "KibitzerContext",
    "KibitzerFactory",
    "KibitzerGateway",
    "KibitzerSpec",
    "KibitzerView",
    "MoveCheck",
    "Participant",
    "ParticipantFactory",
    "ParticipantSpec",
    "Phase",
    "Scoresheet",
    "SeatContext",
    "SeatGateway",
    "Suggestion",
    "SuggestionRecord",
    "TableGateway",
    "TurnController",
    "TurnEnd",
]
