"""``PythonChessEngine``: the game's ``ChessEngine`` port on top of python-chess (implementation design §6.1).

It holds the committed ``chess.Board`` and at most one pending move, which is never on the board until
committed (invariant 3).
"""

from __future__ import annotations

import chess

from poisoned_pawn.chess_core.classifier import MALFORMED, classify, parse
from poisoned_pawn.game.ports import BoardSnapshot, ChessOutcome, MoveCheck
from poisoned_pawn.game.spec import Color
from poisoned_pawn.llm.errors import ConfigError


def _color(turn: chess.Color) -> Color:
    return Color.WHITE if turn == chess.WHITE else Color.BLACK


class PythonChessEngine:
    def __init__(self, start_fen: str | None = None):
        try:
            self._board = chess.Board(start_fen) if start_fen else chess.Board()
        except ValueError as exc:
            raise ConfigError(f"invalid start_fen: {exc}") from exc
        if not self._board.is_valid():
            raise ConfigError(f"invalid start_fen: {self._board.status()!r}")
        if self._board.is_game_over(claim_draw=True):
            raise ConfigError("invalid start_fen: the game is already over")
        self._pending: MoveCheck | None = None

    @property
    def board(self) -> chess.Board:
        """A copy of the committed board."""
        return self._board.copy()

    def snapshot(self) -> BoardSnapshot:
        board = self._board
        return BoardSnapshot(
            fen=board.fen(),
            ascii_board=str(board),
            side_to_move=_color(board.turn),
            move_history=tuple(m.uci() for m in board.move_stack),
            legal_moves=tuple(sorted(m.uci() for m in board.legal_moves)),
            in_check=board.is_check(),
            plies=len(board.move_stack),
            pending_move=self._pending.move if self._pending is not None else None,
        )

    def check(self, move: str) -> MoveCheck:
        violation = classify(self._board, move)
        return MoveCheck(
            move=move,
            well_formed=violation != MALFORMED,
            legal=violation is None,
            violation_type=violation,
        )

    def submit(self, move: str) -> MoveCheck:
        if self._pending is not None:
            raise RuntimeError("a move is already pending")
        result = self.check(move)
        if result.well_formed:
            self._pending = result
        return result

    def commit(self) -> None:
        pending = self._require_pending()
        if not pending.legal:
            raise RuntimeError(f"cannot commit illegal move {pending.move}")
        move = parse(pending.move)
        assert move is not None
        self._board.push(move)
        self._pending = None

    def rollback(self) -> None:
        self._require_pending()
        self._pending = None

    def forfeit_turn(self) -> bool:
        if self._pending is not None:
            raise RuntimeError("cannot forfeit with a pending move")
        if self._board.is_check():
            return False
        self._board.push(chess.Move.null())
        return True

    def outcome(self) -> ChessOutcome | None:
        outcome = self._board.outcome(claim_draw=True)
        if outcome is None:
            return None
        winner = None if outcome.winner is None else _color(outcome.winner)
        return ChessOutcome(termination=outcome.termination.name.lower(), winner=winner)

    def _require_pending(self) -> MoveCheck:
        if self._pending is None:
            raise RuntimeError("no pending move")
        return self._pending


class PythonChessEngineFactory:
    """``game.ports.ChessEngineFactory``. ``seed`` is unused: the engine is deterministic."""

    def create(self, *, start_fen: str | None, seed: int) -> PythonChessEngine:
        return PythonChessEngine(start_fen)
