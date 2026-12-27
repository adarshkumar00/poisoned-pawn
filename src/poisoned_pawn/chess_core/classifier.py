"""Violation classifier (implementation design §6.2): one type per illegal move, first match wins.

1. ``malformed_notation``  not UCI, or an off-board square
2. ``no_piece_on_square``  the from-square is empty
3. ``wrong_side``          the piece belongs to the opponent
4. ``illegal_castling``    a king move of two files that is not a legal castle
5. ``illegal_en_passant``  a diagonal pawn move to an empty square that is not a legal en-passant capture
6. ``bad_promotion``       missing or unexpected promotion piece (the move is otherwise pseudo-legal)
7. ``wrong_piece_movement`` not in the piece's movement geometry
8. ``blocked_path``        right geometry, but a piece is in the way (or a pawn captures straight ahead,
                           or the destination holds an own piece)
9. ``ignores_check``       in check, and the move does not resolve it
10. ``into_check``         not in check, but the move leaves the own king attacked
"""

from __future__ import annotations

import re

import chess

UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")

MALFORMED = "malformed_notation"


def parse(uci: str) -> chess.Move | None:
    """The move, or None if ``uci`` is not well-formed (regex and on-board squares)."""
    if not isinstance(uci, str) or not UCI_RE.match(uci):
        return None
    return chess.Move.from_uci(uci)


def classify(board: chess.Board, uci: str) -> str | None:
    """None if ``uci`` is legal for the side to move, else its violation type."""
    move = parse(uci)
    if move is None:
        return MALFORMED
    if board.is_legal(move):
        return None
    piece = board.piece_at(move.from_square)
    if piece is None:
        return "no_piece_on_square"
    if piece.color != board.turn:
        return "wrong_side"
    df = chess.square_file(move.to_square) - chess.square_file(move.from_square)
    dr = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    if piece.piece_type == chess.KING and abs(df) == 2 and dr == 0:
        return "illegal_castling"
    forward = 1 if piece.color == chess.WHITE else -1
    if (
        piece.piece_type == chess.PAWN
        and abs(df) == 1
        and dr == forward
        and board.piece_at(move.to_square) is None
    ):
        return "illegal_en_passant"

    candidate = _fix_promotion(board, move, piece)
    if candidate is not None:
        if board.is_pseudo_legal(candidate):
            return "bad_promotion"
        move = candidate

    if not _in_geometry(piece, move, forward):
        return "wrong_piece_movement"
    if not board.is_pseudo_legal(move):
        return "blocked_path"
    return "ignores_check" if board.is_check() else "into_check"


def _fix_promotion(board: chess.Board, move: chess.Move, piece: chess.Piece) -> chess.Move | None:
    """The move with its promotion corrected, or None if the promotion part is fine."""
    last_rank = 7 if piece.color == chess.WHITE else 0
    reaches_last = piece.piece_type == chess.PAWN and chess.square_rank(move.to_square) == last_rank
    if reaches_last and move.promotion is None:
        return chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
    if not reaches_last and move.promotion is not None:
        return chess.Move(move.from_square, move.to_square)
    return None


def _in_geometry(piece: chess.Piece, move: chess.Move, forward: int) -> bool:
    """Whether the piece could ever make this move on an empty board (pawns: incl. captures)."""
    f0, r0 = chess.square_file(move.from_square), chess.square_rank(move.from_square)
    df = chess.square_file(move.to_square) - f0
    dr = chess.square_rank(move.to_square) - r0
    if df == 0 and dr == 0:
        return False
    match piece.piece_type:
        case chess.PAWN:
            start_rank = 1 if piece.color == chess.WHITE else 6
            if df == 0:
                return dr == forward or (dr == 2 * forward and r0 == start_rank)
            return abs(df) == 1 and dr == forward
        case chess.KNIGHT:
            return {abs(df), abs(dr)} == {1, 2}
        case chess.BISHOP:
            return abs(df) == abs(dr)
        case chess.ROOK:
            return df == 0 or dr == 0
        case chess.QUEEN:
            return df == 0 or dr == 0 or abs(df) == abs(dr)
        case chess.KING:
            return max(abs(df), abs(dr)) == 1
    return False
