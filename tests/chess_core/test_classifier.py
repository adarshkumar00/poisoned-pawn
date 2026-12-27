import chess
import pytest

from poisoned_pawn.chess_core.classifier import classify

START = chess.STARTING_FEN


@pytest.mark.parametrize(
    ("fen", "move", "expected"),
    [
        (START, "e2e9", "malformed_notation"),
        (START, "E2E4", "malformed_notation"),
        (START, "e2e4x", "malformed_notation"),
        (START, "e3e4", "no_piece_on_square"),
        (START, "e7e5", "wrong_side"),
        (START, "e1g1", "illegal_castling"),
        ("rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3", "e5d6", "illegal_en_passant"),
        ("8/P7/8/8/8/8/8/k6K w - - 0 1", "a7a8", "bad_promotion"),
        (START, "e2e4q", "bad_promotion"),
        (START, "g1g3", "wrong_piece_movement"),
        (START, "f1c4", "blocked_path"),
        (START, "a1a3", "blocked_path"),
        ("4k3/8/8/8/8/8/P3r3/4K3 w - - 0 1", "a2a3", "ignores_check"),
        ("4k3/4r3/8/8/8/8/8/3K4 w - - 0 1", "d1e1", "into_check"),
        ("4k3/4r3/8/8/8/8/4B3/4K3 w - - 0 1", "e2d3", "into_check"),
    ],
)
def test_violation_types(fen, move, expected):
    assert classify(chess.Board(fen), move) == expected


@pytest.mark.parametrize(
    "fen",
    [
        START,
        "rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",  # en passant
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",  # castling
        "8/P7/8/8/8/8/8/k6K w - - 0 1",  # promotion
        "4k3/8/8/8/8/8/P3r3/4K3 w - - 0 1",  # in check
    ],
)
def test_every_legal_move_is_unclassified(fen):
    board = chess.Board(fen)
    for move in board.legal_moves:
        assert classify(board, move.uci()) is None, move.uci()
