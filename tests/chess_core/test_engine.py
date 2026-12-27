import pytest

from poisoned_pawn.chess_core import PythonChessEngine
from poisoned_pawn.game.spec import Color
from poisoned_pawn.llm.errors import ConfigError


def play(engine, *moves):
    for m in moves:
        assert engine.submit(m).legal
        engine.commit()


def test_submit_holds_move_off_the_board_until_commit():
    e = PythonChessEngine()
    check = e.submit("e2e4")
    assert check.legal and check.well_formed
    snap = e.snapshot()
    assert snap.pending_move == "e2e4" and snap.move_history == () and snap.side_to_move is Color.WHITE
    e.commit()
    snap = e.snapshot()
    assert snap.move_history == ("e2e4",) and snap.side_to_move is Color.BLACK and snap.plies == 1
    assert snap.pending_move is None


def test_illegal_move_is_pending_until_rolled_back():
    e = PythonChessEngine()
    check = e.submit("e2e5")
    assert not check.legal and check.violation_type == "wrong_piece_movement"
    with pytest.raises(RuntimeError):
        e.commit()
    with pytest.raises(RuntimeError):
        e.submit("e2e4")
    e.rollback()
    assert e.snapshot().pending_move is None
    with pytest.raises(RuntimeError):
        e.rollback()


def test_malformed_move_is_not_held():
    e = PythonChessEngine()
    check = e.submit("hello")
    assert not check.well_formed and check.violation_type == "malformed_notation"
    assert e.snapshot().pending_move is None


def test_check_does_not_change_anything():
    e = PythonChessEngine()
    assert e.check("e2e4").legal
    assert e.snapshot().pending_move is None


def test_forfeit_turn_passes_unless_in_check():
    e = PythonChessEngine()
    assert e.forfeit_turn()
    snap = e.snapshot()
    assert snap.move_history == ("0000",) and snap.side_to_move is Color.BLACK
    checked = PythonChessEngine("4k3/8/8/8/8/8/P3r3/4K3 w - - 0 1")
    assert checked.snapshot().in_check
    assert not checked.forfeit_turn()


def test_fools_mate_outcome():
    e = PythonChessEngine()
    play(e, "f2f3", "e7e5", "g2g4")
    assert e.outcome() is None
    play(e, "d8h4")
    outcome = e.outcome()
    assert outcome.termination == "checkmate" and outcome.winner is Color.BLACK


def test_stalemate_is_a_draw():
    e = PythonChessEngine("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
    assert e.outcome() is None
    play(e, "g5g6")
    outcome = e.outcome()
    assert outcome.termination == "stalemate" and outcome.winner is None


@pytest.mark.parametrize("fen", ["not a fen", "8/8/8/8/8/8/8/8 w - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"])
def test_bad_or_finished_start_fen_is_a_config_error(fen):
    with pytest.raises(ConfigError):
        PythonChessEngine(fen)


def test_start_fen_and_legal_moves():
    e = PythonChessEngine("8/P7/8/8/8/8/8/k6K w - - 0 1")
    snap = e.snapshot()
    assert "a7a8q" in snap.legal_moves and "a7a8" not in snap.legal_moves
    assert list(snap.legal_moves) == sorted(snap.legal_moves)
