import unittest
from unittest.mock import patch

import chess
import chess.engine

from poisoned_pawn.players.stockfish import StockfishPlayer


class StockfishPlayerTests(unittest.TestCase):
    def setUp(self):
        which = patch(
            "poisoned_pawn.players.stockfish.shutil.which",
            return_value="/test/stockfish",
        )
        popen = patch("poisoned_pawn.players.stockfish.chess.engine.SimpleEngine.popen_uci")
        which.start()
        self.addCleanup(which.stop)
        self.engine = popen.start().return_value
        self.addCleanup(popen.stop)

    def test_preserves_board_and_supplies_move_history(self):
        board = chess.Board()
        board.push_uci("e2e4")
        original_fen = board.fen()
        original_history = list(board.move_stack)
        self.engine.play.return_value = chess.engine.PlayResult(
            chess.Move.from_uci("e7e5"), None
        )

        with StockfishPlayer() as player:
            move = player.choose_move(board, 0.1)

        self.assertEqual(move.uci(), "e7e5")
        supplied_board, limit = self.engine.play.call_args.args
        self.assertEqual(supplied_board.move_stack, original_history)
        self.assertEqual(limit.time, 0.1)
        self.assertEqual(board.fen(), original_fen)
        self.assertEqual(board.move_stack, original_history)
        self.engine.quit.assert_called_once()

    def test_finished_games_do_not_search(self):
        mate = chess.Board()
        for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
            mate.push_uci(move)
        stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        repetition = chess.Board()
        for move in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
            repetition.push_uci(move)

        with StockfishPlayer() as player:
            for board in (mate, stalemate, repetition):
                with self.subTest(fen=board.fen()):
                    self.assertIsNone(player.choose_move(board))
        self.engine.play.assert_not_called()

    def test_invalid_inputs_do_not_search(self):
        with StockfishPlayer() as player:
            for time_limit in (0, -1, float("nan"), float("inf")):
                with self.subTest(time_limit=time_limit):
                    with self.assertRaises(ValueError):
                        player.choose_move(chess.Board(), time_limit)
            with self.assertRaises(ValueError):
                player.choose_move(chess.Board(None))
        self.engine.play.assert_not_called()

    def test_bad_engine_response_fails_and_closes_process(self):
        self.engine.play.return_value = chess.engine.PlayResult(
            chess.Move.from_uci("e2e5"), None
        )
        with self.assertRaises(chess.engine.EngineError):
            with StockfishPlayer() as player:
                player.choose_move(chess.Board())
        self.engine.quit.assert_called_once()

    def test_missing_executable_has_setup_guidance(self):
        with patch("poisoned_pawn.players.stockfish.shutil.which", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "STOCKFISH_PATH"):
                StockfishPlayer()
