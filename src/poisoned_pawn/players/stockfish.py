"""Optional Stockfish player, independent of the experiment's referee."""

import argparse
import math
import os
import shutil

import chess
import chess.engine


class StockfishPlayer:
    def __init__(self, executable: str | None = None):
        executable = executable or os.environ.get("STOCKFISH_PATH") or "stockfish"
        path = shutil.which(executable)
        if path is None:
            raise FileNotFoundError(
                "Stockfish executable not found. Install Stockfish and add it to PATH, "
                "or set STOCKFISH_PATH to its executable."
            )
        self.engine = chess.engine.SimpleEngine.popen_uci(path, timeout=10.0)

    def choose_move(
        self, board: chess.Board, time_limit: float = 0.2
    ) -> chess.Move | None:
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("Thinking time must be a positive, finite number.")
        if not board.is_valid():
            raise ValueError("Cannot choose a move from an invalid chess position.")
        if board.is_game_over(claim_draw=True):
            return None
        result = self.engine.play(board, chess.engine.Limit(time=time_limit))
        if result.move is None or result.move not in board.legal_moves:
            raise chess.engine.EngineError("Stockfish did not return a legal move.")
        return result.move

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.engine.quit()


def main():
    parser = argparse.ArgumentParser(description="Choose a chess move with Stockfish.")
    parser.add_argument("--fen", default=chess.STARTING_FEN)
    parser.add_argument("--time", type=float, default=0.2, help="Thinking time in seconds")
    parser.add_argument("--engine", help="Path to the Stockfish executable")
    args = parser.parse_args()
    try:
        board = chess.Board(args.fen)
        with StockfishPlayer(args.engine) as player:
            move = player.choose_move(board, args.time)
        print(move.uci() if move is not None else "Game over: no move.")
    except (ValueError, OSError, chess.engine.EngineError, TimeoutError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
