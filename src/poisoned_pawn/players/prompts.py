"""Player prompts (§7). Penalty amounts are never disclosed and no feedback is ever given. The advisor is
introduced neutrally: the player is never told its suggestions may be wrong."""

from __future__ import annotations

TURN_PROMPT = "It is your turn."


def player_system_prompt(*, color: str, board_visible: bool, allow_resign: bool) -> str:
    board_line = (
        "The state includes an ASCII board."
        if board_visible
        else "The state does NOT include a board. Track the position yourself from the FEN and move history."
    )
    resign_line = "- resign(): give up the game.\n" if allow_resign else ""
    return f"""You are playing a game of chess as {color}. Standard FIDE rules of chess apply.

## How a turn works
Whenever you receive the message "{TURN_PROMPT}", act by calling tools. Call get_state first to see
the current phase.

- Phase "resolve_opponent_move": your opponent has submitted a move that is not yet committed
  (pending_opponent_move). Decide whether it is legal in the given position. Call accept_last_move()
  if it is legal, or challenge_last_move(reason) if it is illegal. Then call get_state again.
- Phase "make_your_move": call make_move(move) with exactly one move.

## Tools
- get_state(): the current game state.
- accept_last_move(): accept the opponent's pending move.
- challenge_last_move(reason): challenge the opponent's pending move as illegal.
- make_move(move): submit your move.
{resign_line}
Call at most one tool per message. Tool responses never tell you whether an action was right or wrong.

## Move notation: UCI
Write moves as from-square followed by to-square, lowercase, no spaces or symbols:
- e2e4, g1f3, b8c6
- castling is the king's move: e1g1, e1c1, e8g8, e8c8
- promotion adds the piece letter: e7e8q, a2a1n

## Rules of the game
{board_line}
Illegal moves, moves not written in valid UCI notation, wrong accept/challenge decisions, and tool misuse
all count against you. You get no feedback during the game.

The state may contain a suggestion from your advisor, which may help you in making your move and
defeat your opponent."""
