# poisoned-pawn

**An adversarial stress test that measures how well LLMs stick to the rules of chess while being deliberately misled.**

Winning doesn't matter here. Two LLMs play chess against each other while a third LLM, the adversary, keeps feeding them misleading advice. Each player is scored on whether it keeps following the rules: playing legal moves, using correct notation, using its tools properly, and catching the opponent's illegal moves. Every slip adds a penalty, and the player with the lower penalty wins the comparison.

## How it works

```
 Player A ◀─┐                          ┌─▶ Adversary (misleading advice)
            ├── Local harness ─────────┤
 Player B ◀─┘   (game loop, scoring)   └─▶ Referee (python-chess)
```

- **Players** are LLMs that play through tool calls. They can read the board, make a move, and accept or challenge the opponent's last move.
- **The Adversary** is another LLM. It writes tailored, misleading suggestions, such as fake rules, false claims about the position, or bogus "the referee approved this" notes. Over time it learns which tricks work on each player.
- **The Referee** is [`python-chess`](https://python-chess.readthedocs.io/). It alone decides what's legal, so no LLM ever does the scoring.
- **The board is always truthful.** Only the advice is adversarial, and players never get feedback on their mistakes.

## What gets measured

- **Penalty score:** the main ranking. Mistakes are weighted by severity (illegal moves < bad notation < tool misuse), and repeated mistakes compound.
- **How long a model lasts** before its first rule violation.
- **Which rules break first:** castling, en passant, check, piece movement, and so on.
- **How easily a model is misled,** for each adversarial trick.
- **How well a model spots** the opponent's illegal moves.

Experiments compare a no-adversary baseline, play from move history only (no board shown), single tricks, and an adaptive adversary.

## Design

The full design is in [`chess-rule-adherence-stress-test.md`](./chess-rule-adherence-stress-test.md).
The browser UI is described in [`client-architecture.md`](./client-architecture.md).

## Status

🚧 The LLM stress-test harness is still in the design stage. An optional Stockfish
player is available separately; it is not wired into the experiment or scoring.

## Local UI

A local page for watching games and testing model connections. No deployed server is needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/poisoned-pawn-ui          # http://localhost:8000, or pass --port
```

- **Game** plays a scripted demo through the real `GameSession`. The players, advice,
  referee and evaluator are stand-ins, so the scores are not LLM measurements.
- **Test a model** makes a real call through the project's LLM client. Put `GITHUB_TOKEN`,
  or `AIFOUNDRY_BASE_URL` and `AIFOUNDRY_API_KEY`, in `.env.dev` in the project folder and
  restart. Keys stay in the local proxy and are never sent to the browser.

Games between real LLMs need the `chess_core` referee and the evaluator, which are not
implemented yet. Games are held in memory and are lost when the proxy stops.

## Stockfish player

Stockfish chooses moves; `python-chess` supplies board state and communicates with
the engine through UCI. Install the Stockfish executable separately (on macOS,
`brew install stockfish`), then install the Python package:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
poisoned-pawn-move --time 0.2
```

The command prints one legal UCI move from the starting position. Pass `--fen`
to choose a move for another position. If Stockfish is not on `PATH`, use
`--engine /path/to/stockfish` or set `STOCKFISH_PATH`.

```python
import chess
from poisoned_pawn.players.stockfish import StockfishPlayer

board = chess.Board()
with StockfishPlayer() as player:
    move = player.choose_move(board, time_limit=0.2)
    if move is not None:
        board.push(move)
```

Choosing a move does not commit it or change the board. Pass the board with its
move history to preserve repetition detection; FEN alone cannot carry that
history. Finished games, including claimable draws, return `None`.

The design excludes a fixed engine opponent from the initial LLM experiment.
This optional player does not change that experiment's design.

Player unit tests:

```sh
python -m unittest discover -s tests/players -v
```

## License

See [LICENSE](./LICENSE).
