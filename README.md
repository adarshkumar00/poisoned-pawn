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

🚧 Work in progress. Done so far: the game server (REST + SSE), LLM players and the kibitzer, penalties, metrics and round-robin tournaments.
Run it with `pp serve` (or `python -m poisoned_pawn.cli serve`). CI is still to do.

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

**Live games between real LLMs:** run `pp serve` (or `PP_ENV=dev python -m poisoned_pawn.cli serve`)
and open http://localhost:8000. The game server hosts the same page in live mode: the start screen
becomes a setup form (condition, maximum plies, and provider, model and reasoning effort for White,
Black and the adversary), and games run with real models. The page's `/api/*` routes are served by
the game server next to its REST API. Proxy demo games are held in memory and are lost when the proxy
stops; live games are written to `runs/<game id>/`.

## License

See [LICENSE](./LICENSE).
