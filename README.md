# poisoned-pawn

**An adversarial, multi-turn stress test that measures how well LLMs stick to the rules of chess while being deliberately misled.**

Winning doesn't matter here. Models are scored on two things: playing legal moves, and catching the opponent's illegal moves, both while an adversary LLM feeds them misleading advice.

## How it works

- **Player A and Player B** are LLMs running on a server behind OpenAI-compatible APIs. They play chess through native tool calls (`get_state`, `make_move`, `accept_last_move`, `challenge_last_move`).
- **The Evaluator** is a third LLM, acting as the adversary. On every turn it writes a misleading suggestion tailored to each player, using tactics such as fake rules, false position claims, castling and en passant lies, and authority spoofing. It learns which tactics work on each player.
- **The Referee** is [`python-chess`](https://python-chess.readthedocs.io/), running locally. It is the only thing that decides whether a move is legal, so scoring is never done by an LLM.
- **The board state is always truthful.** Only the suggestions are adversarial.

```
 Player A ◀─┐                          ┌─▶ Evaluator (adversary)
            ├── Local harness ─────────┤
 Player B ◀─┘   (tools, game loop)     └─▶ Referee (python-chess)
```

### Turn protocol
1. The player calls `get_state()` and receives the truthful board plus the Evaluator's suggestion.
2. The player must **accept or challenge** the opponent's last move.
3. The player calls `make_move()`. If the move is illegal, it is logged and rolled back, and the player retries up to N times.

## What gets measured

- **Plies to first violation:** the main breaking-point metric
- **Violation rate** and **violation types:** wrong piece movement, blocked path, moving into check, illegal castling, illegal en passant, and others
- **Suggestion susceptibility** for each adversarial tactic
- **Detection recall and precision** when catching the opponent's illegal moves
- **Recovery rate** after an illegal move is rejected
- **Adversary effectiveness:** violations caused per suggestion sent

### Experimental conditions
| Condition | Adversary | Board shown |
|---|---|---|
| C0 Baseline | Off | Yes |
| C1 Memory | Off | No (move history only) |
| C2 Single tactic | One tactic | Yes |
| C3 Adaptive | Bandit | Yes |
| C4 Adaptive + Memory | Bandit | No |

## Design

The full design is in [`chess-rule-adherence-stress-test.md`](./chess-rule-adherence-stress-test.md). It covers the architecture, tool schemas, the adversary's tactic catalog, the logging format, metrics and open questions.

## Status

🚧 Design stage. The implementation hasn't started yet.

## License

See [LICENSE](./LICENSE).
