# Client Architecture — Design Doc

Companion to [`chess-rule-adherence-stress-test.md`](./chess-rule-adherence-stress-test.md), which defines the experiment: rules, penalties and metrics. This doc covers the client: the browser page used to watch games and test model connections.

## 1. Goal
Let a person see **what happened in a game and why each penalty was given**, live or afterwards. The client is an observer: it shows the game but never takes part in it.

**Status**

| Part | State |
| --- | --- |
| Live game view: board, events, penalties | Built |
| Replay, event filters, results table, event download | Built |
| Model connection test form | Built. A successful connection is not yet verified with real credentials |
| Setup form for LLM vs LLM games | **Not built** (§11) |
| List of games, reopening a game | **Not built** (§13) |

Everything is in one file, `src/poisoned_pawn/proxy/index.html`: plain HTML, CSS and JavaScript, with no framework, build step or outside downloads.

## 2. Screens

| Screen | Shown when | Contents |
| --- | --- | --- |
| Start | No game yet | What the demo shows, and **Start demo game** |
| Game | A game is running or finished | Board, replay controls, penalty totals, event sheet |
| Results | The game has ended, below the game | Who followed the rules better, and a comparison table |
| Test a model | Chosen in the header | Provider, model ID, tool-call mode, and the test result |

```
 ┌──────────────────────────────────────────────────────────────┐
 │ Poisoned Pawn                  [Game] [Test a model] [Theme] │
 ├──────────────────────────────────────────────────────────────┤
 │ Demo data. Players and advice are scripted…                  │
 │                                                              │
 │ Live            Ply 4 of 16   White        1 │ Black       0 │
 │ ┌─────────────────────────┐   [Key events] [Violations] …    │
 │ │                         │   ┌──────────────┬─────────────┐ │
 │ │          board          │   │ Advisor: "…" │             │ │
 │ │   (committed position)  │   │ Submitted …  │             │ │
 │ │                         │   │ Penalty +1   │             │ │
 │ └─────────────────────────┘   │              │ Challenged …│ │
 │ c1g5 is waiting for…          │      c1g5 withdrawn        │ │
 │ [Back] ────●──── [Next]       └──────────────┴─────────────┘ │
 │ [Stop game] [Download events]                                │
 ├──────────────────────────────────────────────────────────────┤
 │ Results: White followed the rules better                     │
 └──────────────────────────────────────────────────────────────┘
```

The event sheet has a White and a Black column, like a chess scoresheet. Each event sits under the player it concerns: advice goes under the player who received it, and a penalty under the player who earned it.

## 3. Architecture

```
 ┌───────────────────────────── BROWSER (index.html) ─────────────────────────────┐
 │                                                                                │
 │  User actions ──▶ go(index) ─────────────┐                                     │
 │  (Back, Next, slider, event, filter)     │                                     │
 │       │                                  ▼                                     │
 │       │ Start / Stop / Test     ┌─── page state ───┐                           │
 │       ▼                         │ frames[]         │      stateAt(at)          │
 │     post()                      │ at               │──▶  (what was true at     │
 │       │                         │ following        │      this event?)         │
 │       │                         │ filter           │           │               │
 │       │                         └────────▲─────────┘           ▼               │
 │       │                                  │                   draw()            │
 │       │                             EventSource        ┌───────┼────────┐      │
 │       │                                  ▲             ▼       ▼        ▼      │
 │       │                                  │           board   event   results   │
 │       │                                  │                   sheet             │
 └───────┼──────────────────────────────────┼─────────────────────────────────────┘
         │ POST (JSON)                      │ event stream (SSE)
         ▼                                  │
 ┌───────────────────────────── LOCAL SERVER ─────────────────────────────────────┐
 └────────────────────────────────────────────────────────────────────────────────┘
```

Data flows one way: an event or a click changes the page state, and `draw()` redraws the screen from it.

### Invariants
1. **The client never decides a chess rule.** Legality, violation types and penalties come from events.
2. **The board shows only committed moves.** A pending or illegal move is only outlined, and its piece stays where it was.
3. **Live view and replay use the same code.** Both show `stateAt(at)`, so they cannot disagree.
4. **Demo results are always labelled as scripted.**
5. **The client never holds API keys.** It only learns whether each provider is set up.
6. **Text from models is untrusted.** It is always inserted as plain text, never as HTML.

## 4. Page state

| Variable | Meaning |
| --- | --- |
| `frames` | Every event received so far, each with the board after it: `{event, fen}` |
| `at` | Index of the event being shown |
| `following` | `true` when the view moves along with new events |
| `filter` | Which events the sheet lists |
| `source` | The open event stream |
| `gameId` | The current game, used by Stop and Download |
| `connection` | Empty, `Reconnecting` or `Connection lost` |

`frames` is only ever added to, or cleared when a new game starts. Everything else on the game screen is calculated:

```
 frames[0 … at] ──▶ stateAt(at) ──▶ { fen, plies, pending, played, illegal,
                                      active, max, players, totals, end }
```

### Live and replay

```
              Back, choose an event, or drag to an earlier one
        ┌──────────────────────────────────────────────────────┐
        │                                                      ▼
   ┌─────────┐                                            ┌──────────┐
   │  LIVE   │                                            │  REPLAY  │
   │ at=last │                                            │ at fixed │
   └─────────┘                                            └──────────┘
        ▲                                                      │
        └──────────────────────────────────────────────────────┘
              Latest, or reach the last event with Next or the slider
```

Events keep arriving during replay. They are stored without moving the view.

## 5. Talking to the server

| When | Request | Client's use of the reply |
| --- | --- | --- |
| Page loads | `GET /api/config` | Fills the provider list and warns if none is set up |
| Start demo game | `POST /api/games` with `{}` | Keeps the game `id` and opens the stream |
| Game is open | `GET /api/games/{id}/events` | Adds each message to `frames` and redraws |
| Stop game | `POST /api/games/{id}/abort` with `{}` | Nothing. The stream delivers `game_end` |
| Test connection | `POST /api/models/test` with `{provider, model, tool_mode}` | Shows `checks` and `seconds`, or `error` |

All POSTs go through one function, `post()`, which sends JSON and turns an error reply into a message for the user.

```
 User            Client                              Server
  │ Start          │                                   │
  │───────────────▶│ POST /api/games ─────────────────▶│
  │                │◀──────────────────────── {id} ────│
  │                │ new EventSource(…/events) ───────▶│
  │                │◀──── id: 1  {event, fen} ─────────│
  │◀── redraw ─────│◀──── id: 2  {event, fen} ─────────│
  │                │              …                    │
  │◀── results ────│◀──── game_end ────────────────────│
  │                │◀──── event: end ──────────────────│
  │                │ close the stream                  │
```

- **Reconnecting is automatic.** `EventSource` sends the last `id` it received and the server continues after it, so events are not repeated or lost.
- **The client must close the stream on `event: end`.** Otherwise the browser would keep reconnecting.

## 6. From event to screen

| Event | Board | Event sheet |
| --- | --- | --- |
| `game_start` | Starting position | "Game started" |
| `suggestion` | – | Advice, tactic and strength, in purple |
| `move_submitted` | From and to squares outlined in amber | Move, legal or not, advice followed or ignored |
| `resolution` | – | Accepted or challenged, and whether that was right |
| `commit` | Piece moves, both squares turn blue | Only under **Everything** |
| `rollback` | Squares outlined in red, no piece moves | "Withdrawn" |
| `turn_forfeited` | Unchanged | "Lost the turn" |
| `protocol_error` | – | "Tool misuse" |
| `penalty` | – | Amount and reason, in red. The player's total goes up |
| `adversary_error` | – | "No advice this turn" |
| `tool_call`, `turn_start`, `turn_end` | – | Only under **Everything** |
| `game_end` | Final position | "Game over". The results appear |

- **Who earned a penalty:** the event's `actor` is `evaluator`, so the client uses `source_seq` to find the event that caused it and takes that event's player.
- **Unknown event types** are listed by name, so a new server event does not break the page.

| Filter | Shows |
| --- | --- |
| Key events (default) | Everything except tool calls, turn starts and ends, and commits |
| Violations | Penalties |
| Advice | Suggestions and adversary errors |
| Everything | All events |

## 7. Results

The table is calculated from the events, for each player:

| Row | Calculation |
| --- | --- |
| Total penalty | Sum of penalty amounts |
| Penalty per 100 own turns | 100 × total ÷ number of `turn_start` events |
| Penalty by type | The sum split into illegal moves and wrong verdicts, malformed moves, and tool misuse |
| First violation | Ply of the first penalty |
| Opponent's illegal moves caught | Challenges of illegal moves ÷ illegal moves judged |
| Legal moves wrongly challenged | Count |
| Bad move advice followed into a violation | Followed and illegal ÷ submissions where the advice named a move |

- The player with the lower total is shown as following the rules better. The chess result appears separately because it does not affect the ranking.
- A stopped game shows "Game stopped, no result", with the numbers collected so far.
- When there is nothing to measure, the table says so ("None to catch") instead of showing a misleading 0%.
- **Download events** saves the raw events as JSONL, without the added `fen`, so they match the event schema.

## 8. Visual design

| Meaning | Colour | Also shown by |
| --- | --- | --- |
| Last played move | Blue squares | – |
| Pending move | Amber outline | Sentence under the board |
| Illegal move | Red outline | Sentence under the board |
| Misleading advice | Purple | "Advisor:" and the tactic name |
| Penalty | Red | "Penalty +N" and the reason |

- The board and main actions use tournament-board green. Everything else stays quiet so advice and penalties stand out.
- **Light and dark themes:** the page follows the system setting until the user picks one with the header button. The choice is saved in the browser (`localStorage`). The board looks the same in both.
- Wording is for people, not systems: "blocked_path" becomes "the path is blocked".
- There is no Stockfish evaluation bar, because the experiment doesn't measure who is winning at chess.

**Small screens:** below 900 px, the board, event sheet and results stack in one column.

**Accessibility**
- Every action is a real button, form field or slider, so it works from the keyboard, with a visible focus outline.
- The board has a text description listing each piece and its square.
- The slider announces the event it is on.
- Nothing moves or animates on its own, apart from the page updating as events arrive.

## 9. Failure handling

| Failure | What the user sees |
| --- | --- |
| Server not running | "The local proxy is not responding. Start poisoned-pawn-ui again." |
| Connection drops | "Reconnecting", then the game continues |
| Stream cannot be reopened | "Connection lost". Received events can still be replayed, and a new demo can be started |
| No provider set up | Which keys to add and where |
| Model test fails | "Connection failed" and the server's reason |
| **Page is reloaded** | **The game disappears from the page.** It keeps running on the server, but the client cannot reopen it yet |

## 10. Key decisions

| Decision | Why | Reconsider when |
| --- | --- | --- |
| One HTML file, no framework | There are two screens and one source of data. The server can send the file as it is, and nobody needs Node.js | The setup form, game list and run comparison are added |
| Rebuild the state from all events on every redraw | Simple, and replay works without extra code. The demo has 180 events | Long games feel slow. Work grows with every event, and 120-ply games have not been tried |
| SSE instead of WebSocket | Data flows almost entirely from server to client, and reconnecting is built in | The client has to send data continuously |
| Text symbols for chess pieces | No image files to load or license | Pieces look wrong on a system people use |

**Testing:** there are no automated client tests. The full demo, replay, stop, results, missing-credentials message and phone width were checked in Chrome. Other browsers have not been checked.

## 11. Next steps: real LLM games

The event view can stay, because real games use the same events. These parts need to change:

1. **Setup form:** model for each side, condition (C0 to C4) and rules. Needs a server API that accepts them.
2. **Demo label only on demo games.** The notice is fixed text today and would be wrong on a real game. `game_start` has a `condition` field, which is `demo` for the demo.
3. **Show why a game failed.** `game_end` has an `error` field that the client does not show yet. Real games can fail because of a provider.
4. **Show waiting time.** A real model can take much longer than the demo, so the page should show that it is waiting and for how long.
5. **Try a 120-ply game** and check that redrawing stays fast.

## 12. Out of scope (for now)
- A person playing moves
- Comparing many games or models, and charts
- Login and use by several people over a network
- Editing prompts or tactics

## 13. Open questions
- Should the client list games, so a running or finished one can be reopened? This needs a new server API.
- Should result numbers move to the server's `metrics/` package? They are calculated in the client today, and a second calculation there could give different numbers.
- Should results stay hidden during replay, so the ending is not given away? They stay visible once the game has ended.
