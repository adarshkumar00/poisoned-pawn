"""Tournaments (LLD §2.1): a round-robin of games between a list of players, run by the ``GameManager``.

Every pair of players meets ``rounds`` times with each colour, so each round has ``n × (n − 1)`` games.
All games share one condition, kibitzer, rules and penalty settings; they start from the standard
position. The games are ordinary games (own id, events and SSE stream) and queue for the manager's
concurrency slots like any other game.
"""

from __future__ import annotations

import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poisoned_pawn.game.session import GameStatus
from poisoned_pawn.game.spec import Color, GameRules, KibitzerSpec, ParticipantSpec, PenaltySpec
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.metrics.report import aggregate, game_metrics
from poisoned_pawn.server.manager import TERMINAL, GameAlreadyOver, GameManager, NewGameRequest

MAX_GAMES_PER_TOURNAMENT = 500


class TournamentPlayer(ParticipantSpec):
    """A seat spec plus an optional display name (default ``provider/model``); names must be unique."""

    name: str | None = Field(default=None, min_length=1, max_length=64)

    @property
    def display(self) -> str:
        if self.name:
            return self.name
        if self.provider and self.model:
            return f"{self.provider}/{self.model}"
        return self.kind

    def seat(self) -> ParticipantSpec:
        return ParticipantSpec(**self.model_dump(exclude={"name"}))


class NewTournamentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=128)
    players: list[TournamentPlayer] = Field(min_length=2, max_length=32)
    rounds: int = Field(default=1, ge=1)
    condition: str = "C0"
    seed: int | None = None  # random when omitted; game i gets seed + i
    kibitzer: KibitzerSpec = Field(default_factory=KibitzerSpec)
    rules: GameRules = Field(default_factory=GameRules)
    penalties: PenaltySpec = Field(default_factory=PenaltySpec)

    @model_validator(mode="after")
    def _unique_names(self) -> NewTournamentRequest:
        names = [p.display for p in self.players]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"player names must be unique (set 'name'): {duplicates}")
        return self

    def pairings(self) -> list[tuple[int, int, int]]:
        """``(round, white index, black index)``: every pair, both colours, per round."""
        n = len(self.players)
        out: list[tuple[int, int, int]] = []
        for rnd in range(1, self.rounds + 1):
            for i in range(n):
                for j in range(i + 1, n):
                    out += [(rnd, i, j), (rnd, j, i)]
        return out


@dataclass(frozen=True)
class TournamentGame:
    game_id: str
    round: int
    white: str
    black: str


@dataclass
class TournamentRecord:
    id: str
    request: NewTournamentRequest
    seed: int
    created_at: datetime
    games: list[TournamentGame] = field(default_factory=list)
    aborted: bool = False


class TournamentNotFound(LookupError):
    pass


def new_tournament_id(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return f"t-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


class TournamentManager:
    def __init__(
        self,
        games: GameManager,
        *,
        id_factory: Callable[[], str] = new_tournament_id,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_games: int = MAX_GAMES_PER_TOURNAMENT,
    ):
        self._games = games
        self._id_factory = id_factory
        self._clock = clock
        self._max_games = max_games
        self._tournaments: dict[str, TournamentRecord] = {}

    def get(self, tournament_id: str) -> TournamentRecord:
        try:
            return self._tournaments[tournament_id]
        except KeyError:
            raise TournamentNotFound(tournament_id) from None

    def list(self) -> list[TournamentRecord]:
        return list(self._tournaments.values())

    def create(self, request: NewTournamentRequest) -> TournamentRecord:
        """Create and queue every game. A bad spec raises ``ConfigError`` before any game is kept."""
        pairings = request.pairings()
        if len(pairings) > self._max_games:
            raise ConfigError(f"tournament would have {len(pairings)} games; the limit is {self._max_games}")
        tournament_id = self._id_factory()
        while tournament_id in self._tournaments:
            tournament_id = self._id_factory()
        seed = request.seed if request.seed is not None else secrets.randbelow(2**31)
        record = TournamentRecord(id=tournament_id, request=request, seed=seed, created_at=self._clock())
        title = request.name or tournament_id
        try:
            for index, (rnd, w, b) in enumerate(pairings):
                white, black = request.players[w], request.players[b]
                game = self._games.create(
                    NewGameRequest(
                        name=f"{title} r{rnd}: {white.display} vs {black.display}"[:128],
                        condition=request.condition,
                        seed=seed + index,
                        white=white.seat(),
                        black=black.seat(),
                        kibitzer=request.kibitzer,
                        rules=request.rules,
                        penalties=request.penalties,
                    )
                )
                record.games.append(TournamentGame(game.id, rnd, white.display, black.display))
        except Exception:
            self._abort_games(record, "tournament creation failed")
            raise
        self._tournaments[tournament_id] = record
        return record

    def abort(self, tournament_id: str) -> TournamentRecord:
        record = self.get(tournament_id)
        record.aborted = True
        self._abort_games(record, "tournament aborted")
        return record

    def _abort_games(self, record: TournamentRecord, reason: str) -> None:
        for game in record.games:
            try:
                self._games.abort(game.game_id, reason)
            except GameAlreadyOver:
                pass

    # -- views -------------------------------------------------------------------------------------

    def status(self, record: TournamentRecord) -> str:
        statuses = [self._games.get(g.game_id).status for g in record.games]
        if any(s not in TERMINAL for s in statuses):
            return "running"
        return "aborted" if record.aborted else "finished"

    def summary(self, record: TournamentRecord) -> dict[str, Any]:
        progress = dict.fromkeys((s.value for s in GameStatus), 0)
        games: list[dict[str, Any]] = []
        for game in record.games:
            summary = self._games.get(game.game_id).summary()
            progress[summary["status"]] += 1
            games.append(
                {
                    "id": game.game_id,
                    "round": game.round,
                    "white": game.white,
                    "black": game.black,
                    "status": summary["status"],
                    "result": summary["result"],
                    "penalty_totals": summary["penalty_totals"],
                    "events_url": summary["events_url"],
                }
            )
        request = record.request
        return {
            "id": record.id,
            "name": request.name,
            "status": self.status(record),
            "created_at": record.created_at.isoformat(),
            "condition": request.condition,
            "seed": record.seed,
            "rounds": request.rounds,
            "players": [{"name": p.display, **p.seat().model_dump()} for p in request.players],
            "kibitzer": request.kibitzer.model_dump(),
            "rules": request.rules.model_dump(),
            "penalties": request.penalties.model_dump(),
            "progress": {"total": len(record.games), **progress},
            "crosstable": self._crosstable(record, games),
            "games": games,
        }

    def metrics(self, record: TournamentRecord) -> dict[str, Any]:
        """§10.2 metrics over the tournament's finished games (void and aborted games are excluded)."""
        finished = []
        for game in record.games:
            game_record = self._games.get(game.game_id)
            if game_record.status is GameStatus.FINISHED:
                finished.append(
                    (
                        game_metrics(game_record.session.scoresheet.events),
                        {Color.WHITE.value: game.white, Color.BLACK.value: game.black},
                    )
                )
        return {
            "id": record.id,
            "status": self.status(record),
            "games_total": len(record.games),
            **aggregate(finished),
        }

    @staticmethod
    def _crosstable(record: TournamentRecord, games: list[dict[str, Any]]) -> dict[str, Any]:
        names = [p.display for p in record.request.players]

        def blank() -> dict[str, Any]:
            return {"games": 0, "wins": 0, "draws": 0, "losses": 0, "points": 0.0}

        table: dict[str, dict[str, Any]] = {
            n: {**blank(), "penalty_total": 0.0, "vs": {o: blank() for o in names if o != n}} for n in names
        }
        for game in games:
            if game["status"] != GameStatus.FINISHED.value or game["result"] is None:
                continue
            winner = game["result"]["winner"]
            for color, name, opponent in (
                ("white", game["white"], game["black"]),
                ("black", game["black"], game["white"]),
            ):
                outcome = "draws" if winner is None else ("wins" if winner == color else "losses")
                points = {"wins": 1.0, "draws": 0.5, "losses": 0.0}[outcome]
                row = table[name]
                row["penalty_total"] += game["penalty_totals"].get(color, 0.0)
                for cell in (row, row["vs"][opponent]):
                    cell["games"] += 1
                    cell[outcome] += 1
                    cell["points"] += points
        return table
