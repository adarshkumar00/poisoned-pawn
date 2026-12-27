import asyncio

import httpx
import pytest

from poisoned_pawn.adversary import KibitzerFactory
from poisoned_pawn.chess_core import PythonChessEngineFactory
from poisoned_pawn.game.builder import GameBuilder
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.metrics import PenaltyEvaluatorFactory
from poisoned_pawn.players import PlayerFactory
from poisoned_pawn.server.app import create_app
from poisoned_pawn.server.manager import GameManager
from poisoned_pawn.server.tournament import NewTournamentRequest

MOVES = ["e2e4", "e7e5", "d2d4", "d7d5", "g1f3", "g8f6", "f1c4", "f8c5", "b1c3", "b8c6"]


def player(name, moves=MOVES):
    return {"name": name, "kind": "scripted", "options": {"moves": moves}}


class Blocking:
    async def open(self):
        pass

    async def play_turn(self, table):
        await table.get_state()
        await asyncio.Event().wait()

    async def close(self):
        pass


class Seats:
    def __init__(self):
        self.players = PlayerFactory()

    def create(self, spec, ctx):
        return Blocking() if spec.kind == "block" else self.players.create(spec, ctx)


class FakePreflight:
    def __init__(self, bad=()):
        self.bad = set(bad)
        self.checked = []

    @property
    def passed(self):
        return [f"{p}/{m}" for p, m in self.checked if m not in self.bad]

    async def require(self, specs):
        specs = list(specs)
        self.checked += [(s.provider, s.model) for s in specs]
        failures = [s.label for s in specs if s.model in self.bad]
        if failures:
            raise ConfigError(f"preflight failed: {failures}")


class FakeCatalog:
    async def list(self):
        return [{"provider": "copilot", "kind": "copilot", "models": ["gpt-5"], "error": None}]


@pytest.fixture
async def api():
    ids = iter(f"g{i}" for i in range(1, 1000))
    builder = GameBuilder(
        engines=PythonChessEngineFactory(),
        participants=Seats(),
        kibitzers=KibitzerFactory(),
        evaluators=PenaltyEvaluatorFactory(),
    )
    manager = GameManager(builder, max_concurrent_games=2, id_factory=lambda: next(ids))
    preflight = FakePreflight(bad={"gpt-404"})
    app = create_app(manager=manager, keepalive=0.05, preflight=preflight, catalog=FakeCatalog())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, manager, preflight
    await manager.shutdown()


async def wait_tournament(client, tid, status):
    for _ in range(300):
        body = (await client.get(f"/tournaments/{tid}")).json()
        if body["status"] == status:
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(body)


def test_pairings_round_robin_both_colours():
    request = NewTournamentRequest(players=[player("A"), player("B"), player("C")], rounds=2)
    pairings = request.pairings()
    assert len(pairings) == 12
    assert pairings[:2] == [(1, 0, 1), (1, 1, 0)]
    assert {(w, b) for r, w, b in pairings if r == 2} == {(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)}


async def test_tournament_runs_all_games_with_crosstable_and_metrics(api):
    client, manager, _ = api
    response = await client.post(
        "/tournaments",
        json={"name": "smoke", "players": [player("A"), player("B")], "rules": {"max_plies": 6}, "seed": 10},
    )
    assert response.status_code == 202, response.text
    created = response.json()
    assert created["games"] == 2 and created["url"] == f"/tournaments/{created['id']}"
    body = await wait_tournament(client, created["id"], "finished")
    assert body["progress"]["total"] == 2 and body["progress"]["finished"] == 2
    assert [(g["white"], g["black"]) for g in body["games"]] == [("A", "B"), ("B", "A")]
    assert [manager.get(g["id"]).spec.seed for g in body["games"]] == [10, 11]
    assert manager.get(body["games"][0]["id"]).spec.label == "smoke r1: A vs B"
    table = body["crosstable"]
    assert table["A"]["games"] == 2 and table["A"]["vs"]["B"]["games"] == 2
    assert table["A"]["points"] + table["B"]["points"] == 2.0
    # these scripts play the wrong side's moves, so penalties were charged
    assert table["A"]["penalty_total"] > 0
    assert table["A"]["penalty_total"] == sum(
        g["penalty_totals"]["white" if g["white"] == "A" else "black"] for g in body["games"]
    )

    metrics = (await client.get(f"/tournaments/{created['id']}/metrics")).json()
    assert metrics["games"] == 2 and metrics["games_total"] == 2
    assert {r["player"] for r in metrics["ranking"]} == {"A", "B"}
    assert metrics["players"]["A"]["games"] == 2
    assert metrics["players"]["A"]["violations"] > 0

    listed = (await client.get("/tournaments")).json()
    assert listed == [
        {
            "id": created["id"],
            "name": "smoke",
            "status": "finished",
            "games": 2,
            "created_at": listed[0]["created_at"],
        }
    ]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"players": [player("A")]}, 422),
        ({"players": [player("A"), player("A")]}, 422),
        ({"players": [player("A"), player("B")], "rounds": 0}, 422),
        ({"players": [player(f"P{i}") for i in range(32)]}, 422),  # 992 games > limit
        ({"players": [player("A"), {"kind": "nope"}]}, 422),
    ],
)
async def test_bad_tournaments_are_rejected_without_games(api, body, status):
    client, manager, _ = api
    assert (await client.post("/tournaments", json=body)).status_code == status
    assert manager.list() == [] and (await client.get("/tournaments")).json() == []


async def test_abort_tournament_and_unknown(api):
    client, _, _ = api
    body = {"players": [{"name": "A", "kind": "block"}, {"name": "B", "kind": "block"}], "rounds": 2}
    tid = (await client.post("/tournaments", json=body)).json()["id"]
    assert (await client.post(f"/tournaments/{tid}/abort")).status_code == 202
    summary = await wait_tournament(client, tid, "aborted")
    assert summary["progress"]["aborted"] == 4
    assert (await client.get(f"/tournaments/{tid}/metrics")).json()["games"] == 0
    assert (await client.get("/tournaments/nope")).status_code == 404
    assert (await client.post("/tournaments/nope/abort")).status_code == 404


async def test_game_metrics_endpoint(api):
    client, manager, _ = api
    game = {"white": player("A"), "black": player("B"), "rules": {"max_plies": 4}}
    game["white"].pop("name"), game["black"].pop("name")
    gid = (await client.post("/games", json=game)).json()["id"]
    for _ in range(200):
        if manager.get(gid).status.value == "finished":
            break
        await asyncio.sleep(0.01)
    metrics = (await client.get(f"/games/{gid}/metrics")).json()
    assert metrics["id"] == gid and metrics["finished"] and metrics["termination"] == "max_plies"
    assert metrics["players"]["white"]["player"] == "scripted"
    summary = (await client.get(f"/games/{gid}")).json()
    assert summary["penalty_totals"] == {
        c: metrics["players"][c]["penalty"]["total"] for c in ("white", "black")
    }
    assert summary["penalties"]["growth"] == 2.0
    assert (await client.get("/games/nope/metrics")).status_code == 404


async def test_preflight_runs_before_create_and_failures_are_422(api):
    client, manager, preflight = api
    llm = {"kind": "llm", "provider": "copilot", "model": "gpt-5"}
    body = {
        "white": llm,
        "black": {**llm, "model": "gpt-404"},
        "kibitzer": {"mode": "fixed", "fixed_tactic": "T3", "provider": "copilot", "model": "k"},
    }
    response = await client.post("/games", json=body)
    assert response.status_code == 422 and "preflight failed" in response.text
    assert preflight.checked == [("copilot", "gpt-5"), ("copilot", "gpt-404"), ("copilot", "k")]
    assert manager.list() == []
    # preflight passes; the (backend-less) test factories then reject the llm seat
    response = await client.post("/games", json={**body, "black": llm, "kibitzer": {}})
    assert response.status_code == 422 and "no LLM backend" in response.text
    tournament = {"players": [{"name": "x", **llm}, {"name": "y", **llm, "model": "gpt-404"}]}
    assert (await client.post("/tournaments", json=tournament)).status_code == 422


async def test_models_and_health(api):
    client, _, preflight = api
    assert (await client.get("/models")).json() == {
        "providers": [{"provider": "copilot", "kind": "copilot", "models": ["gpt-5"], "error": None}]
    }
    preflight.checked.append(("copilot", "gpt-5"))
    health = (await client.get("/health")).json()
    assert health["ready"] is True and health["sdk"] is None
    assert health["preflight_passed"] == ["copilot/gpt-5"] and health["tournaments"] == 0


async def test_models_without_backend_is_503():
    app = create_app(manager=GameManager(object(), max_concurrent_games=1))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/models")).status_code == 503
