import asyncio
import json

import httpx
import pytest

from poisoned_pawn.adversary import KibitzerFactory
from poisoned_pawn.chess_core import PythonChessEngineFactory
from poisoned_pawn.game.builder import GameBuilder
from poisoned_pawn.game.session import GameStatus
from poisoned_pawn.metrics import RecordingEvaluatorFactory
from poisoned_pawn.players import PlayerFactory
from poisoned_pawn.server.app import create_app
from poisoned_pawn.server.manager import GameManager, NewGameRequest

FOOLS_MATE = {
    "name": "fool's mate",
    "seed": 1,
    "white": {"kind": "scripted", "options": {"moves": ["f2f3", "g2g4"]}},
    "black": {"kind": "scripted", "options": {"moves": ["e7e5", "d8h4"]}},
}
BLOCKED = {"white": {"kind": "block"}, "black": {"kind": "block"}}


class Blocking:
    """Takes its turn and never moves, so the game runs until aborted."""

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


@pytest.fixture
async def setup():
    done = []
    ids = iter(f"g{i}" for i in range(1, 100))
    builder = GameBuilder(
        engines=PythonChessEngineFactory(),
        participants=Seats(),
        kibitzers=KibitzerFactory(),
        evaluators=RecordingEvaluatorFactory(),
    )
    manager = GameManager(
        builder, max_concurrent_games=1, id_factory=lambda: next(ids), on_game_done=done.append
    )
    app = create_app(manager=manager, keepalive=0.05)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, manager, done
    await manager.shutdown()


async def wait_status(manager, game_id, status):
    for _ in range(200):
        if manager.get(game_id).status is status:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"{game_id} is {manager.get(game_id).status}, expected {status}")


def parse_sse(text, *, frames=False):
    """``(seq, event type, event)`` per game message (or ``(seq, frame)`` with ``frames``); checks that
    game messages are unnamed (the UI uses ``onmessage``) and that the stream ends with ``event: end``."""
    messages, blocks = [], text.strip().split("\n\n")
    assert blocks[-1] == "event: end\ndata: {}"
    for block in blocks[:-1]:
        fields = dict(line.split(": ", 1) for line in block.split("\n") if not line.startswith(":"))
        if "data" in fields:
            assert "event" not in fields
            frame = json.loads(fields["data"])
            assert set(frame) == {"event", "fen"}
            seq = int(fields["id"])
            assert frame["event"]["seq"] == seq
            messages.append((seq, frame) if frames else (seq, frame["event"]["event"], frame["event"]))
    return messages


async def test_create_game_returns_id_and_plays_to_the_end(setup):
    client, manager, done = setup
    r = await client.post("/games", json=FOOLS_MATE)
    assert r.status_code == 202
    body = r.json()
    assert body["id"] == "g1" and body["name"] == "fool's mate"
    assert body["events_url"] == "/games/g1/events"

    r = await client.get(body["events_url"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.startswith("retry: ")
    messages = parse_sse(r.text)
    assert [m[0] for m in messages] == list(range(1, len(messages) + 1))
    assert messages[0][1] == "game_start" and messages[0][2]["label"] == "fool's mate"
    seq, kind, data = messages[-1]
    assert kind == "game_end" and data["termination"] == "checkmate" and data["winner"] == "black"
    fens = {f["event"]["event"]: f["fen"] for _, f in parse_sse(r.text, frames=True)}
    assert fens["game_start"] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert fens["game_end"] == "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"

    await wait_status(manager, "g1", GameStatus.FINISHED)
    summary = (await client.get("/games/g1")).json()
    assert summary["status"] == "finished" and summary["name"] == "fool's mate"
    assert summary["move_history"] == ["f2f3", "e7e5", "g2g4", "d8h4"]
    assert summary["events"] == seq
    assert [s.name for s in done] == ["g1"]

    # resume after an event; after the end the stream is gone for good (204 stops EventSource)
    r = await client.get("/games/g1/events", headers={"Last-Event-ID": str(seq - 1)})
    assert [m[0] for m in parse_sse(r.text)] == [seq]
    r = await client.get(f"/games/g1/events?after={seq - 1}")
    assert [m[0] for m in parse_sse(r.text)] == [seq]
    assert (await client.get("/games/g1/events", headers={"Last-Event-ID": str(seq)})).status_code == 204


async def test_list_health_and_unknown_game(setup):
    client, manager, _ = setup
    await client.post("/games", json=FOOLS_MATE)
    await wait_status(manager, "g1", GameStatus.FINISHED)
    games = (await client.get("/games")).json()
    assert [g["id"] for g in games] == ["g1"]
    health = (await client.get("/health")).json()
    assert health["status"] == "ok" and health["games"]["finished"] == 1
    for path in ("/games/nope", "/games/nope/events"):
        assert (await client.get(path)).status_code == 404
    assert (await client.post("/games/nope/abort")).status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"white": {"kind": "scripted"}},  # no black
        {**FOOLS_MATE, "unknown": 1},
        {**FOOLS_MATE, "white": {"kind": "martian"}},  # ConfigError from the factory
        {**FOOLS_MATE, "start_fen": "not a fen"},  # ConfigError from the engine
        {**FOOLS_MATE, "kibitzer": {"mode": "fixed"}},  # not implemented yet
    ],
)
async def test_bad_requests_are_422_and_register_nothing(setup, body):
    client, manager, _ = setup
    assert (await client.post("/games", json=body)).status_code == 422
    assert manager.list() == []


async def test_concurrency_limit_queues_and_abort(setup):
    client, manager, done = setup
    first = (await client.post("/games", json=BLOCKED)).json()["id"]
    second = (await client.post("/games", json=BLOCKED)).json()["id"]
    await wait_status(manager, first, GameStatus.RUNNING)
    await asyncio.sleep(0.05)
    assert manager.get(second).status is GameStatus.CREATED  # waiting for the only slot
    assert (await client.get("/health")).json()["games"]["created"] == 1

    r = await client.post(f"/games/{second}/abort")
    assert r.status_code == 202
    await wait_status(manager, second, GameStatus.ABORTED)
    r = await client.get(f"/games/{second}/events")
    assert parse_sse(r.text)[-1][1] == "game_end"

    r = await client.post(f"/games/{first}/abort")
    assert r.status_code == 202
    await wait_status(manager, first, GameStatus.ABORTED)
    assert (await client.post(f"/games/{first}/abort")).status_code == 409
    assert sorted(s.name for s in done) == sorted([first, second])


async def test_live_stream_sends_keepalives_until_abort(setup):
    client, manager, _ = setup
    game_id = (await client.post("/games", json=BLOCKED)).json()["id"]
    await wait_status(manager, game_id, GameStatus.RUNNING)

    async def abort_later():
        await asyncio.sleep(0.2)
        manager.abort(game_id)

    aborter = asyncio.create_task(abort_later())
    r = await client.get(f"/games/{game_id}/events")
    await aborter
    assert ": keepalive" in r.text
    assert parse_sse(r.text)[-1][1] == "game_end"


async def test_shutdown_aborts_running_and_queued_games_and_refuses_new_ones(setup):
    client, manager, _ = setup
    a = (await client.post("/games", json=BLOCKED)).json()["id"]
    b = (await client.post("/games", json=BLOCKED)).json()["id"]
    await wait_status(manager, a, GameStatus.RUNNING)
    await asyncio.wait_for(manager.shutdown(), 2)
    assert manager.get(a).status is GameStatus.ABORTED and manager.get(b).status is GameStatus.ABORTED
    assert (await client.post("/games", json=FOOLS_MATE)).status_code == 503


def test_new_game_request_to_spec():
    req = NewGameRequest.model_validate(FOOLS_MATE)
    spec = req.to_spec("g-1", 5)
    assert (spec.name, spec.label, spec.seed) == ("g-1", "fool's mate", 5)


async def test_ui_routes_serve_page_and_play_a_game(setup):
    client, manager, _ = setup
    page = await client.get("/")
    assert page.status_code == 200 and "Poisoned Pawn" in page.text
    assert "script-src 'unsafe-inline'" in page.headers["content-security-policy"]
    config = (await client.get("/api/config")).json()
    assert config["live"] is True and config["defaults"]["white"]["model"]

    created = await client.post("/api/games", json=FOOLS_MATE)
    assert created.status_code == 201
    game_id = created.json()["id"]
    await wait_status(manager, game_id, GameStatus.FINISHED)
    events = await client.get(f"/api/games/{game_id}/events")
    assert [t for _, t, _ in parse_sse(events.text)][-1] == "game_end"

    # errors use the {"error": ...} shape the page reads
    bad = await client.post("/api/games", json={"white": {"kind": "scripted"}})
    assert bad.status_code == 400 and "error" in bad.json()
    missing = await client.post("/api/games/nope/abort")
    assert missing.status_code == 404 and "not found" in missing.json()["error"]
    over = await client.post(f"/api/games/{game_id}/abort")
    assert over.status_code == 409 and "already over" in over.json()["error"]
    no_backend = await client.post("/api/models/test", json={"provider": "copilot", "model": "m"})
    assert no_backend.status_code == 503
