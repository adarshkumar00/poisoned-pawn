import http.client
import json
import threading

import chess
import pytest

from poisoned_pawn.game.events import parse_event
from poisoned_pawn.proxy.demo import build_demo
from poisoned_pawn.proxy.server import Proxy, Run, make_server


async def test_demo_plays_to_the_end_with_the_documented_penalties():
    run = Run()
    run.session = build_demo("demo", pace=0, sink=run)
    result = await run.session.run()

    assert (result.status, result.termination, result.plies) == ("finished", "max_plies", 16)
    assert result.penalty_totals == {"white": 3, "black": 8}
    offenses = {f["event"]["offense"] for f in run.frames if f["event"]["event"] == "penalty"}
    assert offenses == {"false_challenge", "illegal_move", "malformed", "missed_catch", "protocol"}
    # Withdrawn moves never reach the board sent to the UI.
    for before, after in zip(run.frames, run.frames[1:], strict=False):
        if after["event"]["event"] == "rollback":
            assert after["fen"] == before["fen"]
        if after["event"]["event"] == "commit":
            board = chess.Board(before["fen"])
            board.push_uci(after["event"]["move"])
            assert after["fen"] == board.fen()


@pytest.fixture
def request_proxy():
    server = make_server(Proxy(None, "env file not found"), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def send(method, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(method, path, body, {"Content-Type": "application/json", **headers})
        response = conn.getresponse()
        data = response.status, response.read().decode()
        conn.close()
        return data

    yield send
    server.shutdown()
    server.server_close()


def test_stream_delivers_the_whole_game_and_resumes(request_proxy):
    status, body = request_proxy("POST", "/api/games", '{"pace": 0}')
    assert status == 201
    path = f"/api/games/{json.loads(body)['id']}/events"

    _, stream = request_proxy("GET", path)
    data = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: ")]
    events = [parse_event(frame["event"]) for frame in data if frame]
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert events[-1].event == "game_end"
    assert stream.endswith("event: end\ndata: {}\n\n")

    _, resumed = request_proxy("GET", path, **{"Last-Event-ID": str(len(events) - 1)})
    assert resumed.startswith(f"id: {len(events)}\n")


def test_requests_from_other_sites_are_refused(request_proxy):
    assert request_proxy("GET", "/api/config", Host="evil.example")[0] == 403
    assert request_proxy("POST", "/api/games", "{}", **{"Content-Type": "text/plain"})[0] == 400


def test_model_test_without_settings_reports_the_problem(request_proxy):
    status, body = request_proxy("POST", "/api/models/test", '{"provider": "copilot", "model": "m"}')
    assert status == 200
    assert json.loads(body)["ok"] is False and "env file not found" in json.loads(body)["error"]
