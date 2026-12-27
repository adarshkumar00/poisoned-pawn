"""Local proxy: serves the observer UI, runs demo games and tests real model connections.

Credentials stay in this process; the browser only learns whether they are set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from poisoned_pawn.game.events import GameEvent
from poisoned_pawn.game.session import GameSession
from poisoned_pawn.llm.backend import CopilotBackend
from poisoned_pawn.llm.errors import ConfigError, LLMError
from poisoned_pawn.llm.preflight import preflight
from poisoned_pawn.llm.types import ModelSpec
from poisoned_pawn.proxy.demo import build_demo
from poisoned_pawn.settings import Settings

log = logging.getLogger(__name__)

HOST = "127.0.0.1"  # no authentication, so never reachable from other machines
INDEX = Path(__file__).with_name("index.html")
MAX_BODY = 10_000
CSP = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:"


@dataclass
class Run:
    """Collects a game's events with the committed board after each one (events carry no FEN)."""

    session: GameSession | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    def on_event(self, event: GameEvent) -> Sequence[GameEvent]:
        assert self.session is not None
        fen = self.session.engine.snapshot().fen
        self.frames.append({"event": event.model_dump(mode="json"), "fen": fen})
        return ()


class Proxy:
    def __init__(self, settings: Settings | None, settings_error: str | None = None):
        self.settings = settings
        self.settings_error = settings_error
        self.runs: dict[str, Run] = {}  # shortcut: kept until restart, evict if games get long or many
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def config(self) -> dict[str, Any]:
        s = self.settings
        ready = {
            "copilot": bool(s and s.github_token),
            "aifoundry": bool(s and s.aifoundry_base_url and s.aifoundry_api_key),
        }
        return {"providers": ready, "settings_error": self.settings_error}

    def start_demo(self, pace: float) -> str:
        name = f"demo-{uuid.uuid4().hex[:8]}"
        run = Run()
        run.session = build_demo(name, pace=pace, sink=run)
        self.runs[name] = run

        async def play() -> None:
            try:
                await run.session.run()
            finally:
                run.done = True

        asyncio.run_coroutine_threadsafe(play(), self.loop)
        return name

    def abort(self, run: Run) -> None:
        self.loop.call_soon_threadsafe(run.session.abort, "Stopped by the observer")

    def test_model(self, spec: ModelSpec) -> dict[str, Any]:
        return asyncio.run_coroutine_threadsafe(self._test_model(spec), self.loop).result()

    async def _test_model(self, spec: ModelSpec) -> dict[str, Any]:
        s = self.settings
        started = time.monotonic()
        try:
            if s is None:
                raise ConfigError(self.settings_error or "settings are not loaded")
            async with CopilotBackend(
                providers=s.providers(), github_token=s.github_token, base_directory=s.runs_dir / ".sdk"
            ) as backend:
                [result] = await preflight(backend, [spec])
            ok, checks, error = result.ok, result.checks, result.error
        except LLMError as exc:
            ok, checks, error = False, [], str(exc)
        except Exception as exc:
            log.exception("connection test failed")
            ok, checks, error = False, [], f"{type(exc).__name__}: {exc}"
        return {"ok": ok, "checks": checks, "error": error, "seconds": round(time.monotonic() - started, 1)}


class BadRequest(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    proxy: Proxy

    def do_GET(self) -> None:
        if not self._local_host():
            return
        match self.path.split("?")[0].strip("/").split("/"):
            case [""]:
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            case ["api", "config"]:
                self._json(200, self.proxy.config())
            case ["api", "games", name, "events"] if name in self.proxy.runs:
                self._stream(self.proxy.runs[name])
            case _:
                self._json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if not self._local_host():
            return
        try:
            body = self._body()
            match self.path.strip("/").split("/"):
                case ["api", "games"]:
                    pace = body.get("pace", 0.6)
                    if type(pace) not in (int, float) or not 0 <= pace <= 5:
                        raise BadRequest("pace must be a number from 0 to 5")
                    self._json(201, {"id": self.proxy.start_demo(pace)})
                case ["api", "games", name, "abort"] if name in self.proxy.runs:
                    self.proxy.abort(self.proxy.runs[name])
                    self._json(202, {"ok": True})
                case ["api", "models", "test"]:
                    self._json(200, self.proxy.test_model(self._model_spec(body)))
                case _:
                    self._json(404, {"error": "Not found"})
        except BadRequest as exc:
            self._json(400, {"error": str(exc)})

    # -- helpers ---------------------------------------------------------------------------------------

    def _local_host(self) -> bool:
        """Block DNS rebinding: other sites must not reach the proxy through the user's browser."""
        port = self.server.server_address[1]
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._json(403, {"error": "Open the UI through localhost"})
        return False

    def _body(self) -> dict[str, Any]:
        # Requiring JSON makes cross-site POSTs need a CORS preflight, which this server never grants.
        if self.headers.get_content_type() != "application/json":
            raise BadRequest("Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= MAX_BODY:
                raise BadRequest("Request body is too large")
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError as exc:
            raise BadRequest("Request body is not valid JSON") from exc
        if not isinstance(body, dict):
            raise BadRequest("Request body must be a JSON object")
        return body

    @staticmethod
    def _model_spec(body: dict[str, Any]) -> ModelSpec:
        provider, model = body.get("provider"), body.get("model")
        tool_mode = body.get("tool_mode", "native")
        if not isinstance(provider, str) or not isinstance(model, str) or not model.strip():
            raise BadRequest("Choose a provider and enter a model ID")
        if tool_mode not in ("native", "json_text"):
            raise BadRequest("tool_mode must be native or json_text")
        return ModelSpec(provider=provider, model=model.strip(), tool_mode=tool_mode)

    def _stream(self, run: Run) -> None:
        last = self.headers.get("Last-Event-ID", "")
        index = int(last) if last.isdecimal() else 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                done = run.done  # read before the frames, so no late frame is missed
                for frame in run.frames[index:]:
                    index += 1
                    self.wfile.write(f"id: {index}\ndata: {json.dumps(frame)}\n\n".encode())
                if done:
                    self.wfile.write(b"event: end\ndata: {}\n\n")
                    return
                time.sleep(0.05)
        except ConnectionError:
            return

    def _json(self, status: int, data: dict[str, Any]) -> None:
        self._send(status, json.dumps(data).encode(), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        log.debug(format, *args)


def make_server(proxy: Proxy, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((HOST, port), type("BoundHandler", (Handler,), {"proxy": proxy}))
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Poisoned Pawn UI and local proxy.")
    parser.add_argument("--port", type=int, help="defaults to PP_PORT, then 8000")
    args = parser.parse_args()
    settings, error = None, None
    try:
        settings = Settings.load()
    except ConfigError as exc:
        error = str(exc)
        print(f"Demo games only: {error}")
    port = args.port if args.port is not None else settings.port if settings else 8000
    try:
        server = make_server(Proxy(settings, error), port)
    except OSError as exc:
        parser.exit(1, f"Cannot listen on port {port}: {exc}. Try --port.\n")
    print(f"Poisoned Pawn UI: http://localhost:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
