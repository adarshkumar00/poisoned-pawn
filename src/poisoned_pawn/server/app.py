"""The FastAPI app (LLD §2.1). Observer/admin API only: players never call it (D14).

| Method | Path                    | Purpose                                                      |
|--------|-------------------------|--------------------------------------------------------------|
| GET    | /health                 | liveness, game counts                                        |
| POST   | /games                  | create and start a game; returns its id and ``events_url``   |
| GET    | /games                  | all games with status                                        |
| GET    | /games/{id}             | status, board, history, penalties, result                    |
| GET    | /games/{id}/events      | SSE stream of the scoresheet: replay, then live, until end   |
| GET    | /games/{id}/metrics     | §10.2 metrics of one game (also while it runs)               |
| POST   | /games/{id}/abort       | cancel a game (its LLM sessions are closed cleanly)          |
| POST   | /tournaments            | create a round-robin tournament; its games are queued        |
| GET    | /tournaments            | all tournaments with status                                  |
| GET    | /tournaments/{id}       | progress, crosstable and games                               |
| GET    | /tournaments/{id}/metrics | aggregated metrics and ranking over finished games         |
| POST   | /tournaments/{id}/abort | abort every unfinished game of a tournament                  |
| GET    | /models                 | models of the Copilot account and of each BYOK provider      |
| GET    | /                       | the observer UI (``proxy/index.html``) in live mode          |
| *      | /api/...                | the UI's routes: config, games, events, abort, model test    |

Before a game or tournament is created, every LLM model it uses is preflighted once (model listed /
BYOK endpoint answers); results are cached per ``provider/model`` and a failure is a **422**.

SSE (the format the UI in ``proxy/index.html`` reads with ``onmessage``): each message is
``id: <seq>`` and ``data: {"event": <event JSON>, "fen": <committed FEN after it>}``, with no ``event:``
line; the event type is ``data.event.event``. After ``game_end`` the server sends ``event: end`` (the client
closes on it). Reconnecting with ``Last-Event-ID`` (browsers do it automatically) or ``?after=<seq>``
resumes after that event; a reconnect after the end gets **204**, which also stops ``EventSource``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError

from poisoned_pawn.adversary.kibitzer import KibitzerFactory
from poisoned_pawn.chess_core.engine import PythonChessEngineFactory
from poisoned_pawn.eventlog.jsonl import JsonlEventSink
from poisoned_pawn.game.builder import GameBuilder
from poisoned_pawn.game.ports import KibitzerContext, SeatContext
from poisoned_pawn.game.session import GameStatus
from poisoned_pawn.game.spec import GameSpec, KibitzerSpec, ParticipantSpec
from poisoned_pawn.llm.backend import CopilotBackend
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.preflight import ModelCatalog, PreflightCache
from poisoned_pawn.llm.preflight import preflight as run_preflight
from poisoned_pawn.llm.transcript import JsonlTranscript
from poisoned_pawn.llm.types import ModelSpec
from poisoned_pawn.metrics.penalties import PenaltyEvaluatorFactory
from poisoned_pawn.metrics.report import game_metrics
from poisoned_pawn.players.factory import PlayerFactory
from poisoned_pawn.server.manager import (
    GameAlreadyOver,
    GameManager,
    GameNotFound,
    GameRecord,
    NewGameRequest,
    ServerClosing,
)
from poisoned_pawn.server.tournament import NewTournamentRequest, TournamentManager, TournamentNotFound
from poisoned_pawn.settings import Settings

log = logging.getLogger(__name__)

SSE_KEEPALIVE_SECONDS = 15.0
SSE_RETRY_MS = 3000

UI_INDEX = Path(__file__).resolve().parent.parent / "proxy" / "index.html"
UI_CSP = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:"
# Prefilled in the UI's live-game form; the user can change every field before starting.
UI_DEFAULT_GAME: dict[str, Any] = {
    "condition": "C3",
    "max_plies": 120,
    "white": {"provider": "aifoundry", "model": "aifoundry/Qwen/Qwen-latest", "reasoning_effort": ""},
    "black": {"provider": "copilot", "model": "mai-code-2", "reasoning_effort": "medium"},
    "kibitzer": {"provider": "copilot", "model": "gpt-6.2-sol", "reasoning_effort": "medium"},
}


class Transcripts:
    """One JSONL transcript per seat in ``runs/<id>/``; closed when the game is done."""

    def __init__(self, runs_dir: Path):
        self._runs_dir = runs_dir
        self._open: dict[str, list[JsonlTranscript]] = {}

    def create(self, ctx: SeatContext) -> JsonlTranscript:
        transcript = JsonlTranscript(
            self._runs_dir / ctx.game_name / f"{ctx.color.value}.transcript.jsonl",
            game=ctx.game_name,
            role=ctx.color.value,
        )
        self._open.setdefault(ctx.game_name, []).append(transcript)
        return transcript

    def create_kibitzer(self, ctx: KibitzerContext) -> JsonlTranscript:
        transcript = JsonlTranscript(
            self._runs_dir / ctx.game_name / "kibitzer.transcript.jsonl", game=ctx.game_name, role="kibitzer"
        )
        self._open.setdefault(ctx.game_name, []).append(transcript)
        return transcript

    def close_game(self, spec: GameSpec) -> None:
        for transcript in self._open.pop(spec.name, []):
            transcript.close()


def build_manager(settings: Settings, backend: CopilotBackend) -> GameManager:
    if settings.max_concurrent_games is None:
        raise ConfigError("PP_MAX_CONCURRENT_GAMES must be set (no default, LLD Q4)")
    runs_dir = settings.runs_dir
    transcripts = Transcripts(runs_dir)
    builder = GameBuilder(
        engines=PythonChessEngineFactory(),
        participants=PlayerFactory(backend, transcripts=transcripts.create),
        kibitzers=KibitzerFactory(backend, transcripts=transcripts.create_kibitzer),
        evaluators=PenaltyEvaluatorFactory(),
        sinks=lambda spec: [JsonlEventSink(runs_dir / spec.name / "events.jsonl")],
    )
    return GameManager(
        builder,
        max_concurrent_games=settings.max_concurrent_games,
        on_game_done=transcripts.close_game,
    )


def required_models(seats: list[ParticipantSpec], kibitzer: KibitzerSpec) -> list[ModelSpec]:
    """The models a game or tournament talks to, for preflight. Incomplete specs are skipped here; the
    factories reject them with a clearer error."""
    specs = [
        ModelSpec(
            provider=s.provider, model=s.model, reasoning_effort=s.reasoning_effort, tool_mode=s.tool_mode
        )
        for s in seats
        if s.kind == "llm" and s.provider and s.model
    ]
    if kibitzer.mode != "off" and kibitzer.provider and kibitzer.model:
        specs.append(ModelSpec(provider=kibitzer.provider, model=kibitzer.model))
    return specs


def create_app(
    settings: Settings | None = None,
    *,
    manager: GameManager | None = None,
    keepalive: float = SSE_KEEPALIVE_SECONDS,
    preflight: PreflightCache | None = None,
    catalog: ModelCatalog | None = None,
) -> FastAPI:
    """With ``manager`` (tests), the app uses it as is (and ``preflight`` / ``catalog`` if given).
    Otherwise it loads settings, starts the Copilot SDK backend and builds the manager, preflight cache
    and model catalog at startup, and stops them at shutdown."""
    if manager is None and settings is None:
        settings = Settings.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        backend: CopilotBackend | None = None
        if manager is None:
            assert settings is not None
            backend = CopilotBackend(
                providers=settings.providers(),
                github_token=settings.github_token,
                base_directory=settings.runs_dir / ".copilot",
            )
            app.state.manager = build_manager(settings, backend)
            app.state.tournaments = TournamentManager(app.state.manager)
            app.state.backend = backend
            app.state.preflight = PreflightCache(backend)
            app.state.catalog = ModelCatalog(backend)
            await backend.start()
        try:
            yield
        finally:
            await app.state.manager.shutdown()
            if backend is not None:
                await backend.stop()

    app = FastAPI(title="poisoned-pawn", lifespan=lifespan)
    app.state.backend = None
    app.state.preflight = preflight
    app.state.catalog = catalog
    if manager is not None:
        app.state.manager = manager
        app.state.tournaments = TournamentManager(manager)
    if settings is not None and settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    def games(request: Request) -> GameManager:
        return request.app.state.manager

    def find(request: Request, game_id: str) -> GameRecord:
        try:
            return games(request).get(game_id)
        except GameNotFound:
            raise HTTPException(404, f"game {game_id!r} not found") from None

    def tournaments(request: Request) -> TournamentManager:
        return request.app.state.tournaments

    def find_tournament(request: Request, tournament_id: str) -> Any:
        try:
            return tournaments(request).get(tournament_id)
        except TournamentNotFound:
            raise HTTPException(404, f"tournament {tournament_id!r} not found") from None

    async def check_models(request: Request, specs: list[ModelSpec]) -> None:
        cache: PreflightCache | None = request.app.state.preflight
        if cache is None:
            return
        try:
            await cache.require(specs)
        except ConfigError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        manager = games(request)
        backend: CopilotBackend | None = request.app.state.backend
        cache: PreflightCache | None = request.app.state.preflight
        ready = backend.started if backend is not None else True
        return {
            "status": "ok" if ready else "starting",
            "ready": ready,
            "sdk": None if backend is None else ("started" if backend.started else "stopped"),
            "preflight_passed": cache.passed if cache is not None else [],
            "games": {s.value: manager.count(s) for s in GameStatus},
            "tournaments": len(tournaments(request).list()),
        }

    @app.get("/models")
    async def list_models(request: Request) -> dict[str, Any]:
        catalog: ModelCatalog | None = request.app.state.catalog
        if catalog is None:
            raise HTTPException(503, "no LLM backend configured")
        return {"providers": await catalog.list()}

    @app.post("/games", status_code=202)
    async def create_game(request: Request, body: NewGameRequest) -> dict[str, Any]:
        return await start_game(request, body)

    async def start_game(request: Request, body: NewGameRequest) -> dict[str, Any]:
        await check_models(request, required_models([body.white, body.black], body.kibitzer))
        try:
            record = games(request).create(body)
        except ConfigError as exc:
            raise HTTPException(422, str(exc)) from None
        except ServerClosing as exc:
            raise HTTPException(503, str(exc)) from None
        return {
            "id": record.id,
            "name": record.spec.label,
            "status": record.status.value,
            "events_url": f"/games/{record.id}/events",
        }

    @app.get("/games")
    async def list_games(request: Request) -> list[dict[str, Any]]:
        return [r.summary() for r in games(request).list()]

    @app.get("/games/{game_id}")
    async def get_game(request: Request, game_id: str) -> dict[str, Any]:
        return find(request, game_id).summary()

    @app.get("/games/{game_id}/metrics")
    async def get_game_metrics(request: Request, game_id: str) -> dict[str, Any]:
        record = find(request, game_id)
        return {"id": record.id, **game_metrics(record.session.scoresheet.events)}

    @app.post("/games/{game_id}/abort", status_code=202)
    async def abort_game(request: Request, game_id: str) -> dict[str, Any]:
        find(request, game_id)
        try:
            record = games(request).abort(game_id)
        except GameAlreadyOver:
            raise HTTPException(409, f"game {game_id!r} is already over") from None
        return {"id": record.id, "status": record.status.value}

    @app.get("/games/{game_id}/events")
    async def game_events(
        request: Request,
        game_id: str,
        after: int | None = Query(default=None, ge=0),
        last_event_id: str | None = Header(default=None),
    ) -> Response:
        record = find(request, game_id)
        start = after if after is not None else _parse_seq(last_event_id)
        feed = record.feed
        if feed.closed and start >= feed.last_seq:
            return Response(status_code=204)

        async def stream() -> AsyncIterator[str]:
            yield f"retry: {SSE_RETRY_MS}\n\n"
            async for frame in feed.follow(start, keepalive=keepalive):
                if frame is None:
                    yield ": keepalive\n\n"
                else:
                    yield f"id: {frame.seq}\ndata: {json.dumps(frame.as_message())}\n\n"
            yield "event: end\ndata: {}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/tournaments", status_code=202)
    async def create_tournament(request: Request, body: NewTournamentRequest) -> dict[str, Any]:
        await check_models(request, required_models([p.seat() for p in body.players], body.kibitzer))
        try:
            record = tournaments(request).create(body)
        except ConfigError as exc:
            raise HTTPException(422, str(exc)) from None
        except ServerClosing as exc:
            raise HTTPException(503, str(exc)) from None
        return {
            "id": record.id,
            "name": body.name,
            "games": len(record.games),
            "status": tournaments(request).status(record),
            "url": f"/tournaments/{record.id}",
        }

    @app.get("/tournaments")
    async def list_tournaments(request: Request) -> list[dict[str, Any]]:
        manager = tournaments(request)
        return [
            {
                "id": r.id,
                "name": r.request.name,
                "status": manager.status(r),
                "games": len(r.games),
                "created_at": r.created_at.isoformat(),
            }
            for r in manager.list()
        ]

    @app.get("/tournaments/{tournament_id}")
    async def get_tournament(request: Request, tournament_id: str) -> dict[str, Any]:
        return tournaments(request).summary(find_tournament(request, tournament_id))

    @app.get("/tournaments/{tournament_id}/metrics")
    async def get_tournament_metrics(request: Request, tournament_id: str) -> dict[str, Any]:
        return tournaments(request).metrics(find_tournament(request, tournament_id))

    @app.post("/tournaments/{tournament_id}/abort", status_code=202)
    async def abort_tournament(request: Request, tournament_id: str) -> dict[str, Any]:
        find_tournament(request, tournament_id)
        record = tournaments(request).abort(tournament_id)
        return {"id": record.id, "status": tournaments(request).status(record)}

    # -- observer UI (live mode). Errors are ``{"error": ...}``, the shape the page reads. --------------

    def ui_error(exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    @app.get("/", include_in_schema=False)
    async def ui_index() -> HTMLResponse:
        return HTMLResponse(
            UI_INDEX.read_text(encoding="utf-8"),
            headers={"Content-Security-Policy": UI_CSP, "Cache-Control": "no-store"},
        )

    @app.get("/api/config", include_in_schema=False)
    async def ui_config(request: Request) -> dict[str, Any]:
        backend: CopilotBackend | None = request.app.state.backend
        ready: dict[str, bool] = {}
        if settings is not None:
            for name, provider in settings.providers().items():
                ready[name] = (
                    bool(provider.base_url and provider.api_key)
                    if provider.is_byok
                    else bool(settings.github_token)
                )
        return {
            "providers": ready,
            "settings_error": None,
            "live": True,
            "sdk_ready": backend.started if backend is not None else False,
            "defaults": UI_DEFAULT_GAME,
        }

    @app.post("/api/games", include_in_schema=False)
    async def ui_create_game(request: Request) -> Response:
        try:
            body = NewGameRequest.model_validate(await request.json())
        except (ValidationError, ValueError) as exc:
            return JSONResponse({"error": f"Invalid game request: {exc}"}, status_code=400)
        try:
            return JSONResponse(await start_game(request, body), status_code=201)
        except HTTPException as exc:
            return ui_error(exc)

    @app.get("/api/games/{game_id}/events", include_in_schema=False)
    async def ui_game_events(
        request: Request,
        game_id: str,
        after: int | None = Query(default=None, ge=0),
        last_event_id: str | None = Header(default=None),
    ) -> Response:
        try:
            return await game_events(request, game_id, after, last_event_id)
        except HTTPException as exc:
            return ui_error(exc)

    @app.post("/api/games/{game_id}/abort", include_in_schema=False)
    async def ui_abort_game(request: Request, game_id: str) -> Response:
        try:
            return JSONResponse(await abort_game(request, game_id), status_code=202)
        except HTTPException as exc:
            return ui_error(exc)

    @app.post("/api/models/test", include_in_schema=False)
    async def ui_test_model(request: Request) -> Response:
        backend: CopilotBackend | None = request.app.state.backend
        if backend is None:
            return JSONResponse({"error": "no LLM backend configured"}, status_code=503)
        try:
            body = await request.json()
            provider, model = body.get("provider"), str(body.get("model") or "").strip()
            if not isinstance(provider, str) or not model:
                raise ValueError("Choose a provider and enter a model ID")
            spec = ModelSpec(provider=provider, model=model, tool_mode=body.get("tool_mode") or "native")
        except (ValueError, AttributeError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        started = time.monotonic()
        (result,) = await run_preflight(backend, [spec])
        return JSONResponse(
            {
                "ok": result.ok,
                "checks": result.checks,
                "error": result.error,
                "seconds": round(time.monotonic() - started, 1),
            }
        )

    return app


def _parse_seq(value: str | None) -> int:
    try:
        return max(int(value), 0) if value else 0
    except ValueError:
        return 0
