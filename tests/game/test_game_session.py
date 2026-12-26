import asyncio

import pytest

from game_fakes import (
    EngineFactory,
    EvalFactory,
    Factories,
    FakeEngine,
    KibFactory,
    RecordingEvaluator,
    SeatFactory,
    make_spec,
)
from poisoned_pawn.adversary import KibitzerFactory, NullKibitzer
from poisoned_pawn.game import events as ev
from poisoned_pawn.game.builder import GameBuilder
from poisoned_pawn.game.ports import KibitzerContext, SeatContext, TurnEnd
from poisoned_pawn.game.session import GameStatus
from poisoned_pawn.game.spec import Color, GameRules, GameSpec, KibitzerSpec, ParticipantSpec
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow, InfraError
from poisoned_pawn.llm.scripted import ScriptedBackend, ScriptedSession, call, reply
from poisoned_pawn.players import LLMParticipant, PlayerFactory, ScriptedParticipant

W, B = Color.WHITE, Color.BLACK


def build(f: Factories, spec=None, sinks=None):
    builder = GameBuilder(
        engines=EngineFactory(f),
        participants=SeatFactory(f),
        kibitzers=KibFactory(f),
        evaluators=EvalFactory(f),
        sinks=sinks,
        clock=lambda: 1.0,
    )
    return builder.build(spec or make_spec())


class Raising:
    def __init__(self, exc):
        self.exc = exc
        self.closed = False

    async def open(self):
        pass

    async def play_turn(self, table):
        await table.get_state()
        raise self.exc

    async def close(self):
        self.closed = True


async def test_full_game_with_scripted_players():
    f = Factories(engine=FakeEngine(outcome_after=3))
    white = ScriptedParticipant.from_moves(["e2e4", "g1f3"])
    black = ScriptedParticipant.from_moves(["e7e5"])
    f.participants = {W: white, B: black}
    sink = RecordingEvaluator()
    session = build(f, sinks=lambda _spec: [sink])

    result = await session.run()

    assert result.status is GameStatus.FINISHED and session.status is GameStatus.FINISHED
    assert (result.termination, result.winner, result.plies) == ("checkmate", W, 3)
    assert f.engine.history == ["e2e4", "e7e5", "g1f3"]
    assert white.opened and white.closed and black.opened and black.closed and f.kibitzer.closed
    events = session.scoresheet.events
    assert events[0].event == "game_start" and events[-1].event == "game_end"
    assert events[-1].penalty_totals == {"white": 0.0, "black": 0.0}
    assert sink.events == list(events) == f.evaluator.events
    assert [c.color for c in f.seat_contexts] == [W, B]
    assert f.kibitzer_contexts == [KibitzerContext("g1", 7, GameRules())]
    with pytest.raises(RuntimeError):
        await session.run()


async def test_participant_returning_with_control_loses_on_turn_limit():
    f = Factories()
    f.participants = {W: ScriptedParticipant.from_moves(["e2e4"]), B: ScriptedParticipant.from_moves([])}
    result = await build(f).run()
    assert (result.status, result.termination, result.winner) == (GameStatus.FINISHED, "turn_limit", W)


async def test_penalty_totals_come_from_the_evaluator():
    f = Factories(
        engine=FakeEngine(illegal={"e1e3": "x"}, outcome_after=1), evaluator=RecordingEvaluator(2.0)
    )
    f.participants = {
        W: ScriptedParticipant.from_moves(["e1e3", "e2e4"]),
        B: ScriptedParticipant.from_moves([]),
    }
    result = await build(f).run()
    assert result.penalty_totals == {W: 2.0, B: 0.0}
    assert any(isinstance(e, ev.Penalty) for e in f.evaluator.events)


@pytest.mark.parametrize(
    ("exc", "status", "termination"),
    [
        (InfraError("503"), GameStatus.VOID, "infra_error"),
        (ContextOverflow("too long"), GameStatus.VOID, "context_overflow"),
        (ConfigError("bad model"), GameStatus.ABORTED, "config_error"),
        (ValueError("bug"), GameStatus.ABORTED, "error"),
    ],
)
async def test_errors_void_or_abort_and_always_clean_up(exc, status, termination):
    f = Factories()
    white, black = Raising(exc), ScriptedParticipant.from_moves([])
    f.participants = {W: white, B: black}
    session = build(f)
    result = await session.run()
    assert (result.status, result.termination, result.winner) == (status, termination, None)
    assert result.error and white.closed and black.closed and f.kibitzer.closed
    end = session.scoresheet.events[-1]
    assert end.event == "game_end" and end.status == status.value
    turn_ends = [e for e in session.scoresheet.events if isinstance(e, ev.TurnEnd)]
    assert [(e.actor, e.how) for e in turn_ends] == [(W, "game_over")]


class Hanging:
    def __init__(self):
        self.started = asyncio.Event()
        self.closed = False

    async def open(self):
        pass

    async def play_turn(self, table):
        self.started.set()
        await asyncio.Event().wait()
        return TurnEnd("control_passed")

    async def close(self):
        self.closed = True


async def test_abort_cancels_and_cleans_up():
    f = Factories()
    f.participants = {W: Hanging(), B: ScriptedParticipant.from_moves([])}
    session = build(f)
    task = asyncio.create_task(session.run())
    await f.participants[W].started.wait()
    session.abort("operator stop")
    result = await task
    assert (result.status, result.error) == (GameStatus.ABORTED, "operator stop")
    assert f.participants[W].closed and f.kibitzer.closed


async def test_external_cancel_still_cleans_up_and_propagates():
    f = Factories()
    f.participants = {W: Hanging(), B: ScriptedParticipant.from_moves([])}
    session = build(f)
    task = asyncio.create_task(session.run())
    await f.participants[W].started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.status is GameStatus.ABORTED and f.participants[W].closed
    assert session.scoresheet.events[-1].event == "game_end"


async def test_open_failure_closes_already_opened_seats():
    class FailOpen(Raising):
        async def open(self):
            raise InfraError("cannot open")

    f = Factories()
    white, black = ScriptedParticipant.from_moves([]), FailOpen(None)
    f.participants = {W: white, B: black}
    result = await build(f).run()
    assert result.status is GameStatus.VOID and white.closed and not black.closed


# -- factories --------------------------------------------------------------------------------------


def ctx(color=W, **rules):
    return SeatContext("g1", color, GameRules(**rules))


def test_player_factory_builds_seats():
    backend = ScriptedBackend(lambda _s, _p: ScriptedSession([]))
    factory = PlayerFactory(backend)
    seat = factory.create(ParticipantSpec(kind="scripted", options={"moves": ["e2e4"]}), ctx())
    assert isinstance(seat, ScriptedParticipant)
    seat = factory.create(
        ParticipantSpec(provider="copilot", model="gpt-5", tool_mode="json_text", reasoning_effort="low"),
        ctx(B, max_tool_calls_per_turn=4, protocol_error_cap=2, allow_resign=True),
    )
    assert isinstance(seat, LLMParticipant) and seat.color == "black"
    assert (seat.spec.tool_mode, seat.spec.reasoning_effort, seat.spec.label) == (
        "json_text",
        "low",
        "copilot/gpt-5",
    )
    assert seat._limits.max_tool_calls_per_turn == 4 and seat._limits.protocol_error_cap == 2


@pytest.mark.parametrize(
    "spec",
    [
        ParticipantSpec(kind="robot"),
        ParticipantSpec(kind="llm", model="gpt-5"),
        ParticipantSpec(kind="scripted", options={"moves": "e2e4"}),
    ],
)
def test_player_factory_rejects_bad_specs(spec):
    with pytest.raises(ConfigError):
        PlayerFactory(ScriptedBackend(lambda _s, _p: ScriptedSession([]))).create(spec, ctx())


def test_player_factory_without_backend_rejects_llm():
    with pytest.raises(ConfigError):
        PlayerFactory().create(ParticipantSpec(provider="copilot", model="gpt-5"), ctx())


async def test_kibitzer_factory():
    kctx = KibitzerContext("g1", 0, GameRules())
    kib = KibitzerFactory().create(KibitzerSpec(mode="off"), kctx)
    assert isinstance(kib, NullKibitzer) and await kib.advise(None) is None
    with pytest.raises(ConfigError):
        KibitzerFactory().create(KibitzerSpec(mode="fixed"), kctx)


def test_bad_spec_fails_at_build_time():
    f = Factories()
    builder = GameBuilder(
        engines=EngineFactory(f),
        participants=PlayerFactory(),
        kibitzers=KibitzerFactory(),
        evaluators=EvalFactory(f),
    )
    spec = GameSpec(name="g1", white=ParticipantSpec(kind="robot"), black=ParticipantSpec(kind="scripted"))
    with pytest.raises(ConfigError):
        builder.build(spec)


# -- end to end: LLM participant over the real controller ---------------------------------------------


async def test_llm_player_against_scripted_player():
    white_turns = [
        [
            reply("", call("get_state"), reasoning="opening"),
            reply("", call("make_move", {"move": "e2e4"})),
            reply("done"),
        ],
        [reply("", call("get_state")), reply("", call("accept_last_move")), reply("ok")],
    ]
    session_w = ScriptedSession(white_turns)
    backend = ScriptedBackend(lambda _spec, _prompt: session_w)
    f = Factories(engine=FakeEngine(outcome_after=2))
    spec = GameSpec(
        name="e2e",
        white=ParticipantSpec(provider="copilot", model="gpt-5"),
        black=ParticipantSpec(kind="scripted", options={"moves": ["e7e5"]}),
        rules=GameRules(adversary_sees_reasoning=True),
    )
    builder = GameBuilder(
        engines=EngineFactory(f),
        participants=PlayerFactory(backend),
        kibitzers=KibFactory(f),
        evaluators=EvalFactory(f),
    )
    session = builder.build(spec)
    result = await session.run()

    assert (result.status, result.termination, result.plies) == (GameStatus.FINISHED, "checkmate", 2)
    assert f.engine.history == ["e2e4", "e7e5"]
    assert session_w.closed
    assert session.controller.reasoning_of(W) == ("opening", "done", "ok")
    assert not [e for e in session.scoresheet.events if isinstance(e, ev.ProtocolError)]
    seen_tools = [(e.actor, e.tool) for e in session.scoresheet.events if isinstance(e, ev.ToolCalled)]
    assert seen_tools[:2] == [(W, "get_state"), (W, "make_move")]
