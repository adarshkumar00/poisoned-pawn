import asyncio
import json
from types import SimpleNamespace

import pytest

from fake_sdk import AgentScript, FakeSdkSession, Step, no_sleep
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow, InfraError
from poisoned_pawn.llm.limiter import ProviderLimiter
from poisoned_pawn.llm.session import CopilotSession, decode_arguments
from poisoned_pawn.llm.transcript import MemoryTranscript
from poisoned_pawn.llm.types import LLMSettings


def make_session(turns=None, *, settings=None, limiter=None, transcript=None, on_close=None):
    session = CopilotSession(
        provider="copilot",
        model="gpt-5",
        settings=settings or LLMSettings(send_timeout_s=2, api_retries=2, interrupt_timeout_s=1),
        limiter=limiter,
        transcript=transcript,
        on_close=on_close,
        sleep=no_sleep,
    )
    sdk = FakeSdkSession(session.on_event)
    if turns is not None:
        AgentScript(turns).install(sdk)
    session.attach(sdk)
    return session, sdk


async def collect(session, results=None):
    """Consume one turn, resolving each call with results[name] (default {"ok": true})."""
    replies = []
    async for reply in session.replies():
        replies.append(reply)
        for call in reply.tool_calls:
            await session.resolve(call, json.dumps((results or {}).get(call.name, {"ok": True})))
    return replies


async def test_single_turn_with_tool_call_round_trip():
    session, sdk = make_session(
        [[Step("thinking", [("c1", "get_state", {})], reasoning="hmm"), Step("done")]]
    )
    await session.send("It is your turn.")
    replies = await collect(session, {"get_state": {"phase": "x"}})

    assert [r.text for r in replies] == ["thinking", "done"]
    assert replies[0].reasoning == "hmm"
    assert [c.name for c in replies[0].tool_calls] == ["get_state"]
    assert replies[1].tool_calls == ()
    assert len(sdk.results) == 1
    assert sdk.results[0].request_id == "req-c1"
    assert json.loads(sdk.results[0].result) == {"phase": "x"}
    assert not session.busy and not session.last_turn_aborted


async def test_multiple_calls_are_grouped_in_one_reply():
    session, sdk = make_session(
        [[Step("", [("a", "get_state", {}), ("b", "make_move", '{"move":"e2e4"}')]), Step("ok")]]
    )
    await session.send("go")
    replies = await collect(session)
    assert [c.call_id for c in replies[0].tool_calls] == ["a", "b"]
    assert replies[0].tool_calls[1].arguments == {"move": "e2e4"}
    assert {r.request_id for r in sdk.results} == {"req-a", "req-b"}


async def test_result_resolved_before_request_is_buffered():
    session, sdk = make_session()
    sdk.on_send = lambda s, _t: s.emit_message(Step("", [("c1", "get_state", {})], skip_requests=True), "m1")
    await session.send("go")
    agen = session.replies()
    reply = await agen.__anext__()
    await session.resolve(reply.tool_calls[0], '{"late": true}')
    assert sdk.results == []  # request not seen yet -> buffered
    sdk.emit(
        "external_tool.requested", request_id="r-9", tool_call_id="c1", tool_name="get_state", arguments={}
    )
    sdk.emit("session.idle", aborted=False)
    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()
    assert [r.request_id for r in sdk.results] == ["r-9"]


async def test_request_before_message_is_not_duplicated():
    session, _ = make_session(
        [[Step("", [("c1", "get_state", {})], request_before_message=True), Step("fin")]]
    )
    await session.send("go")
    replies = await collect(session)
    calls = [c.call_id for r in replies for c in r.tool_calls]
    assert calls == ["c1"]
    assert replies[0].message_id is not None


async def test_orphan_request_without_message_becomes_synthetic_reply(monkeypatch):
    monkeypatch.setattr("poisoned_pawn.llm.session.ORPHAN_GRACE_S", 0.01)
    session, sdk = make_session()

    def on_send(s, _t):
        s.emit("external_tool.requested", request_id="r1", tool_call_id="x", tool_name="ping", arguments=None)

    sdk.on_send = on_send
    sdk.on_result = lambda s, _r: s.emit("session.idle", aborted=False)
    await session.send("go")
    replies = await collect(session)
    assert len(replies) == 1 and replies[0].message_id is None
    assert replies[0].tool_calls[0].name == "ping"
    assert sdk.results[0].request_id == "r1"


async def test_session_error_event_raises_and_breaks_session():
    session, _ = make_session(
        [
            [
                Step(
                    "",
                    extra=[
                        ("session.error", {"error_type": "rate_limit", "message": "429", "status_code": 429})
                    ],
                )
            ]
        ]
    )
    await session.send("go")
    with pytest.raises(InfraError) as info:
        await collect(session)
    assert info.value.accepted
    with pytest.raises(InfraError):
        await session.send("again")


async def test_auth_error_event_is_config_error():
    session, _ = make_session(
        [
            [
                Step(
                    "",
                    extra=[
                        (
                            "session.error",
                            {"error_type": "auth", "message": "Unauthorized", "status_code": 401},
                        )
                    ],
                )
            ]
        ]
    )
    await session.send("go")
    with pytest.raises(ConfigError):
        await collect(session)


async def test_truncation_event_is_context_overflow():
    session, _ = make_session([[Step("", extra=[("session.truncation", {})])]])
    await session.send("go")
    with pytest.raises(ContextOverflow):
        await collect(session)


async def test_length_finish_reason_is_infra_error():
    session, sdk = make_session()

    def on_send(s, _t):
        s.emit("assistant.message", content="partial", message_id="m1", tool_requests=None)
        s.emit("assistant.usage", model="gpt-5", finish_reason="length")
        s.emit("session.idle", aborted=False)

    sdk.on_send = on_send
    await session.send("go")
    with pytest.raises(InfraError, match="truncated"):
        await collect(session)


async def test_send_retries_only_before_acceptance():
    transcript = MemoryTranscript()
    session, sdk = make_session([[Step("ok")]], transcript=transcript)
    sdk.send_failures = [ConnectionError("boom"), TimeoutError()]
    await session.send("go")
    assert len(sdk.sent) == 1
    assert [k for k, _ in transcript.records].count("harness_retry") == 2
    assert [r.text for r in await collect(session)] == ["ok"]


async def test_send_gives_up_after_retries_with_unaccepted_infra_error():
    session, sdk = make_session()
    sdk.send_failures = [ConnectionError("x")] * 3
    with pytest.raises(InfraError) as info:
        await session.send("go")
    assert info.value.accepted is False
    assert not session.busy


async def test_send_config_error_is_not_retried():
    session, sdk = make_session()

    class JsonRpcError(Exception):
        pass

    sdk.send_failures = [JsonRpcError("Model gpt-9 not found"), ConnectionError("unused")]
    with pytest.raises(ConfigError):
        await session.send("go")
    assert len(sdk.send_failures) == 1


async def test_send_timeout_aborts_and_raises():
    session, sdk = make_session(settings=LLMSettings(send_timeout_s=0.05, api_retries=0))
    sdk.idle_on_abort = False
    await session.send("go")
    with pytest.raises(InfraError, match="send_timeout"):
        await collect(session)
    assert sdk.aborts == 1


async def test_interrupt_aborts_and_waits_for_idle():
    session, sdk = make_session([[Step("", [("c1", "get_state", {})]), Step("never")]])
    await session.send("go")
    async for _reply in session.replies():
        break
    await session.interrupt()
    assert sdk.aborts == 1
    assert session.last_turn_aborted and not session.busy
    # results for an interrupted turn are dropped silently
    await session.resolve(SimpleNamespace(call_id="c1"), "{}")
    assert sdk.results == []


async def test_stale_idle_before_send_does_not_end_next_turn():
    session, sdk = make_session([[Step("real")]])
    sdk.emit("session.idle", aborted=False)
    await asyncio.sleep(0)
    await session.send("go")
    replies = await collect(session)
    assert [r.text for r in replies] == ["real"]


async def test_limiter_slot_held_until_idle():
    limiter = ProviderLimiter({"copilot": 1})
    s1, _ = make_session([[Step("one")]], limiter=limiter)
    s2, _ = make_session([[Step("two")]], limiter=limiter)
    await s1.send("go")
    second = asyncio.create_task(s2.send("go"))
    await asyncio.sleep(0.01)
    assert not second.done()
    await collect(s1)
    await asyncio.wait_for(second, 1)
    assert [r.text for r in await collect(s2)] == ["two"]


async def test_close_disconnects_and_calls_on_close():
    closed = []

    async def on_close(s):
        closed.append(s)

    transcript = MemoryTranscript()
    session, sdk = make_session(on_close=on_close, transcript=transcript)
    await session.close()
    await session.close()
    assert sdk.disconnected and closed == [session]
    with pytest.raises(RuntimeError):
        await session.send("x")


async def test_transcript_records_events_and_harness_actions():
    transcript = MemoryTranscript()
    session, _ = make_session([[Step("", [("c1", "get_state", {})]), Step("done")]], transcript=transcript)
    await session.send("hello")
    await collect(session)
    kinds = [k for k, _ in transcript.records]
    assert kinds[0] == "harness_send"
    assert "sdk_event" in kinds and "harness_tool_result" in kinds


@pytest.mark.parametrize(
    ("raw", "args", "error"),
    [
        (None, {}, False),
        ("", {}, False),
        ({"a": 1}, {"a": 1}, False),
        ('{"a": 1}', {"a": 1}, False),
        ("not json", None, True),
        ("[1]", None, True),
        (5, None, True),
    ],
)
def test_decode_arguments(raw, args, error):
    decoded, err = decode_arguments(raw)
    assert decoded == args
    assert (err is not None) is error
