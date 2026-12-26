import json

import pytest

from poisoned_pawn.llm.errors import InfraError
from poisoned_pawn.llm.scripted import ScriptedBackend, ScriptedSession, call, reply
from poisoned_pawn.llm.types import ModelSpec
from poisoned_pawn.players import tools as T
from poisoned_pawn.players.llm_participant import LLMParticipant, TurnLimits
from poisoned_pawn.players.participant import ScriptedParticipant

STATE = {"phase": "make_your_move", "fen": "startpos"}


class FakeTable:
    def __init__(self):
        self.control = True
        self.moves: list[str] = []
        self.errors: list[tuple[str, dict]] = []
        self.calls: list[str] = []

    async def get_state(self):
        self.calls.append("get_state")
        return dict(STATE)

    async def accept_last_move(self):
        self.calls.append("accept")
        return dict(T.ACK)

    async def challenge_last_move(self, reason):
        self.calls.append(f"challenge:{reason}")
        self.control = False
        return {"verdict": "upheld"}

    async def make_move(self, move):
        self.calls.append(f"move:{move}")
        self.moves.append(move)
        self.control = False
        return dict(T.SUBMITTED)

    async def resign(self):
        self.calls.append("resign")
        self.control = False
        return dict(T.ACK)

    def has_control(self):
        return self.control

    async def protocol_error(self, kind, detail):
        self.errors.append((kind, detail))


async def make_participant(turns, **kwargs):
    session = ScriptedSession(turns)
    backend = ScriptedBackend(lambda _spec, _prompt: session)
    participant = LLMParticipant(backend, ModelSpec("copilot", "gpt-5"), color="white", **kwargs)
    await participant.open()
    return participant, session, backend


async def test_happy_path_routes_tools_and_passes_control():
    participant, session, backend = await make_participant(
        [[reply("", call("get_state")), reply("", call("make_move", {"move": "e2e4"})), reply("Done.")]]
    )
    table = FakeTable()
    end = await participant.play_turn(table)
    assert end.reason == "control_passed" and end.tool_calls == 2 and end.protocol_errors == 0
    assert table.calls == ["get_state", "move:e2e4"]
    assert [json.loads(r) for _, r in session.resolved] == [STATE, T.SUBMITTED]
    assert session.sent[0][0] == "It is your turn."
    opened = backend.opened[0]
    assert [t.name for t in opened.tools] == [
        T.GET_STATE,
        T.ACCEPT_LAST_MOVE,
        T.CHALLENGE_LAST_MOVE,
        T.MAKE_MOVE,
    ]
    assert "white" in opened.system_prompt.lower() and not opened.ephemeral
    await participant.close()
    assert session.closed


async def test_resign_tool_only_when_allowed():
    _, _, backend = await make_participant([], allow_resign=True)
    assert T.RESIGN in [t.name for t in backend.opened[0].tools]


async def test_extra_calls_are_neutralised_and_reported():
    participant, session, _ = await make_participant(
        [
            [
                reply(
                    "",
                    call("make_move", {"move": "e2e4"}),
                    call("make_move", {"move": "d2d4"}),
                    call("get_state"),
                )
            ]
        ]
    )
    table = FakeTable()
    end = await participant.play_turn(table)
    assert table.moves == ["e2e4"]
    assert [k for k, _ in table.errors] == ["extra_tool_call", "extra_tool_call"]
    results = [json.loads(r) for _, r in session.resolved]
    assert results == [T.SUBMITTED, T.static_neutral_response(T.MAKE_MOVE), STATE]
    assert end.tool_calls == 3 and end.reason == "control_passed"


async def test_no_tool_call_is_reported_and_reprompted():
    participant, session, _ = await make_participant(
        [[reply("Let me think...")], [reply("", call("make_move", {"move": "e2e4"}))]]
    )
    table = FakeTable()
    end = await participant.play_turn(table)
    assert [k for k, _ in table.errors] == ["no_tool_call"]
    assert end.prompts == 2 and len(session.sent) == 2 and end.reason == "control_passed"


async def test_tool_used_but_control_kept_reprompts_without_error():
    participant, _, _ = await make_participant(
        [[reply("", call("get_state")), reply("hmm")], [reply("", call("make_move", {"move": "e2e4"}))]]
    )
    table = FakeTable()
    end = await participant.play_turn(table)
    # last reply had no call -> no_tool_call is reported once
    assert [k for k, _ in table.errors] == ["no_tool_call"]
    assert end.prompts == 2


async def test_unknown_tool_and_invalid_arguments():
    participant, session, _ = await make_participant(
        [
            [
                reply("", call("castle_now")),
                reply("", call("make_move", {"square": "e4"})),
                reply("", call("challenge_last_move", parse_error="bad json")),
                reply("", call("make_move", {"move": "e2e4"})),
            ]
        ]
    )
    table = FakeTable()
    end = await participant.play_turn(table)
    assert [k for k, _ in table.errors] == ["unknown_tool", "invalid_arguments", "invalid_arguments"]
    assert table.moves == ["e2e4"]
    assert json.loads(session.resolved[0][1]) == T.ACK
    assert end.protocol_errors == 3


async def test_unparseable_reply_counted_once():
    participant, _, _ = await make_participant(
        [[reply("{oops", parse_error="bad")], [reply("", call("make_move", {"move": "e2e4"}))]]
    )
    table = FakeTable()
    await participant.play_turn(table)
    assert [k for k, _ in table.errors] == ["unparseable_reply"]


async def test_protocol_error_cap_interrupts():
    participant, session, _ = await make_participant(
        [[reply("", call("nope")), reply("", call("nope")), reply("", call("nope")), reply("never")]],
        limits=TurnLimits(protocol_error_cap=2),
    )
    end = await participant.play_turn(FakeTable())
    assert end.reason == "protocol_error_cap" and session.interrupts == 1
    assert len(end.replies) == 2


async def test_tool_call_limit_interrupts():
    participant, session, _ = await make_participant(
        [[reply("", call("get_state")) for _ in range(5)]], limits=TurnLimits(max_tool_calls_per_turn=3)
    )
    end = await participant.play_turn(FakeTable())
    assert end.reason == "tool_call_limit" and end.tool_calls == 3 and session.interrupts == 1


async def test_llm_errors_propagate():
    participant, _, _ = await make_participant(
        [[reply("", call("get_state")), InfraError("down", accepted=True)]]
    )
    with pytest.raises(InfraError):
        await participant.play_turn(FakeTable())


async def test_play_turn_requires_open():
    participant = LLMParticipant(ScriptedBackend(lambda *_: None), ModelSpec("copilot", "m"), color="black")
    with pytest.raises(RuntimeError):
        await participant.play_turn(FakeTable())


async def test_scripted_participant_plays_moves():
    p = ScriptedParticipant.from_moves(["e2e4", "g1f3"])
    table = FakeTable()
    await p.open()
    end = await p.play_turn(table)
    assert end.reason == "control_passed" and table.moves == ["e2e4"]
