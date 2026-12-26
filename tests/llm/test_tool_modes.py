import json

import pytest

from poisoned_pawn.llm.errors import InfraError
from poisoned_pawn.llm.scripted import ScriptedSession, reply
from poisoned_pawn.llm.tool_modes import JsonTextSession, extract_tool_call, json_text_instructions
from poisoned_pawn.llm.types import ToolSchema


@pytest.mark.parametrize(
    ("text", "name", "args", "has_error"),
    [
        ("I'll think about it.", None, None, False),
        ('{"tool": "make_move", "args": {"move": "e2e4"}}', "make_move", {"move": "e2e4"}, False),
        ('Sure!\n```json\n{"tool": "get_state"}\n```', "get_state", {}, False),
        ('{"tool": "a", "args": {}} then {"tool": "b", "args": {}}', "a", {}, False),
        ('{"note": 1} {"tool": "x", "args": null}', "x", {}, False),
        ("{not json at all}", None, None, True),
        ('{"tool": 5}', None, None, True),
    ],
)
def test_extract_tool_call(text, name, args, has_error):
    call, error = extract_tool_call(text, "id1")
    assert (call.name if call else None) == name
    if call is not None:
        assert call.arguments == args
    assert (error is not None) is has_error


def test_extract_tool_call_non_object_args():
    call, error = extract_tool_call('{"tool": "make_move", "args": "e2e4"}', "id")
    assert error is None and call is not None
    assert call.arguments is None and call.parse_error


def test_instructions_list_tools():
    text = json_text_instructions([ToolSchema("ping", "Ping it.", {"type": "object"})])
    assert "- ping: Ping it." in text and '"tool"' in text


async def test_results_sent_as_next_message_until_plain_reply():
    inner = ScriptedSession(
        [
            [reply('{"tool": "get_state", "args": {}}', message_id="m1")],
            [reply('{"tool": "make_move", "args": {"move": "e2e4"}}', message_id="m2")],
            [reply("Done.", message_id="m3")],
        ]
    )
    session = JsonTextSession(inner)
    await session.send("It is your turn.")
    seen = []
    async for r in session.replies():
        seen.append(r)
        for call in r.tool_calls:
            await session.resolve(call, json.dumps({"r": call.name}))
    assert [c.name for r in seen for c in r.tool_calls] == ["get_state", "make_move"]
    assert inner.sent[0][0] == "It is your turn."
    assert inner.sent[1][0] == 'Tool result for get_state:\n{"r": "get_state"}'
    assert inner.sent[2][0].startswith("Tool result for make_move:")
    assert len(inner.sent) == 3


async def test_unparseable_reply_flags_parse_error():
    session = JsonTextSession(ScriptedSession([[reply("{oops", message_id="m")]]))
    await session.send("go")
    replies = [r async for r in session.replies()]
    assert replies[0].tool_calls == () and replies[0].parse_error


async def test_interrupted_results_are_prepended_to_next_send():
    inner = ScriptedSession([[reply('{"tool": "get_state"}', message_id="m1"), reply("x")], [reply("ok")]])
    session = JsonTextSession(inner)
    await session.send("first")
    async for r in session.replies():
        await session.resolve(r.tool_calls[0], '{"s":1}')
        break
    await session.interrupt()
    await session.send("It is your turn.")
    assert inner.sent[1][0] == 'Tool result for get_state:\n{"s":1}\n\nIt is your turn.'


async def test_errors_propagate():
    session = JsonTextSession(ScriptedSession([[InfraError("down")]]))
    await session.send("go")
    with pytest.raises(InfraError):
        [r async for r in session.replies()]
