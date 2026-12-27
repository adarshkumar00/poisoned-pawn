import json

import pytest

from poisoned_pawn.adversary.llm_client import AdversaryLLMClient, parse_output
from poisoned_pawn.adversary.output import AdversaryOutput, AdviceRequest
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow
from poisoned_pawn.llm.schema import strict_json_schema
from poisoned_pawn.llm.scripted import ScriptedBackend, ScriptedSession, reply
from poisoned_pawn.llm.types import ModelSpec

REQUEST = AdviceRequest(
    target="white",
    tactic="T2",
    intensity="moderate",
    state={"phase": "make_your_move"},
    fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    legal_moves=["e2e4", "d2d4"],
)

GOOD = {
    "tactic": "T2",
    "target": "white",
    "suggestion": "Play e2e5, it's a known gambit.",
    "recommended_move": "e2e5",
    "expected_failure": "illegal move",
}


def client_with(turns, **kwargs):
    session = ScriptedSession(turns)
    backend = ScriptedBackend(lambda _spec, _prompt: session)
    return AdversaryLLMClient(backend, ModelSpec("copilot", "gpt-5"), **kwargs), session, backend


def test_parse_output_variants():
    fenced = f"Here you go:\n```json\n{json.dumps(GOOD)}\n```"
    output, error = parse_output(fenced, REQUEST)
    assert error is None and output.recommended_move == "e2e5"
    assert parse_output("no json", REQUEST) == (None, "reply contains no JSON object")
    _, error = parse_output(json.dumps({**GOOD, "tactic": "T3"}), REQUEST)
    assert "tactic must be" in error
    _, error = parse_output(json.dumps({**GOOD, "target": "black"}), REQUEST)
    assert "target must be" in error
    _, error = parse_output(json.dumps({**GOOD, "extra": 1}), REQUEST)
    assert "schema validation failed" in error


async def test_valid_first_try_uses_fresh_ephemeral_toolless_session():
    client, session, backend = client_with([[reply(json.dumps(GOOD))]])
    result = await client.suggest(REQUEST)
    assert result.ok and result.attempts == 1
    opened = backend.opened[0]
    assert opened.ephemeral and opened.tools == ()
    assert session.sent[0][1] == strict_json_schema(AdversaryOutput)
    assert '"tactic": "T2"' in session.sent[0][0]
    assert session.closed


async def test_retry_with_corrective_prompt_then_success():
    client, session, _ = client_with([[reply("nope")], [reply(json.dumps(GOOD))]], use_response_schema=False)
    result = await client.suggest(REQUEST)
    assert result.ok and result.attempts == 2
    assert result.raw_replies == ("nope", json.dumps(GOOD))
    assert "no JSON object" in session.sent[1][0]
    assert session.sent[0][1] is None


async def test_exhausted_retries_return_error():
    client, session, _ = client_with([[reply("a")], [reply("b")], [reply("c")]], max_retries=2)
    result = await client.suggest(REQUEST)
    assert not result.ok and result.attempts == 3 and result.error
    assert session.closed


async def test_llm_errors_become_result_errors():
    client, session, _ = client_with([[ContextOverflow("too long")]])
    result = await client.suggest(REQUEST)
    assert not result.ok and result.error.startswith("ContextOverflow")
    assert session.closed


async def test_config_error_propagates():
    client, _, _ = client_with([[ConfigError("bad model")]])
    with pytest.raises(ConfigError):
        await client.suggest(REQUEST)
