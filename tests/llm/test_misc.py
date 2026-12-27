import asyncio
import json

import pytest

from fake_sdk import AgentScript, FakeClient, Step, no_sleep
from poisoned_pawn.llm.backend import CopilotBackend
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow, InfraError, classify, classify_exception
from poisoned_pawn.llm.limiter import ProviderLimiter
from poisoned_pawn.llm.preflight import PING_TOKEN, preflight, require_preflight
from poisoned_pawn.llm.transcript import REDACTED, JsonlTranscript, redact
from poisoned_pawn.llm.types import LLMSettings, ModelSpec, ProviderKind, ProviderSpec


@pytest.mark.parametrize(
    ("kwargs", "cls"),
    [
        ({"message": "This model's maximum context length is 128000 tokens"}, ContextOverflow),
        ({"message": "prompt is too long"}, ContextOverflow),
        ({"message": "x", "error_code": "context_length_exceeded"}, ContextOverflow),
        ({"message": "Unauthorized", "status_code": 401}, ConfigError),
        ({"message": "model gpt-9 not found"}, ConfigError),
        ({"message": "rate limited", "status_code": 429}, InfraError),
        ({"message": "bad gateway", "status_code": 502}, InfraError),
        ({"message": None}, InfraError),
    ],
)
def test_classify(kwargs, cls):
    assert type(classify(**kwargs)) is cls


def test_classify_exception():
    assert isinstance(classify_exception(TimeoutError(), accepted=False), InfraError)
    err = classify_exception(ConnectionResetError(), accepted=False)
    assert isinstance(err, InfraError) and err.accepted is False
    original = ContextOverflow("x")
    assert classify_exception(original, accepted=True) is original


def test_redact_nested_secrets_but_not_token_counts():
    data = {
        "provider": {"api_key": "sk", "base_url": "u", "headers": {"Authorization": "Bearer x"}},
        "github_token": "ghp",
        "usage": {"output_tokens": 10, "input_tokens": 5},
        "list": [{"bearer_token": "b"}],
    }
    out = redact(data)
    assert out["provider"]["api_key"] == REDACTED
    assert out["provider"]["headers"]["Authorization"] == REDACTED
    assert out["github_token"] == REDACTED
    assert out["usage"] == {"output_tokens": 10, "input_tokens": 5}
    assert out["list"][0]["bearer_token"] == REDACTED


def test_jsonl_transcript(tmp_path):
    t = JsonlTranscript(tmp_path / "a" / "t.jsonl", game="g1", role="white")
    t.write("x", {"api_key": "sk", "n": 1})
    t.close()
    t.write("ignored", {})
    lines = (tmp_path / "a" / "t.jsonl").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["game"] == "g1" and record["payload"] == {"api_key": REDACTED, "n": 1}
    assert "sk" not in lines[0]


async def test_limiter_caps_per_provider_only():
    limiter = ProviderLimiter({"a": 1})
    await limiter.acquire("a")
    await limiter.acquire("b")  # uncapped
    waiter = asyncio.create_task(limiter.acquire("a"))
    await asyncio.sleep(0)
    assert not waiter.done()
    limiter.release("a")
    await asyncio.wait_for(waiter, 1)


def _backend(tmp_path, clients, final=PING_TOKEN):
    def factory(**options):
        c = FakeClient(**options)
        c.configure = lambda s: AgentScript([[Step("", [("p1", "ping", {})]), Step(final)]]).install(s)
        clients.append(c)
        return c

    return CopilotBackend(
        providers={
            "copilot": ProviderSpec("copilot", ProviderKind.COPILOT),
            "aifoundry": ProviderSpec(
                "aifoundry", ProviderKind.OPENAI, base_url="https://gw/v1", api_key="k"
            ),
        },
        github_token="t",
        base_directory=tmp_path,
        settings=LLMSettings(send_timeout_s=2),
        client_factory=factory,
        sleep=no_sleep,
    )


async def test_preflight_success_and_failures(tmp_path):
    clients = []
    backend = _backend(tmp_path, clients)
    await backend.start()
    seen = []

    async def http_get(url, headers):
        seen.append((url, headers))
        return 200, {"data": [{"id": "Qwen"}]}

    results = await preflight(
        backend,
        [ModelSpec("copilot", "gpt-5"), ModelSpec("copilot", "gpt-404"), ModelSpec("aifoundry", "Qwen")],
        http_get=http_get,
    )
    assert [r.ok for r in results] == [True, False, True], [r.error for r in results]
    assert "tool round trip ok" in results[0].checks
    assert "not available" in results[1].error
    assert seen == [("https://gw/v1/models", {"Authorization": "Bearer k"})]
    # every ping session was ephemeral and deleted
    assert len(clients[0].deleted) == 2


async def test_require_preflight_raises_on_bad_byok(tmp_path):
    backend = _backend(tmp_path, [])
    await backend.start()

    async def http_get(url, headers):
        return 401, None

    with pytest.raises(ConfigError, match="HTTP 401"):
        await require_preflight(backend, [ModelSpec("aifoundry", "Qwen")], http_get=http_get)


async def test_ping_fails_when_tool_result_does_not_reach_model(tmp_path):
    backend = _backend(tmp_path, [], final="done")
    await backend.start()
    results = await preflight(backend, [ModelSpec("copilot", "gpt-5")], do_ping=True)
    await backend.stop()
    assert not results[0].ok and "did not reach the model" in results[0].error
