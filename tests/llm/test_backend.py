import json

import pytest

from fake_sdk import AgentScript, FakeClient, Step, no_sleep
from poisoned_pawn.llm.backend import CopilotBackend, build_session_kwargs, scrubbed_env
from poisoned_pawn.llm.errors import ConfigError, InfraError
from poisoned_pawn.llm.session import CopilotSession
from poisoned_pawn.llm.tool_modes import JsonTextSession
from poisoned_pawn.llm.types import LLMSettings, ModelSpec, ProviderKind, ProviderSpec, ToolSchema

COPILOT = ProviderSpec(name="copilot", kind=ProviderKind.COPILOT)
FOUNDRY = ProviderSpec(
    name="aifoundry",
    kind=ProviderKind.OPENAI,
    base_url="https://gw/v1",
    api_key="sk-secret",
    wire_api="completions",
)
TOOL = ToolSchema("get_state", "state", {"type": "object", "properties": {}})


def make_backend(tmp_path, *, token="ghp_file", clients=None):
    def factory(**options):
        client = FakeClient(**options)
        if clients is not None:
            clients.append(client)
        return client

    return CopilotBackend(
        providers={"copilot": COPILOT, "aifoundry": FOUNDRY},
        github_token=token,
        base_directory=tmp_path / ".sdk",
        settings=LLMSettings(send_timeout_s=2, api_retries=2),
        client_factory=factory,
        sleep=no_sleep,
    )


async def test_client_options_empty_mode_and_scrubbed_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "ambient")
    monkeypatch.setenv("GITHUB_TOKEN", "ambient")
    clients = []
    backend = make_backend(tmp_path, clients=clients)
    await backend.start()
    opts = clients[0].options
    assert opts["mode"] == "empty"
    assert opts["github_token"] == "ghp_file"
    assert opts["use_logged_in_user"] is False
    assert "GH_TOKEN" not in opts["env"] and "GITHUB_TOKEN" not in opts["env"]
    assert (tmp_path / ".sdk").is_dir()
    await backend.stop()
    assert clients[0].stopped


def test_scrubbed_env_removes_credentials():
    env = scrubbed_env(
        {"PATH": "/bin", "GH_TOKEN": "a", "COPILOT_GITHUB_TOKEN": "b", "AIFOUNDRY_API_KEY": "c"}
    )
    assert env == {"PATH": "/bin"}


def test_build_session_kwargs_native_copilot():
    spec = ModelSpec("copilot", "gpt-5", reasoning_effort="high")
    kwargs = build_session_kwargs(spec, COPILOT, system_prompt="SYS", tools=[TOOL], on_event=print)
    assert kwargs["model"] == "gpt-5"
    assert kwargs["system_message"] == {"mode": "replace", "content": "SYS"}
    assert kwargs["infinite_sessions"] == {"enabled": False}
    assert kwargs["reasoning_effort"] == "high"
    assert [t.name for t in kwargs["tools"]] == ["get_state"]
    assert kwargs["tools"][0].handler is None  # declaration-only
    assert kwargs["available_tools"].to_list() == ["custom:get_state"]
    assert "provider" not in kwargs
    assert kwargs["tools"][0].skip_permission is True
    from copilot.generated.session_events import PermissionRequestCustomTool

    handler = kwargs["on_permission_request"]
    assert type(handler(None, None)).__name__ == "PermissionDecisionReject"
    ours = PermissionRequestCustomTool(tool_description="d", tool_name="get_state")
    other = PermissionRequestCustomTool(tool_description="d", tool_name="bash")
    assert type(handler(ours, {})).__name__ == "PermissionDecisionApproveOnce"
    assert type(handler(other, {})).__name__ == "PermissionDecisionReject"


def test_build_session_kwargs_byok_without_tools():
    spec = ModelSpec("aifoundry", "Qwen/Qwen-latest")
    kwargs = build_session_kwargs(spec, FOUNDRY, system_prompt="S", tools=[], on_event=print)
    assert kwargs["available_tools"] == []
    assert "tools" not in kwargs and "reasoning_effort" not in kwargs
    assert kwargs["provider"] == {
        "type": "openai",
        "base_url": "https://gw/v1",
        "api_key": "sk-secret",
        "wire_api": "completions",
    }


def test_byok_without_key_is_config_error():
    spec = ModelSpec("aifoundry", "q")
    broken = ProviderSpec(name="aifoundry", kind=ProviderKind.OPENAI, base_url="https://gw/v1")
    with pytest.raises(ConfigError):
        build_session_kwargs(spec, broken, system_prompt="S", tools=[], on_event=print)


async def test_open_session_requires_token_for_copilot(tmp_path):
    backend = make_backend(tmp_path, token=None)
    await backend.start()
    with pytest.raises(ConfigError, match="GITHUB_TOKEN"):
        await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S")
    # BYOK still works without a GitHub token
    session = await backend.open_session(ModelSpec("aifoundry", "q"), system_prompt="S")
    assert isinstance(session, CopilotSession)


async def test_unknown_provider_and_tool_mode(tmp_path):
    backend = make_backend(tmp_path)
    await backend.start()
    with pytest.raises(ConfigError, match="unknown provider"):
        await backend.open_session(ModelSpec("nope", "m"), system_prompt="S")
    with pytest.raises(ConfigError, match="tool_mode"):
        await backend.open_session(ModelSpec("copilot", "m", tool_mode="xml"), system_prompt="S")  # type: ignore[arg-type]


async def test_many_concurrent_sessions_and_ephemeral_delete(tmp_path):
    clients = []
    backend = make_backend(tmp_path, clients=clients)
    await backend.start()
    persistent = [
        await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S") for _ in range(3)
    ]
    ephemeral = await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S", ephemeral=True)
    assert backend.live_session_count == 4
    assert len({s.session_id for s in [*persistent, ephemeral]}) == 4
    await ephemeral.close()
    await persistent[0].close()
    assert clients[0].deleted == [ephemeral.session_id]
    assert backend.live_session_count == 2
    await backend.stop()
    assert backend.live_session_count == 0
    assert all(s.disconnected for s in clients[0].sessions)


async def test_create_session_retries_infra_then_fails(tmp_path):
    clients = []
    backend = make_backend(tmp_path, clients=clients)
    await backend.start()
    clients[0].create_failures = [ConnectionError("a")]
    await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S")
    clients[0].create_failures = [ConnectionError("b")] * 3
    with pytest.raises(InfraError):
        await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S")


async def test_json_text_mode_declares_no_tools_and_extends_prompt(tmp_path):
    clients = []
    backend = make_backend(tmp_path, clients=clients)
    await backend.start()
    session = await backend.open_session(
        ModelSpec("copilot", "gpt-5", tool_mode="json_text"), system_prompt="BASE", tools=[TOOL]
    )
    assert isinstance(session, JsonTextSession)
    kwargs = clients[0].sessions[0].kwargs
    assert "tools" not in kwargs and kwargs["available_tools"] == []
    content = kwargs["system_message"]["content"]
    assert content.startswith("BASE") and '"tool"' in content and "get_state" in content


async def test_end_to_end_tool_loop_through_backend(tmp_path):
    clients = []
    backend = make_backend(tmp_path, clients=clients)
    await backend.start()
    clients[0].configure = AgentScript([[Step("", [("c1", "get_state", {})]), Step("bye")]]).install
    session = await backend.open_session(ModelSpec("copilot", "gpt-5"), system_prompt="S", tools=[TOOL])
    await session.send("It is your turn.")
    texts = []
    async for reply in session.replies():
        texts.append(reply.text)
        for call in reply.tool_calls:
            await session.resolve(call, json.dumps({"phase": "make_your_move"}))
    assert texts == ["", "bye"]
    assert clients[0].sessions[0].results[0].request_id == "req-c1"
