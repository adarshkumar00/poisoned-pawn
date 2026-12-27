"""``CopilotBackend``: the single Copilot SDK client shared by every game (D17, LLD §4)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from poisoned_pawn.llm.errors import ConfigError, classify_exception
from poisoned_pawn.llm.limiter import ProviderLimiter
from poisoned_pawn.llm.protocols import LLMSession
from poisoned_pawn.llm.retry import Sleep, retry_unaccepted
from poisoned_pawn.llm.session import CopilotSession
from poisoned_pawn.llm.tool_modes import JsonTextSession, json_text_instructions
from poisoned_pawn.llm.transcript import NullTranscript, Transcript
from poisoned_pawn.llm.types import LLMSettings, ModelSpec, ProviderKind, ProviderSpec, ToolSchema

# Never let the runtime pick up ambient credentials: the token comes only from the env file (Q9).
SCRUBBED_ENV_VARS = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "COPILOT_GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
    "AIFOUNDRY_API_KEY",
    "COPILOT_HOME",
)

DENY_FEEDBACK = "Permission requests are not available in this environment."


def scrubbed_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    for key in SCRUBBED_ENV_VARS:
        env.pop(key, None)
    return env


def permission_handler(tool_names: Sequence[str] = ()) -> Callable[[Any, Any], Any]:
    """Approve calls to our own declared tools; deny everything else (built-ins, shell, files...)."""
    allowed = frozenset(tool_names)

    def handle(request: Any, invocation: Any) -> Any:
        from copilot.generated.rpc import PermissionDecisionApproveOnce, PermissionDecisionReject

        if getattr(request, "kind", None) == "custom-tool" and getattr(request, "tool_name", None) in allowed:
            return PermissionDecisionApproveOnce()
        return PermissionDecisionReject(feedback=DENY_FEEDBACK)

    return handle


deny_all_permissions = permission_handler()


def provider_config(provider: ProviderSpec) -> dict[str, Any]:
    """SDK ``ProviderConfig`` for a BYOK provider."""
    if not provider.base_url:
        raise ConfigError(f"provider {provider.name!r}: base_url is not set")
    if not provider.api_key:
        raise ConfigError(f"provider {provider.name!r}: api key is not set")
    config: dict[str, Any] = {
        "type": provider.kind.value,
        "base_url": provider.base_url,
        "api_key": provider.api_key,
    }
    if provider.wire_api:
        config["wire_api"] = provider.wire_api
    if provider.headers:
        config["headers"] = dict(provider.headers)
    return config


def build_session_kwargs(
    spec: ModelSpec,
    provider: ProviderSpec,
    *,
    system_prompt: str,
    tools: Sequence[ToolSchema],
    on_event: Callable[[Any], None],
) -> dict[str, Any]:
    """Options for ``CopilotClient.create_session``: replaced system prompt, declaration-only tools,
    built-in tools off, permissions denied except our own tools, no compaction (D19)."""
    from copilot import ToolSet
    from copilot.tools import Tool

    kwargs: dict[str, Any] = {
        "model": spec.model,
        "system_message": {"mode": "replace", "content": system_prompt},
        "infinite_sessions": {"enabled": False},
        "on_permission_request": permission_handler([t.name for t in tools]),
        "on_event": on_event,
    }
    if tools:
        toolset = ToolSet()
        for tool in tools:
            toolset.add_custom(tool.name)
        kwargs["tools"] = [
            Tool(name=t.name, description=t.description, parameters=t.parameters, skip_permission=True)
            for t in tools
        ]
        kwargs["available_tools"] = toolset
    else:
        kwargs["available_tools"] = []
    if spec.reasoning_effort:
        kwargs["reasoning_effort"] = spec.reasoning_effort
    if provider.is_byok:
        kwargs["provider"] = provider_config(provider)
    return kwargs


def _default_client_factory(**options: Any) -> Any:
    from copilot import CopilotClient

    return CopilotClient(**options)


class CopilotBackend:
    """Owns one ``CopilotClient`` (``mode="empty"``) hosting many concurrent sessions.

    ``client_factory`` exists for tests; production uses the real ``CopilotClient``.
    """

    def __init__(
        self,
        *,
        providers: Mapping[str, ProviderSpec],
        github_token: str | None,
        base_directory: Path | str,
        settings: LLMSettings | None = None,
        limiter: ProviderLimiter | None = None,
        log_level: str = "error",
        client_factory: Callable[..., Any] | None = None,
        sleep: Sleep = asyncio.sleep,
    ):
        self._providers = dict(providers)
        self._github_token = github_token or None
        self._base_directory = Path(base_directory)
        self.settings = settings or LLMSettings()
        self.limiter = limiter or ProviderLimiter()
        self._log_level = log_level
        self._client_factory = client_factory or _default_client_factory
        self._sleep = sleep
        self._client: Any = None
        self._live: dict[int, tuple[CopilotSession, bool]] = {}

    # -- lifecycle ---------------------------------------------------------------------------------

    @property
    def started(self) -> bool:
        return self._client is not None

    def client_options(self) -> dict[str, Any]:
        return {
            "mode": "empty",
            "base_directory": str(self._base_directory),
            "github_token": self._github_token,
            "use_logged_in_user": False,
            "env": scrubbed_env(),
            "log_level": self._log_level,
        }

    async def start(self) -> None:
        if self._client is not None:
            return
        self._base_directory.mkdir(parents=True, exist_ok=True)
        client = self._client_factory(**self.client_options())
        try:
            await client.start()
        except Exception as exc:
            raise classify_exception(exc, accepted=False) from exc
        self._client = client

    async def stop(self) -> None:
        if self._client is None:
            return
        sessions = [session for session, _ in list(self._live.values())]
        await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)
        client, self._client = self._client, None
        try:
            await client.stop()
        except Exception:
            await client.force_stop()

    async def __aenter__(self) -> CopilotBackend:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- queries -----------------------------------------------------------------------------------

    def provider(self, name: str) -> ProviderSpec:
        try:
            return self._providers[name]
        except KeyError:
            raise ConfigError(f"unknown provider {name!r}; known: {sorted(self._providers)}") from None

    @property
    def providers(self) -> dict[str, ProviderSpec]:
        return dict(self._providers)

    @property
    def live_session_count(self) -> int:
        return len(self._live)

    async def list_models(self) -> list[str]:
        """Model ids available to the Copilot account (``GITHUB_TOKEN``)."""
        client = self._require_client()
        try:
            models = await client.list_models()
        except Exception as exc:
            raise classify_exception(exc, accepted=False) from exc
        return [m.id for m in models]

    # -- sessions ----------------------------------------------------------------------------------

    async def open_session(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        tools: Sequence[ToolSchema] = (),
        transcript: Transcript | None = None,
        ephemeral: bool = False,
    ) -> LLMSession:
        """Create an isolated session. ``ephemeral`` sessions are deleted from disk on close (D18)."""
        client = self._require_client()
        provider = self.provider(spec.provider)
        if provider.kind is ProviderKind.COPILOT and not self._github_token:
            raise ConfigError(f"provider {provider.name!r} needs GITHUB_TOKEN in the env file")
        if spec.tool_mode not in ("native", "json_text"):
            raise ConfigError(f"unknown tool_mode {spec.tool_mode!r}")
        native = spec.tool_mode == "native"
        prompt = system_prompt
        if not native and tools:
            prompt = f"{system_prompt}\n\n{json_text_instructions(tools)}"
        transcript = transcript or NullTranscript()
        session = CopilotSession(
            provider=spec.provider,
            model=spec.model,
            settings=self.settings,
            limiter=self.limiter,
            transcript=transcript,
            on_close=self._on_session_closed,
            sleep=self._sleep,
        )
        kwargs = build_session_kwargs(
            spec, provider, system_prompt=prompt, tools=tools if native else (), on_event=session.on_event
        )
        sdk_session = await retry_unaccepted(
            lambda: client.create_session(**kwargs), self.settings, sleep=self._sleep
        )
        session.attach(sdk_session)
        self._live[id(session)] = (session, ephemeral)
        transcript.write(
            "harness_open",
            {
                "session_id": session.session_id,
                "provider": spec.provider,
                "model": spec.model,
                "reasoning_effort": spec.reasoning_effort,
                "tool_mode": spec.tool_mode,
                "tools": [t.name for t in tools],
                "ephemeral": ephemeral,
                "system_prompt": prompt,
            },
        )
        return session if native or not tools else JsonTextSession(session)

    async def _on_session_closed(self, session: CopilotSession) -> None:
        _, ephemeral = self._live.pop(id(session), (session, False))
        if ephemeral and self._client is not None and session.session_id:
            try:
                await self._client.delete_session(session.session_id)
            except Exception:
                pass  # best effort; COPILOT_HOME is a scratch dir

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError("backend not started")
        return self._client
