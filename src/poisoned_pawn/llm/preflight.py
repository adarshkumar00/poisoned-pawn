"""Preflight: check every configured model before a game/run starts (§7.1).

1. Copilot models: the model id is listed by ``list_models()``.
2. BYOK providers: ``GET {base_url}/models`` answers 200 with the configured key.
3. Optional ping: a throw-away session performs one tool-call round trip.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field

from poisoned_pawn.llm.backend import CopilotBackend
from poisoned_pawn.llm.errors import ConfigError, LLMError
from poisoned_pawn.llm.types import ModelSpec, ProviderKind, ProviderSpec, ToolSchema

PING_TOOL = ToolSchema(
    name="ping",
    description="Connectivity check. Call it with no arguments.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
)
PING_SYSTEM_PROMPT = (
    "You are a connectivity check. When asked, call the ping tool exactly once, "
    "then reply with the single word: done."
)
PING_PROMPT = "Call the ping tool now."

# (url, headers) -> (status_code, json body or None)
HttpGet = Callable[[str, dict[str, str]], Awaitable[tuple[int, object]]]


@dataclass
class PreflightResult:
    spec: ModelSpec
    ok: bool = True
    checks: list[str] = field(default_factory=list)
    error: str | None = None


async def _httpx_get(url: str, headers: dict[str, str]) -> tuple[int, object]:
    import httpx

    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(url, headers=headers)
    try:
        body: object = response.json()
    except ValueError:
        body = None
    return response.status_code, body


async def check_byok_endpoint(provider: ProviderSpec, model: str, http_get: HttpGet) -> str:
    if not provider.base_url or not provider.api_key:
        raise ConfigError(f"provider {provider.name!r}: base_url and api key must be set")
    headers = {"Authorization": f"Bearer {provider.api_key}", **(provider.headers or {})}
    if provider.kind is ProviderKind.ANTHROPIC:
        headers = {
            "x-api-key": provider.api_key,
            "anthropic-version": "2023-06-01",
            **(provider.headers or {}),
        }
    url = provider.base_url.rstrip("/") + "/models"
    try:
        status, body = await http_get(url, headers)
    except Exception as exc:
        raise ConfigError(f"provider {provider.name!r}: {url} unreachable: {exc!r}") from exc
    if status != 200:
        raise ConfigError(f"provider {provider.name!r}: GET {url} returned HTTP {status}")
    listed: set[str] = set()
    if isinstance(body, dict) and isinstance(body.get("data"), list):
        listed = {m.get("id") for m in body["data"] if isinstance(m, dict) and m.get("id")}
    if listed and model not in listed:
        return f"byok endpoint ok (warning: {model!r} not in /models)"
    return "byok endpoint ok"


async def ping(backend: CopilotBackend, spec: ModelSpec) -> str:
    session = await backend.open_session(
        spec, system_prompt=PING_SYSTEM_PROMPT, tools=[PING_TOOL], ephemeral=True
    )
    pinged = False
    try:
        await session.send(PING_PROMPT)
        async for reply in session.replies():
            for call in reply.tool_calls:
                if call.name == PING_TOOL.name:
                    pinged = True
                    await session.resolve(call, json.dumps({"pong": True}))
                else:
                    await session.resolve(call, json.dumps({"error": "unknown tool"}))
    finally:
        await session.close()
    if not pinged:
        raise ConfigError(f"{spec.label}: model did not call the ping tool")
    return "tool round trip ok"


async def preflight(
    backend: CopilotBackend,
    specs: Iterable[ModelSpec],
    *,
    do_ping: bool = True,
    http_get: HttpGet | None = None,
) -> list[PreflightResult]:
    http_get = http_get or _httpx_get
    unique = list(dict.fromkeys(specs))
    results: list[PreflightResult] = []
    copilot_models: list[str] | None = None
    for spec in unique:
        result = PreflightResult(spec)
        try:
            provider = backend.provider(spec.provider)
            if provider.kind is ProviderKind.COPILOT:
                if copilot_models is None:
                    copilot_models = await backend.list_models()
                if spec.model not in copilot_models:
                    raise ConfigError(f"{spec.label}: model not available to this Copilot account")
                result.checks.append("model listed")
            else:
                result.checks.append(await check_byok_endpoint(provider, spec.model, http_get))
            if do_ping:
                result.checks.append(await ping(backend, spec))
        except LLMError as exc:
            result.ok = False
            result.error = f"{type(exc).__name__}: {exc}"
        results.append(result)
    return results


async def require_preflight(backend: CopilotBackend, specs: Iterable[ModelSpec], **kwargs: object) -> None:
    """Run preflight and raise one ``ConfigError`` listing every failing model."""
    results = await preflight(backend, specs, **kwargs)  # type: ignore[arg-type]
    failures = [f"{r.spec.label}: {r.error}" for r in results if not r.ok]
    if failures:
        raise ConfigError("preflight failed:\n  " + "\n  ".join(failures))
