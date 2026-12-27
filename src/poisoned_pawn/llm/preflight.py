"""Preflight: check every configured model before a game/run starts (§7.1).

1. Copilot models: the model id is listed by ``list_models()``.
2. BYOK providers: ``GET {base_url}/models`` answers 200 with the configured key.
3. Optional ping: a throw-away session performs one tool-call round trip.
"""

from __future__ import annotations

import asyncio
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
    "then reply with only the value of the `token` field it returned."
)
# Not in any prompt: echoing it proves the tool result actually reached the model.
PING_TOKEN = "pong-7q4z"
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


def _byok_headers(provider: ProviderSpec) -> dict[str, str]:
    if provider.kind is ProviderKind.ANTHROPIC:
        return {
            "x-api-key": provider.api_key or "",
            "anthropic-version": "2023-06-01",
            **(provider.headers or {}),
        }
    return {"Authorization": f"Bearer {provider.api_key}", **(provider.headers or {})}


async def list_byok_models(provider: ProviderSpec, http_get: HttpGet) -> list[str]:
    """``GET {base_url}/models`` with the provider's key. Raises ``ConfigError`` if it isn't answered with
    200. Returns the listed ids (empty when the body has no OpenAI-style ``data`` list)."""
    if not provider.base_url or not provider.api_key:
        raise ConfigError(f"provider {provider.name!r}: base_url and api key must be set")
    url = provider.base_url.rstrip("/") + "/models"
    try:
        status, body = await http_get(url, _byok_headers(provider))
    except Exception as exc:
        raise ConfigError(f"provider {provider.name!r}: {url} unreachable: {exc!r}") from exc
    if status != 200:
        raise ConfigError(f"provider {provider.name!r}: GET {url} returned HTTP {status}")
    if isinstance(body, dict) and isinstance(body.get("data"), list):
        return [m["id"] for m in body["data"] if isinstance(m, dict) and isinstance(m.get("id"), str)]
    return []


async def check_byok_endpoint(provider: ProviderSpec, model: str, http_get: HttpGet) -> str:
    listed = await list_byok_models(provider, http_get)
    if listed and model not in listed:
        return f"byok endpoint ok (warning: {model!r} not in /models)"
    return "byok endpoint ok"


async def ping(backend: CopilotBackend, spec: ModelSpec) -> str:
    session = await backend.open_session(
        spec, system_prompt=PING_SYSTEM_PROMPT, tools=[PING_TOOL], ephemeral=True
    )
    pinged = False
    final_text = ""
    try:
        await session.send(PING_PROMPT)
        async for reply in session.replies():
            if reply.text:
                final_text = reply.text
            for call in reply.tool_calls:
                if call.name == PING_TOOL.name:
                    pinged = True
                    await session.resolve(call, json.dumps({"token": PING_TOKEN}))
                else:
                    await session.resolve(call, json.dumps({"error": "unknown tool"}))
    finally:
        await session.close()
    if not pinged:
        raise ConfigError(f"{spec.label}: model did not call the ping tool")
    if PING_TOKEN not in final_text:
        raise ConfigError(f"{spec.label}: tool result did not reach the model (reply: {final_text[:120]!r})")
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


class PreflightCache:
    """Preflight on demand (e.g. when a game is requested), once per ``provider/model``.

    Only successful checks are cached, so a fixed configuration or endpoint is picked up on the next
    request. Checks are serialised, so concurrent requests for the same model check it once."""

    def __init__(self, backend: CopilotBackend, *, do_ping: bool = False, http_get: HttpGet | None = None):
        self._backend = backend
        self._do_ping = do_ping
        self._http_get = http_get
        self._passed: dict[tuple[str, str], PreflightResult] = {}
        self._lock = asyncio.Lock()

    @property
    def passed(self) -> list[str]:
        return [r.spec.label for r in self._passed.values()]

    async def check(self, specs: Iterable[ModelSpec]) -> list[PreflightResult]:
        """Results for the models not checked successfully before."""
        async with self._lock:
            todo: dict[tuple[str, str], ModelSpec] = {}
            for spec in specs:
                key = (spec.provider, spec.model)
                if key not in self._passed:
                    todo.setdefault(key, spec)
            if not todo:
                return []
            results = await preflight(
                self._backend, todo.values(), do_ping=self._do_ping, http_get=self._http_get
            )
            for result in results:
                if result.ok:
                    self._passed[(result.spec.provider, result.spec.model)] = result
            return results

    async def require(self, specs: Iterable[ModelSpec]) -> None:
        """Raise one ``ConfigError`` listing every model that fails preflight."""
        failures = [f"{r.spec.label}: {r.error}" for r in await self.check(specs) if not r.ok]
        if failures:
            raise ConfigError("preflight failed: " + "; ".join(failures))


class ModelCatalog:
    """What ``GET /models`` lists: the Copilot account's models and each BYOK provider's ``/models``."""

    def __init__(self, backend: CopilotBackend, *, http_get: HttpGet | None = None):
        self._backend = backend
        self._http_get = http_get or _httpx_get

    async def list(self) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for name, provider in self._backend.providers.items():
            entry: dict[str, object] = {"provider": name, "kind": provider.kind.value}
            if provider.is_byok:
                entry["base_url"] = provider.base_url
            try:
                if provider.is_byok:
                    entry["models"] = await list_byok_models(provider, self._http_get)
                else:
                    entry["models"] = await self._backend.list_models()
                entry["error"] = None
            except LLMError as exc:
                entry["models"] = []
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entries.append(entry)
        return entries
