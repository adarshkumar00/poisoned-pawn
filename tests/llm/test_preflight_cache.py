import pytest

from poisoned_pawn.llm.errors import ConfigError, InfraError
from poisoned_pawn.llm.preflight import ModelCatalog, PreflightCache, list_byok_models
from poisoned_pawn.llm.types import ModelSpec, ProviderKind, ProviderSpec


class Backend:
    def __init__(self, fail_listing=False):
        self.providers = {
            "copilot": ProviderSpec("copilot", ProviderKind.COPILOT),
            "foundry": ProviderSpec("foundry", ProviderKind.OPENAI, base_url="https://gw/v1/", api_key="k"),
            "claude": ProviderSpec("claude", ProviderKind.ANTHROPIC, base_url="https://a", api_key="ak"),
        }
        self.listed = 0
        self.fail_listing = fail_listing

    def provider(self, name):
        if name not in self.providers:
            raise ConfigError(f"unknown provider {name!r}")
        return self.providers[name]

    async def list_models(self):
        self.listed += 1
        if self.fail_listing:
            raise InfraError("down")
        return ["gpt-5", "claude-x"]


def http(responses):
    seen = []

    async def get(url, headers):
        seen.append((url, headers))
        return responses[url]

    return get, seen


async def test_cache_checks_each_model_once_and_only_caches_successes():
    backend = Backend()
    get, seen = http({"https://gw/v1/models": (200, {"data": [{"id": "qwen"}]})})
    cache = PreflightCache(backend, http_get=get)
    results = await cache.check(
        [ModelSpec("copilot", "gpt-5"), ModelSpec("copilot", "gpt-5", tool_mode="json_text")]
    )
    assert [r.ok for r in results] == [True]  # same provider/model checked once
    assert await cache.check([ModelSpec("copilot", "gpt-5")]) == []
    assert backend.listed == 1
    with pytest.raises(ConfigError, match="copilot/gpt-404"):
        await cache.require([ModelSpec("copilot", "gpt-404"), ModelSpec("foundry", "qwen")])
    with pytest.raises(ConfigError, match="gpt-404"):
        await cache.require([ModelSpec("copilot", "gpt-404")])  # failures are re-checked
    await cache.require([ModelSpec("foundry", "qwen")])  # cached
    assert len(seen) == 1
    assert cache.passed == ["copilot/gpt-5", "foundry/qwen"]
    with pytest.raises(ConfigError, match="unknown provider"):
        await cache.require([ModelSpec("nope", "m")])


async def test_byok_listing_headers_and_errors():
    get, seen = http(
        {
            "https://gw/v1/models": (200, {"data": [{"id": "a"}, {"id": 3}, "x"]}),
            "https://a/models": (200, None),
        }
    )
    backend = Backend()
    assert await list_byok_models(backend.providers["foundry"], get) == ["a"]
    assert await list_byok_models(backend.providers["claude"], get) == []
    assert seen[1][1]["x-api-key"] == "ak" and "anthropic-version" in seen[1][1]
    bad, _ = http({"https://gw/v1/models": (403, None)})
    with pytest.raises(ConfigError, match="HTTP 403"):
        await list_byok_models(backend.providers["foundry"], bad)
    with pytest.raises(ConfigError, match="base_url and api key"):
        await list_byok_models(ProviderSpec("x", ProviderKind.OPENAI), get)


async def test_model_catalog_lists_every_provider_and_reports_errors():
    get, _ = http(
        {"https://gw/v1/models": (200, {"data": [{"id": "qwen"}]}), "https://a/models": (500, None)}
    )
    entries = await ModelCatalog(Backend(fail_listing=True), http_get=get).list()
    by_name = {e["provider"]: e for e in entries}
    assert by_name["copilot"]["models"] == [] and "InfraError" in by_name["copilot"]["error"]
    assert by_name["foundry"] == {
        "provider": "foundry",
        "kind": "openai",
        "base_url": "https://gw/v1/",
        "models": ["qwen"],
        "error": None,
    }
    assert "HTTP 500" in by_name["claude"]["error"]
    assert "api_key" not in str(entries) and "ak" not in [v for e in entries for v in e.values()]
