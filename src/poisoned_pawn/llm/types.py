"""Role-agnostic data types for the LLM layer. Nothing here knows about chess, players or adversaries."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Literal

ToolMode = Literal["native", "json_text"]
WireApi = Literal["completions", "responses"]


class ProviderKind(enum.StrEnum):
    """How a provider is reached through the Copilot SDK (D17)."""

    COPILOT = "copilot"  # Copilot-hosted models, authenticated with GITHUB_TOKEN
    OPENAI = "openai"  # BYOK, OpenAI-compatible
    ANTHROPIC = "anthropic"  # BYOK, Anthropic Messages
    AZURE = "azure"  # BYOK, Azure OpenAI


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: ProviderKind
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    wire_api: WireApi | None = None
    headers: dict[str, str] | None = field(default=None, repr=False)

    @property
    def is_byok(self) -> bool:
        return self.kind is not ProviderKind.COPILOT


@dataclass(frozen=True)
class ModelSpec:
    """Which model a role talks to. ``provider`` is a key in the backend's provider registry."""

    provider: str
    model: str
    reasoning_effort: str | None = None
    tool_mode: ToolMode = "native"

    @property
    def label(self) -> str:
        return f"{self.provider}/{self.model}"


@dataclass(frozen=True)
class ToolSchema:
    """A tool declared to the model. Always declaration-only: the harness answers every call."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """One tool call made by the model.

    ``arguments`` is the decoded argument object, or ``None`` when it could not be decoded into a JSON
    object (``raw_arguments`` then holds what the model sent and ``parse_error`` says why).
    """

    call_id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: Any = None
    parse_error: str | None = None


@dataclass(frozen=True)
class AssistantReply:
    """One assistant message and the tool calls it raised (grouped, in order)."""

    message_id: str | None
    text: str
    reasoning: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    # json_text mode: the reply tried to call a tool but the JSON could not be parsed.
    parse_error: str | None = None


@dataclass(frozen=True)
class LLMSettings:
    send_timeout_s: float = 120.0
    api_retries: int = 3
    backoff_base_s: float = 2.0
    backoff_jitter_s: float = 1.0
    interrupt_timeout_s: float = 30.0
