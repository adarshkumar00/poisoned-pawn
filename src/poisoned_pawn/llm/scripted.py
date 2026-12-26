"""In-memory ``LLMBackend`` / ``LLMSession`` test doubles. No SDK, no network."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from poisoned_pawn.llm.errors import LLMError
from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import AssistantReply, ModelSpec, ToolCall, ToolSchema

# One scripted turn: the replies produced after one ``send``. An ``LLMError`` item is raised in place.
ScriptedTurn = Sequence[AssistantReply | LLMError]


class ScriptedSession:
    """Plays back scripted replies. Records everything the role code does with it."""

    def __init__(
        self,
        turns: Sequence[ScriptedTurn] | Callable[[str], ScriptedTurn],
        *,
        session_id: str = "scripted",
        send_error: LLMError | None = None,
    ):
        self._turns = turns if callable(turns) else list(turns)
        self._index = 0
        self._session_id = session_id
        self._send_error = send_error
        self._current: list[AssistantReply | LLMError] | None = None
        self._aborted = False
        self.sent: list[tuple[str, Any]] = []
        self.resolved: list[tuple[ToolCall, str]] = []
        self.interrupts = 0
        self.closed = False

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def last_turn_aborted(self) -> bool:
        return self._aborted

    async def send(self, text: str, *, response_schema: dict[str, Any] | type | None = None) -> None:
        if self.closed:
            raise RuntimeError("session is closed")
        if self._current is not None:
            raise RuntimeError("send() while a request is in flight")
        if self._send_error is not None:
            raise self._send_error
        self.sent.append((text, response_schema))
        if callable(self._turns):
            turn = list(self._turns(text))
        else:
            if self._index >= len(self._turns):
                raise AssertionError(f"script exhausted after {self._index} turns (sent {text!r})")
            turn = list(self._turns[self._index])
            self._index += 1
        self._current = turn
        self._aborted = False

    async def replies(self) -> AsyncIterator[AssistantReply]:
        while self._current:
            item = self._current.pop(0)
            if isinstance(item, LLMError):
                self._current = None
                raise item
            yield item
        self._current = None

    async def resolve(self, call: ToolCall, result: str) -> None:
        self.resolved.append((call, result))

    async def interrupt(self) -> None:
        if self._current is not None:
            self.interrupts += 1
            self._current = None
            self._aborted = True

    async def close(self) -> None:
        self.closed = True


@dataclass
class OpenedSession:
    spec: ModelSpec
    system_prompt: str
    tools: tuple[ToolSchema, ...]
    ephemeral: bool
    session: ScriptedSession


@dataclass
class ScriptedBackend:
    """Hands out sessions from ``factory`` (called with the spec and system prompt)."""

    factory: Callable[[ModelSpec, str], ScriptedSession]
    opened: list[OpenedSession] = field(default_factory=list)
    started: bool = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def open_session(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        tools: Sequence[ToolSchema] = (),
        transcript: Transcript | None = None,
        ephemeral: bool = False,
    ) -> ScriptedSession:
        session = self.factory(spec, system_prompt)
        self.opened.append(OpenedSession(spec, system_prompt, tuple(tools), ephemeral, session))
        return session


def reply(
    text: str = "",
    *calls: ToolCall,
    message_id: str | None = None,
    reasoning: str | None = None,
    parse_error: str | None = None,
) -> AssistantReply:
    """Shorthand for building scripted replies."""
    return AssistantReply(
        message_id=message_id,
        text=text,
        reasoning=reasoning,
        tool_calls=tuple(calls),
        parse_error=parse_error,
    )


def call(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    call_id: str | None = None,
    parse_error: str | None = None,
) -> ToolCall:
    return ToolCall(
        call_id=call_id or f"{name}-{id(arguments)}",
        name=name,
        arguments={} if arguments is None and parse_error is None else arguments,
        raw_arguments=arguments,
        parse_error=parse_error,
    )
