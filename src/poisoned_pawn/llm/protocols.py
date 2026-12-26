"""Interfaces of the generic LLM layer. Role code (players/, adversary/) depends only on these."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol, runtime_checkable

from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import AssistantReply, ModelSpec, ToolCall, ToolSchema


@runtime_checkable
class LLMSession(Protocol):
    """One isolated conversation with one model. Handles one request at a time.

    Usage per turn::

        await session.send(text)
        async for reply in session.replies():      # ends when the session goes idle
            for call in reply.tool_calls:
                await session.resolve(call, result_json)

    Every tool call yielded must be resolved, otherwise the runtime waits forever (until the send
    timeout). Errors surface as ``LLMError`` subclasses from ``send`` or ``replies``.
    """

    @property
    def session_id(self) -> str: ...

    @property
    def last_turn_aborted(self) -> bool: ...

    async def send(self, text: str, *, response_schema: dict[str, Any] | type | None = None) -> None: ...

    def replies(self) -> AsyncIterator[AssistantReply]: ...

    async def resolve(self, call: ToolCall, result: str) -> None: ...

    async def interrupt(self) -> None:
        """Abort the in-flight request and wait until the session is idle again."""
        ...

    async def close(self) -> None: ...


@runtime_checkable
class LLMBackend(Protocol):
    """Process-wide factory for sessions; owns the single SDK client (D17)."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def open_session(
        self,
        spec: ModelSpec,
        *,
        system_prompt: str,
        tools: Sequence[ToolSchema] = (),
        transcript: Transcript | None = None,
        ephemeral: bool = False,
    ) -> LLMSession: ...
