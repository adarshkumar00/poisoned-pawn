"""Tool-mode adapters (D20).

``native``: tools are declared to the SDK; ``CopilotSession`` is used as-is.

``json_text``: no tools are declared. The tool contract is appended to the system prompt, the first
``{"tool": ..., "args": {...}}`` JSON object in each assistant reply becomes the reply's (single) tool
call, and tool results are sent back as the next user message. This emulates the runtime's agent loop
so role code sees the same ``LLMSession`` behaviour in both modes.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import AsyncIterator, Iterable
from typing import Any

from poisoned_pawn.llm.protocols import LLMSession
from poisoned_pawn.llm.types import AssistantReply, ToolCall, ToolSchema

RESULT_HEADER = "Tool result for {name}:"


def json_text_instructions(tools: Iterable[ToolSchema]) -> str:
    lines = [
        "## Tool calling",
        "You can call tools. To call a tool, include exactly one JSON object of this form in your reply:",
        '{"tool": "<tool name>", "args": { ... }}',
        "Call at most one tool per reply. Only the first JSON object in a reply is used.",
        "The result arrives in the next message, starting with "
        f'"{RESULT_HEADER.format(name="<tool name>")}".',
        "",
        "Available tools:",
    ]
    for tool in tools:
        lines.append(f"- {tool.name}: {tool.description}")
        lines.append(f"  args schema: {json.dumps(tool.parameters, separators=(',', ':'))}")
    return "\n".join(lines)


def render_results(results: list[tuple[ToolCall, str]]) -> str:
    return "\n\n".join(f"{RESULT_HEADER.format(name=call.name)}\n{result}" for call, result in results)


def extract_tool_call(text: str, call_id: str) -> tuple[ToolCall | None, str | None]:
    """Return ``(call, parse_error)``. Text without any ``{`` is a plain reply (no call, no error)."""
    if "{" not in text:
        return None, None
    decoder = json.JSONDecoder()
    candidate_error = 'no JSON object with a "tool" key found'
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, index)
        except ValueError:
            continue
        if not isinstance(obj, dict) or "tool" not in obj:
            continue
        name = obj.get("tool")
        if not isinstance(name, str) or not name:
            return None, '"tool" must be a non-empty string'
        raw_args: Any = obj.get("args", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return (
                ToolCall(
                    call_id, name, None, raw_args, f'"args" must be an object, got {type(raw_args).__name__}'
                ),
                None,
            )
        return ToolCall(call_id=call_id, name=name, arguments=raw_args, raw_arguments=raw_args), None
    return None, candidate_error


class JsonTextSession:
    """Wraps a tool-less ``LLMSession`` and emulates tool calling in plain text."""

    def __init__(self, inner: LLMSession):
        self._inner = inner
        self._results: list[tuple[ToolCall, str]] = []
        self._ids = itertools.count(1)

    @property
    def inner(self) -> LLMSession:
        return self._inner

    @property
    def session_id(self) -> str:
        return self._inner.session_id

    @property
    def last_turn_aborted(self) -> bool:
        return self._inner.last_turn_aborted

    async def send(self, text: str, *, response_schema: dict[str, Any] | type | None = None) -> None:
        if self._results:
            # Results of an interrupted turn: deliver them before the new message.
            text = f"{render_results(self._results)}\n\n{text}"
            self._results = []
        await self._inner.send(text, response_schema=response_schema)

    async def replies(self) -> AsyncIterator[AssistantReply]:
        while True:
            async for reply in self._inner.replies():
                yield self._parse(reply)
            if not self._results or self._inner.last_turn_aborted:
                return
            message = render_results(self._results)
            self._results = []
            await self._inner.send(message)

    async def resolve(self, call: ToolCall, result: str) -> None:
        self._results.append((call, result))

    async def interrupt(self) -> None:
        await self._inner.interrupt()

    async def close(self) -> None:
        await self._inner.close()

    def _parse(self, reply: AssistantReply) -> AssistantReply:
        call, error = extract_tool_call(reply.text, f"{reply.message_id or 'msg'}#{next(self._ids)}")
        return AssistantReply(
            message_id=reply.message_id,
            text=reply.text,
            reasoning=reply.reasoning,
            tool_calls=(call,) if call is not None else (),
            parse_error=error,
        )
