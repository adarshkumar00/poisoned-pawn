"""``CopilotSession``: one isolated Copilot SDK session, adapted to the ``LLMSession`` protocol.

SDK events arrive on the event loop (the SDK dispatches callbacks with ``call_soon_threadsafe``) and are
queued; ``replies()`` turns them into ``AssistantReply`` items until ``session.idle``.

Tools are declaration-only: the runtime emits ``external_tool.requested`` (keyed by ``request_id``) and
waits until the harness answers through ``session.rpc.tools.handle_pending_tool_call``. The consumer
resolves calls by ``tool_call_id``; results that arrive before the matching request are buffered.
"""

from __future__ import annotations

import asyncio
import collections
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from poisoned_pawn.llm.errors import (
    ContextOverflow,
    InfraError,
    LLMError,
    classify,
    classify_exception,
)
from poisoned_pawn.llm.limiter import ProviderLimiter
from poisoned_pawn.llm.retry import Sleep, retry_unaccepted
from poisoned_pawn.llm.transcript import NullTranscript, Transcript
from poisoned_pawn.llm.types import AssistantReply, LLMSettings, ToolCall

# Grace window for an ``external_tool.requested`` that arrives before its ``assistant.message``.
ORPHAN_GRACE_S = 0.5

_OVERFLOW_EVENTS = {"session.truncation", "session.compaction_start"}

_IDLE, _BUSY, _BROKEN, _CLOSED = "idle", "busy", "broken", "closed"


def decode_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Normalise tool-call arguments to a dict. Returns ``(arguments, parse_error)``."""
    if raw is None or raw == "":
        return {}, None
    value = raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError as exc:
            return None, f"arguments are not valid JSON: {exc}"
    if not isinstance(value, dict):
        return None, f"arguments must be a JSON object, got {type(value).__name__}"
    return value, None


def make_tool_call(call_id: str, name: str, raw: Any) -> ToolCall:
    arguments, error = decode_arguments(raw)
    return ToolCall(call_id=call_id, name=name, arguments=arguments, raw_arguments=raw, parse_error=error)


def _event_type(event: Any) -> str:
    etype = getattr(event, "type", None)
    return getattr(etype, "value", etype) or ""


def _event_dict(event: Any) -> dict[str, Any]:
    to_dict = getattr(event, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:
            pass
    return {"type": _event_type(event), "repr": repr(event)}


class CopilotSession:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        settings: LLMSettings,
        limiter: ProviderLimiter | None = None,
        transcript: Transcript | None = None,
        on_close: Callable[[CopilotSession], Awaitable[None]] | None = None,
        sleep: Sleep = asyncio.sleep,
    ):
        self.provider = provider
        self.model = model
        self._settings = settings
        self._limiter = limiter or ProviderLimiter()
        self._transcript = transcript or NullTranscript()
        self._on_close = on_close
        self._sleep = sleep
        self._sdk: Any = None
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._lookahead: collections.deque[Any] = collections.deque()
        self._state = _IDLE
        self._broken_error: LLMError | None = None
        self._holding_slot = False
        self._deadline = 0.0
        self._last_aborted = False
        # per-turn tool-call bookkeeping, keyed by tool_call_id
        self._request_ids: dict[str, str] = {}
        self._buffered: dict[str, str] = {}
        self._yielded: set[str] = set()

    # -- wiring ------------------------------------------------------------------------------------

    def attach(self, sdk_session: Any) -> None:
        self._sdk = sdk_session

    def on_event(self, event: Any) -> None:
        """SDK event callback; runs on the event loop."""
        self._transcript.write("sdk_event", _event_dict(event))
        self._queue.put_nowait(event)

    @property
    def session_id(self) -> str:
        return getattr(self._sdk, "session_id", "") if self._sdk is not None else ""

    @property
    def last_turn_aborted(self) -> bool:
        return self._last_aborted

    @property
    def busy(self) -> bool:
        return self._state == _BUSY

    # -- LLMSession API ----------------------------------------------------------------------------

    async def send(self, text: str, *, response_schema: dict[str, Any] | type | None = None) -> None:
        self._ensure_usable()
        if self._state == _BUSY:
            raise RuntimeError("send() while a request is in flight; consume replies() or interrupt() first")
        self._drain_stale()
        await self._limiter.acquire(self.provider)
        self._holding_slot = True
        kwargs: dict[str, Any] = {}
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        try:
            await retry_unaccepted(
                lambda: self._sdk.send(text, **kwargs),
                self._settings,
                sleep=self._sleep,
                on_retry=lambda n, err, delay: self._transcript.write(
                    "harness_retry", {"attempt": n, "error": str(err), "delay_s": round(delay, 3)}
                ),
            )
        except BaseException:
            self._release_slot()
            raise
        self._request_ids.clear()
        self._buffered.clear()
        self._yielded.clear()
        self._last_aborted = False
        self._state = _BUSY
        self._deadline = self._now() + self._settings.send_timeout_s
        self._transcript.write("harness_send", {"text": text, "response_schema": response_schema is not None})

    async def replies(self) -> AsyncIterator[AssistantReply]:
        if self._state != _BUSY:
            self._ensure_usable()
            return
        try:
            while True:
                event = await self._next_event()
                etype = _event_type(event)
                if etype == "assistant.message":
                    yield self._message_reply(event.data)
                elif etype == "external_tool.requested":
                    async for reply in self._tool_request(event.data):
                        yield reply
                elif etype == "session.idle":
                    self._finish_turn(aborted=bool(getattr(event.data, "aborted", False)))
                    return
                else:
                    self._check_failure(event)
        except LLMError as err:
            self._fail(err)
            raise

    async def resolve(self, call: ToolCall, result: str) -> None:
        if self._state != _BUSY:
            return  # turn already over (e.g. interrupted); the runtime no longer waits for it
        request_id = self._request_ids.get(call.call_id)
        if request_id is None:
            self._buffered[call.call_id] = result
            return
        await self._deliver(call.call_id, request_id, result)

    async def interrupt(self) -> None:
        if self._state != _BUSY:
            return
        self._transcript.write("harness_interrupt", {})
        try:
            await self._sdk.abort()
        except Exception as exc:
            self._transcript.write("harness_error", {"op": "abort", "error": repr(exc)})
        deadline = self._now() + self._settings.interrupt_timeout_s
        try:
            while True:
                if self._lookahead:
                    event = self._lookahead.popleft()
                else:
                    remaining = deadline - self._now()
                    if remaining <= 0:
                        raise InfraError("session did not become idle after abort", accepted=True)
                    try:
                        event = await asyncio.wait_for(self._queue.get(), remaining)
                    except TimeoutError:
                        raise InfraError("session did not become idle after abort", accepted=True) from None
                if _event_type(event) == "session.idle":
                    self._finish_turn(aborted=True)
                    return
        except LLMError as err:
            self._fail(err)
            raise

    async def close(self) -> None:
        if self._state == _CLOSED:
            return
        self._state = _CLOSED
        self._release_slot()
        if self._sdk is not None:
            try:
                await self._sdk.disconnect()
            except Exception as exc:
                self._transcript.write("harness_error", {"op": "disconnect", "error": repr(exc)})
        self._transcript.write("harness_close", {"session_id": self.session_id})
        if self._on_close is not None:
            await self._on_close(self)

    # -- internals ---------------------------------------------------------------------------------

    def _now(self) -> float:
        return asyncio.get_running_loop().time()

    def _ensure_usable(self) -> None:
        if self._state == _CLOSED:
            raise RuntimeError("session is closed")
        if self._state == _BROKEN:
            assert self._broken_error is not None
            raise self._broken_error

    def _release_slot(self) -> None:
        if self._holding_slot:
            self._holding_slot = False
            self._limiter.release(self.provider)

    def _finish_turn(self, *, aborted: bool) -> None:
        self._last_aborted = aborted
        self._state = _IDLE
        self._buffered.clear()
        self._release_slot()

    def _fail(self, err: LLMError) -> None:
        if self._state in (_CLOSED, _BROKEN):
            return
        self._state = _BROKEN
        self._broken_error = err
        self._release_slot()
        self._transcript.write("harness_error", {"error_class": type(err).__name__, "error": str(err)})

    def _drain_stale(self) -> None:
        """Discard events left over from before this send (e.g. session start-up events)."""
        while self._lookahead or not self._queue.empty():
            event = self._lookahead.popleft() if self._lookahead else self._queue.get_nowait()
            if _event_type(event) == "session.error":
                err = self._error_from(event.data)
                self._fail(err)
                raise err

    async def _next_event(self, grace: float | None = None) -> Any | None:
        """Next event, or ``None`` if ``grace`` elapsed first. Raises ``InfraError`` on send timeout."""
        if self._lookahead:
            return self._lookahead.popleft()
        remaining = self._deadline - self._now()
        wait = remaining if grace is None else min(grace, remaining)
        if wait > 0:
            try:
                return await asyncio.wait_for(self._queue.get(), wait)
            except TimeoutError:
                if grace is not None and self._deadline - self._now() > 0:
                    return None
        try:
            await self._sdk.abort()
        except Exception:
            pass
        raise InfraError(f"no idle within send_timeout_s={self._settings.send_timeout_s}", accepted=True)

    def _message_reply(self, data: Any) -> AssistantReply:
        calls: list[ToolCall] = []
        for req in getattr(data, "tool_requests", None) or []:
            call_id = req.tool_call_id
            if call_id in self._yielded:
                continue
            self._yielded.add(call_id)
            calls.append(make_tool_call(call_id, req.name, req.arguments))
        return AssistantReply(
            message_id=getattr(data, "message_id", None),
            text=getattr(data, "content", None) or "",
            reasoning=getattr(data, "reasoning_text", None),
            tool_calls=tuple(calls),
        )

    async def _tool_request(self, data: Any) -> AsyncIterator[AssistantReply]:
        """Record the request id; flush a buffered result; group orphans (request before message)."""
        orphans: list[Any] = []
        await self._register_request(data, orphans)
        if not orphans:
            return
        while True:
            event = await self._next_event(grace=ORPHAN_GRACE_S)
            if event is None:
                break
            etype = _event_type(event)
            if etype == "external_tool.requested":
                await self._register_request(event.data, orphans)
                continue
            if etype == "assistant.message":
                reply = self._message_reply(event.data)
                orphans = [o for o in orphans if o.tool_call_id not in self._yielded]
                yield reply
                if not orphans:
                    return
                continue
            self._lookahead.appendleft(event)
            break
        calls = []
        for o in orphans:
            self._yielded.add(o.tool_call_id)
            calls.append(make_tool_call(o.tool_call_id, o.tool_name, o.arguments))
        yield AssistantReply(message_id=None, text="", tool_calls=tuple(calls))

    async def _register_request(self, data: Any, orphans: list[Any]) -> None:
        call_id = data.tool_call_id
        self._request_ids[call_id] = data.request_id
        if call_id in self._buffered:
            await self._deliver(call_id, data.request_id, self._buffered.pop(call_id))
        elif call_id not in self._yielded:
            orphans.append(data)

    async def _deliver(self, call_id: str, request_id: str, result: str) -> None:
        from copilot.generated.rpc import HandlePendingToolCallRequest

        self._transcript.write("harness_tool_result", {"tool_call_id": call_id, "result": result})
        try:
            await self._sdk.rpc.tools.handle_pending_tool_call(
                HandlePendingToolCallRequest(request_id=request_id, result=result)
            )
        except Exception as exc:
            err = classify_exception(exc, accepted=True)
            self._fail(err)
            raise err from exc

    def _check_failure(self, event: Any) -> None:
        etype = _event_type(event)
        if etype == "session.error":
            raise self._error_from(event.data)
        if etype in _OVERFLOW_EVENTS:
            raise ContextOverflow(f"runtime emitted {etype}: conversation exceeds the context window")
        if etype == "assistant.usage" and getattr(event.data, "finish_reason", None) == "length":
            raise InfraError("model reply truncated (finish_reason=length)", accepted=True)

    @staticmethod
    def _error_from(data: Any) -> LLMError:
        return classify(
            getattr(data, "message", None),
            status_code=getattr(data, "status_code", None),
            error_type=getattr(data, "error_type", None),
            error_code=getattr(data, "error_code", None),
            accepted=True,
        )
