"""Fakes that mimic the Copilot SDK surface used by ``poisoned_pawn.llm`` (no network, no CLI).

``FakeSdkSession`` emits events through the ``on_event`` callback on the event loop, like the real SDK.
``AgentScript`` emulates the runtime agent loop: each step is one assistant message; after all of a
step's tool calls are answered the next step is emitted; a step without calls ends with ``session.idle``.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


def make_event(event_type: str, **data: Any) -> SimpleNamespace:
    payload = {"type": event_type, "data": data}
    return SimpleNamespace(
        type=SimpleNamespace(value=event_type), data=SimpleNamespace(**data), to_dict=lambda: payload
    )


@dataclass
class Step:
    content: str = ""
    calls: list[tuple[str, str, Any]] = field(default_factory=list)  # (tool_call_id, name, arguments)
    reasoning: str | None = None
    # extra events emitted right after the message (e.g. ("session.error", {...}))
    extra: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    request_before_message: bool = False
    skip_requests: bool = False


class FakeSdkSession:
    _ids = itertools.count(1)

    def __init__(self, on_event: Callable[[Any], None], session_id: str | None = None):
        self.on_event = on_event
        self.session_id = session_id or f"sdk-{next(self._ids)}"
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.results: list[Any] = []
        self.aborts = 0
        self.disconnected = False
        self.send_failures: list[BaseException] = []
        self.on_send: Callable[[FakeSdkSession, str], None] | None = None
        self.on_result: Callable[[FakeSdkSession, Any], None] | None = None
        self.idle_on_abort = True
        self.kwargs: dict[str, Any] = {}
        self.rpc = SimpleNamespace(tools=SimpleNamespace(handle_pending_tool_call=self._handle_pending))

    def emit(self, event_type: str, **data: Any) -> None:
        asyncio.get_running_loop().call_soon(self.on_event, make_event(event_type, **data))

    def emit_message(self, step: Step, message_id: str) -> None:
        requests = [
            SimpleNamespace(tool_call_id=cid, name=name, arguments=args) for cid, name, args in step.calls
        ]
        if step.request_before_message:
            self._emit_requests(step)
        self.emit(
            "assistant.message",
            content=step.content,
            message_id=message_id,
            reasoning_text=step.reasoning,
            tool_requests=requests or None,
        )
        for etype, data in step.extra:
            self.emit(etype, **data)
        if not step.request_before_message and not step.skip_requests:
            self._emit_requests(step)

    def _emit_requests(self, step: Step) -> None:
        for cid, name, args in step.calls:
            self.emit(
                "external_tool.requested",
                request_id=f"req-{cid}",
                tool_call_id=cid,
                tool_name=name,
                arguments=args,
                session_id=self.session_id,
            )

    async def send(self, text: str, **kwargs: Any) -> str:
        if self.send_failures:
            raise self.send_failures.pop(0)
        self.sent.append((text, kwargs))
        if self.on_send is not None:
            self.on_send(self, text)
        return f"msg-{len(self.sent)}"

    async def _handle_pending(self, request: Any) -> Any:
        self.results.append(request)
        if self.on_result is not None:
            self.on_result(self, request)
        return SimpleNamespace(success=True)

    async def abort(self) -> None:
        self.aborts += 1
        if self.idle_on_abort:
            self.emit("session.idle", aborted=True)

    async def disconnect(self) -> None:
        self.disconnected = True


class AgentScript:
    """Scripted runtime: ``turns[i]`` is the list of steps produced after the i-th ``send``."""

    def __init__(self, turns: list[list[Step]]):
        self.turns = turns
        self._turn = -1
        self._step = 0
        self._waiting: set[str] = set()
        self._msg = itertools.count(1)

    def install(self, sdk: FakeSdkSession) -> FakeSdkSession:
        sdk.on_send = self._on_send
        sdk.on_result = self._on_result
        return sdk

    def _on_send(self, sdk: FakeSdkSession, _text: str) -> None:
        self._turn += 1
        self._step = 0
        self._emit_step(sdk)

    def _on_result(self, sdk: FakeSdkSession, request: Any) -> None:
        self._waiting.discard(request.request_id)
        if not self._waiting:
            self._step += 1
            self._emit_step(sdk)

    def _emit_step(self, sdk: FakeSdkSession) -> None:
        steps = self.turns[self._turn]
        if self._step >= len(steps):
            sdk.emit("session.idle", aborted=False)
            return
        step = steps[self._step]
        sdk.emit_message(step, f"m{next(self._msg)}")
        if step.extra and any(t in ("session.error", "session.truncation") for t, _ in step.extra):
            return
        if step.calls and not step.skip_requests:
            self._waiting = {f"req-{cid}" for cid, _, _ in step.calls}
        else:
            self._step += 1
            self._emit_step(sdk)


class FakeClient:
    def __init__(self, **options: Any):
        self.options = options
        self.started = False
        self.stopped = False
        self.sessions: list[FakeSdkSession] = []
        self.deleted: list[str] = []
        self.models: list[str] = ["gpt-5", "claude-sonnet-4.5"]
        self.configure: Callable[[FakeSdkSession], None] | None = None
        self.create_failures: list[BaseException] = []

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def force_stop(self) -> None:
        self.stopped = True

    async def create_session(self, **kwargs: Any) -> FakeSdkSession:
        if self.create_failures:
            raise self.create_failures.pop(0)
        sdk = FakeSdkSession(kwargs["on_event"])
        sdk.kwargs = kwargs
        if self.configure is not None:
            self.configure(sdk)
        self.sessions.append(sdk)
        return sdk

    async def list_models(self) -> list[Any]:
        return [SimpleNamespace(id=m) for m in self.models]

    async def delete_session(self, session_id: str) -> None:
        self.deleted.append(session_id)


async def no_sleep(_delay: float) -> None:
    return None
