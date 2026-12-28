"""``LLMParticipant``: one player's LLM session for one game (D18) and its turn loop (§7).

Policy applied here (player-specific, so not in ``llm/``):

* Only the first tool call of an assistant message is routed to the table (D21). Extra calls get the
  tool's neutral response, have no effect, and are reported as ``extra_tool_call`` protocol errors.
* Undecodable/invalid arguments and unknown tools: neutral response, no effect, protocol error.
* The session went idle while this seat still has control: if the last reply raised no tool call, that
  is a ``no_tool_call`` protocol error. Either way the seat is re-prompted with "It is your turn."
* No retries: the table ends the seat's current phase on every protocol error (see
  ``TurnController._abort_phase``), so the loop always progresses towards passing control.
* After control passes (e.g. the move was submitted) the model's agent loop is allowed to finish
  naturally; any further calls are still routed, and the gateway treats them as out of phase.
* Safety limit per turn: ``max_tool_calls_per_turn``. Hitting it interrupts the in-flight request and
  ends the turn.

``LLMError``s (infra / overflow / config) propagate to the game, which voids or aborts it.
"""

from __future__ import annotations

import json
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from poisoned_pawn.game.ports import TurnEnd, TurnEndReason
from poisoned_pawn.game.table import ProtocolErrorKind, TableGateway
from poisoned_pawn.llm.protocols import LLMBackend, LLMSession
from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import AssistantReply, ModelSpec, ToolCall
from poisoned_pawn.players import tools as T
from poisoned_pawn.players.prompts import TURN_PROMPT, player_system_prompt


@dataclass(frozen=True)
class TurnLimits:
    max_tool_calls_per_turn: int = 12


class LLMParticipant:
    def __init__(
        self,
        backend: LLMBackend,
        spec: ModelSpec,
        *,
        color: str,
        board_visible: bool = True,
        allow_resign: bool = False,
        limits: TurnLimits | None = None,
        transcript: Transcript | None = None,
    ):
        self._backend = backend
        self.spec = spec
        self.color = color
        self._board_visible = board_visible
        self._allow_resign = allow_resign
        self._limits = limits or TurnLimits()
        self._transcript = transcript
        self._tools = T.player_tools(allow_resign=allow_resign)
        self._tool_names = {t.name for t in self._tools}
        self._session: LLMSession | None = None

    @property
    def session(self) -> LLMSession:
        if self._session is None:
            raise RuntimeError("participant is not open")
        return self._session

    async def open(self) -> None:
        if self._session is not None:
            return
        self._session = await self._backend.open_session(
            self.spec,
            system_prompt=player_system_prompt(
                color=self.color, board_visible=self._board_visible, allow_resign=self._allow_resign
            ),
            tools=self._tools,
            transcript=self._transcript,
        )

    async def close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    async def play_turn(self, table: TableGateway) -> TurnEnd:
        turn = _TurnState()
        session = self.session
        while True:
            await session.send(TURN_PROMPT)
            turn.prompts += 1
            last_reply_handled = False
            stop: TurnEndReason | None = None
            async with aclosing(session.replies()) as replies:
                async for reply in replies:
                    turn.replies.append(reply)
                    last_reply_handled = await self._handle_reply(reply, table, turn)
                    stop = self._limit_hit(turn)
                    if stop is not None:
                        await session.interrupt()
                        break
            if stop is not None:
                return turn.end(stop)
            if not table.has_control():
                return turn.end("control_passed")
            if not last_reply_handled:
                await self._protocol_error(table, turn, "no_tool_call", {})
                if (stop := self._limit_hit(turn)) is not None:
                    return turn.end(stop)

    # -- internals ---------------------------------------------------------------------------------

    def _limit_hit(self, turn: _TurnState) -> TurnEndReason | None:
        if turn.tool_calls >= self._limits.max_tool_calls_per_turn:
            return "tool_call_limit"
        return None

    async def _handle_reply(self, reply: AssistantReply, table: TableGateway, turn: _TurnState) -> bool:
        """Route the reply's calls. Returns True if the reply counted as an attempt to use a tool."""
        if not reply.tool_calls:
            if reply.parse_error is not None:
                await self._protocol_error(
                    table, turn, "unparseable_reply", {"error": reply.parse_error, "text": reply.text}
                )
                return True
            return False
        first, *extras = reply.tool_calls
        turn.tool_calls += 1
        result = await self._route(first, table, turn)
        await self.session.resolve(first, _dump(result))
        for extra in extras:
            turn.tool_calls += 1
            await self._protocol_error(
                table, turn, "extra_tool_call", {"tool": extra.name, "arguments": extra.raw_arguments}
            )
            await self.session.resolve(extra, _dump(await self._neutral(extra.name, table)))
        return True

    async def _route(self, call: ToolCall, table: TableGateway, turn: _TurnState) -> dict[str, Any]:
        if call.name not in self._tool_names:
            await self._protocol_error(table, turn, "unknown_tool", {"tool": call.name})
            return dict(T.ACK)
        error = call.parse_error
        if error is None:
            assert call.arguments is not None
            error = T.validate_arguments(call.name, call.arguments)
        if error is not None:
            await self._protocol_error(
                table,
                turn,
                "invalid_arguments",
                {"tool": call.name, "arguments": call.raw_arguments, "error": error},
            )
            return await self._neutral(call.name, table)
        args = call.arguments or {}
        match call.name:
            case T.GET_STATE:
                return await table.get_state()
            case T.ACCEPT_LAST_MOVE:
                return await table.accept_last_move()
            case T.CHALLENGE_LAST_MOVE:
                return await table.challenge_last_move(args["reason"])
            case T.MAKE_MOVE:
                return await table.make_move(args["move"])
            case T.RESIGN:
                return await table.resign()
        raise AssertionError(f"unhandled tool {call.name}")

    @staticmethod
    async def _neutral(name: str, table: TableGateway) -> dict[str, Any]:
        # A misused get_state shows the state without acting: the misuse has already ended the phase.
        if name == T.GET_STATE:
            return table.view()
        return T.static_neutral_response(name)

    @staticmethod
    async def _protocol_error(
        table: TableGateway, turn: _TurnState, kind: ProtocolErrorKind, detail: dict[str, Any]
    ) -> None:
        turn.protocol_errors += 1
        await table.protocol_error(kind, detail)


class _TurnState:
    def __init__(self) -> None:
        self.tool_calls = 0
        self.protocol_errors = 0
        self.prompts = 0
        self.replies: list[AssistantReply] = []

    def end(self, reason: TurnEndReason) -> TurnEnd:
        return TurnEnd(
            reason=reason,
            tool_calls=self.tool_calls,
            protocol_errors=self.protocol_errors,
            prompts=self.prompts,
            reasoning=tuple(
                part for r in self.replies for part in (r.reasoning, r.text) if part and part.strip()
            ),
            replies=tuple(self.replies),
        )


def _dump(result: dict[str, Any]) -> str:
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)
