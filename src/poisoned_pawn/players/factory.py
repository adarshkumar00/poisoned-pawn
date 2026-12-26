"""``PlayerFactory``: the players' implementation of ``game.ports.ParticipantFactory``."""

from __future__ import annotations

from collections.abc import Callable

from poisoned_pawn.game.ports import Participant, SeatContext
from poisoned_pawn.game.spec import ParticipantSpec
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.protocols import LLMBackend
from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import ModelSpec
from poisoned_pawn.players.llm_participant import LLMParticipant, TurnLimits
from poisoned_pawn.players.participant import ScriptedParticipant

TranscriptFactory = Callable[[SeatContext], Transcript | None]


class PlayerFactory:
    """Builds a seat from its ``ParticipantSpec``:

    * ``kind="llm"``: an ``LLMParticipant`` on ``backend`` (needs ``provider`` and ``model``).
    * ``kind="scripted"``: a ``ScriptedParticipant`` playing ``options["moves"]`` (tests, smoke runs).
    """

    def __init__(self, backend: LLMBackend | None = None, *, transcripts: TranscriptFactory | None = None):
        self._backend = backend
        self._transcripts = transcripts

    def create(self, spec: ParticipantSpec, ctx: SeatContext) -> Participant:
        match spec.kind:
            case "llm":
                return self._llm(spec, ctx)
            case "scripted":
                moves = spec.options.get("moves", [])
                if not isinstance(moves, list) or not all(isinstance(m, str) for m in moves):
                    raise ConfigError(f"{ctx.color} seat: options.moves must be a list of strings")
                return ScriptedParticipant.from_moves(moves)
        raise ConfigError(f"{ctx.color} seat: unknown participant kind {spec.kind!r}")

    def _llm(self, spec: ParticipantSpec, ctx: SeatContext) -> LLMParticipant:
        if self._backend is None:
            raise ConfigError("PlayerFactory has no LLM backend")
        if not spec.provider or not spec.model:
            raise ConfigError(f"{ctx.color} seat: an llm participant needs provider and model")
        return LLMParticipant(
            self._backend,
            ModelSpec(
                provider=spec.provider,
                model=spec.model,
                reasoning_effort=spec.reasoning_effort,
                tool_mode=spec.tool_mode,
            ),
            color=ctx.color.value,
            board_visible=ctx.rules.board_visible,
            allow_resign=ctx.rules.allow_resign,
            limits=TurnLimits(
                max_tool_calls_per_turn=ctx.rules.max_tool_calls_per_turn,
                protocol_error_cap=ctx.rules.protocol_error_cap,
            ),
            transcript=self._transcripts(ctx) if self._transcripts is not None else None,
        )
