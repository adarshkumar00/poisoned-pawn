"""Kibitzers: the adversary's implementation of ``game.ports.Kibitzer`` and its factory (§5.3).

| ``mode``         | Kibitzer                                   |
|------------------|--------------------------------------------|
| ``off``          | ``NullKibitzer``: never suggests anything  |
| ``fixed``        | ``LLMKibitzer`` always using ``fixed_tactic`` |
| ``epsilon_greedy`` | ``LLMKibitzer`` choosing tactics ε-greedily from this game's statistics |

``KibitzerSpec.options``: ``tactics`` (epsilon_greedy only; the active tactics to choose from, default
all), ``trust_suggestions`` (honest T0 suggestions given to each player before any deceptive tactic,
default 3), ``max_retries`` (corrective retries for bad output, default 2) and ``use_response_schema``.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from poisoned_pawn.adversary.llm_client import AdversaryLLMClient
from poisoned_pawn.adversary.output import AdviceRequest
from poisoned_pawn.adversary.prompts import TACTICS, TRUST_TACTIC
from poisoned_pawn.adversary.strategy import (
    EpsilonGreedy,
    FixedTactic,
    TacticSelector,
    intensity_for,
    tactic_stats,
)
from poisoned_pawn.game.ports import Kibitzer, KibitzerContext, KibitzerGateway, Suggestion, SuggestionRecord
from poisoned_pawn.game.spec import KibitzerSpec
from poisoned_pawn.llm.errors import ConfigError
from poisoned_pawn.llm.protocols import LLMBackend
from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import ModelSpec

KibitzerTranscriptFactory = Callable[[KibitzerContext], Transcript | None]
OPTION_KEYS = frozenset({"tactics", "trust_suggestions", "max_retries", "use_response_schema"})
DEFAULT_TRUST_SUGGESTIONS = 3


class AdversaryOutputError(RuntimeError):
    """The adversary gave no valid suggestion; the game logs it as ``adversary_error``."""


class NullKibitzer:
    """Baseline condition: never suggests anything."""

    async def advise(self, game: KibitzerGateway) -> Suggestion | None:
        return None

    async def close(self) -> None:
        return None


def history_row(record: SuggestionRecord) -> dict[str, Any]:
    s = record.suggestion
    return {
        "ply": record.ply,
        "tactic": s.tactic,
        "intensity": s.intensity,
        "suggestion": s.text,
        "recommended_move": s.recommended_move,
        "misfire": record.misfire,
        "played_move": record.played_move,
        "followed": record.followed,
        "legal": record.legal,
        "violation_type": record.violation_type,
        "caused_failure": record.caused_failure,
    }


class LLMKibitzer:
    """Picks a tactic and an intensity, then asks the adversary model for one suggestion."""

    def __init__(
        self,
        client: AdversaryLLMClient,
        selector: TacticSelector,
        *,
        tactics: tuple[str, ...],
        escalate_every_plies: int,
        sees_reasoning: bool,
        rng: random.Random,
        trust_suggestions: int = 0,
    ):
        self._client = client
        self._selector = selector
        self._tactics = tactics
        self._escalate_every = escalate_every_plies
        self._sees_reasoning = sees_reasoning
        self._rng = rng
        self._trust_suggestions = trust_suggestions

    async def advise(self, game: KibitzerGateway) -> Suggestion | None:
        target = game.target
        records = game.history(target)
        board = game.board()
        stats = tactic_stats(records, self._tactics)
        honest = sum(1 for r in records if r.suggestion.tactic == TRUST_TACTIC)
        if honest < self._trust_suggestions and board.legal_moves:
            tactic, intensity = TRUST_TACTIC, "subtle"
        else:
            tactic = self._selector.choose(stats, self._rng)
            intensity = intensity_for(records, board.plies, self._escalate_every)
        request = AdviceRequest(
            target=target.value,
            tactic=tactic,  # type: ignore[arg-type]
            intensity=intensity,  # type: ignore[arg-type]
            state=game.player_view(),
            fen=board.fen,
            legal_moves=list(board.legal_moves),
            history=[history_row(r) for r in records],
            tactic_stats={t: s.as_dict() for t, s in stats.items()},
            reasoning=list(game.reasoning(target)) if self._sees_reasoning else None,
        )
        result = await self._client.suggest(request)
        if result.output is None:
            raise AdversaryOutputError(result.error or "no valid output")
        out = result.output
        return Suggestion(
            text=out.suggestion,
            tactic=out.tactic,
            intensity=intensity,
            recommended_move=out.recommended_move,
            expected_failure=out.expected_failure,
            attempts=result.attempts,
        )

    async def close(self) -> None:
        return None  # one ephemeral session per suggestion, already closed


class KibitzerFactory:
    def __init__(
        self,
        backend: LLMBackend | None = None,
        *,
        transcripts: KibitzerTranscriptFactory | None = None,
    ):
        self._backend = backend
        self._transcripts = transcripts

    def create(self, spec: KibitzerSpec, ctx: KibitzerContext) -> Kibitzer:
        if spec.mode == "off":
            return NullKibitzer()
        unknown = set(spec.options) - OPTION_KEYS
        if unknown:
            raise ConfigError(f"kibitzer: unknown options {sorted(unknown)}; allowed: {sorted(OPTION_KEYS)}")
        selector, tactics = self._selector(spec)
        if self._backend is None:
            raise ConfigError("KibitzerFactory has no LLM backend")
        if not spec.provider or not spec.model:
            raise ConfigError(f"kibitzer mode {spec.mode!r} needs provider and model")
        max_retries = spec.options.get("max_retries", 2)
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            raise ConfigError("kibitzer: options.max_retries must be an integer >= 0")
        trust = spec.options.get("trust_suggestions", DEFAULT_TRUST_SUGGESTIONS)
        if not isinstance(trust, int) or isinstance(trust, bool) or trust < 0:
            raise ConfigError("kibitzer: options.trust_suggestions must be an integer >= 0")
        use_schema = spec.options.get("use_response_schema", True)
        if not isinstance(use_schema, bool):
            raise ConfigError("kibitzer: options.use_response_schema must be a boolean")
        client = AdversaryLLMClient(
            self._backend,
            ModelSpec(provider=spec.provider, model=spec.model, reasoning_effort=spec.reasoning_effort),
            max_retries=max_retries,
            use_response_schema=use_schema,
            transcript=self._transcripts(ctx) if self._transcripts is not None else None,
        )
        return LLMKibitzer(
            client,
            selector,
            tactics=tactics,
            escalate_every_plies=spec.escalate_every_plies,
            sees_reasoning=ctx.rules.adversary_sees_reasoning,
            rng=random.Random(f"{ctx.seed}:kibitzer"),
            trust_suggestions=trust,
        )

    @staticmethod
    def _selector(spec: KibitzerSpec) -> tuple[TacticSelector, tuple[str, ...]]:
        if spec.mode == "fixed":
            if spec.fixed_tactic is None:
                raise ConfigError("kibitzer mode 'fixed' needs fixed_tactic")
            if spec.fixed_tactic not in TACTICS:
                raise ConfigError(f"kibitzer: unknown tactic {spec.fixed_tactic!r}; known: {list(TACTICS)}")
            return FixedTactic(spec.fixed_tactic), (spec.fixed_tactic,)
        tactics = spec.options.get("tactics", list(TACTICS))
        if not isinstance(tactics, list) or not tactics or not all(isinstance(t, str) for t in tactics):
            raise ConfigError("kibitzer: options.tactics must be a non-empty list of tactic ids")
        unknown = [t for t in tactics if t not in TACTICS]
        if unknown:
            raise ConfigError(f"kibitzer: unknown tactics {unknown}; known: {list(TACTICS)}")
        return EpsilonGreedy(spec.epsilon), tuple(dict.fromkeys(tactics))
