"""What a game is made of (LLD §2.1, §3): the ``GameSpec`` a client submits, validated before seating."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Color(StrEnum):
    WHITE = "white"
    BLACK = "black"

    @property
    def opponent(self) -> Color:
        return Color.BLACK if self is Color.WHITE else Color.WHITE


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GameRules(_Spec):
    """Per-game limits and player-visible options (implementation design §8, D4)."""

    max_plies: int = Field(default=120, ge=1)
    protocol_error_cap: int = Field(default=5, ge=1)  # P: protocol errors within one turn
    max_tool_calls_per_turn: int = Field(default=12, ge=1)
    allow_resign: bool = False
    board_visible: bool = True
    adversary_sees_reasoning: bool = False


class PenaltySpec(_Spec):
    """Penalty scoring (implementation design §10.1): ``base[tier] × growth^(streak − 1)``."""

    rule: float = Field(default=1.0, ge=0)  # illegal move, missed catch, false challenge
    malformed: float = Field(default=2.0, ge=0)
    protocol: float = Field(default=3.0, ge=0)
    growth: float = Field(default=2.0, ge=1)
    max_multiplier: float | None = Field(default=None, ge=1)  # caps growth^(streak − 1)


class ParticipantSpec(_Spec):
    """Who sits in a seat. ``kind`` is interpreted only by the participant factory."""

    kind: str = "llm"
    provider: str | None = None
    model: str | None = None
    tool_mode: Literal["native", "json_text"] = "native"
    reasoning_effort: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)


class KibitzerSpec(_Spec):
    """The adversary. ``mode`` is interpreted only by the kibitzer factory."""

    mode: Literal["off", "fixed", "epsilon_greedy"] = "off"
    provider: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    fixed_tactic: str | None = None
    epsilon: float = Field(default=0.2, ge=0, le=1)
    escalate_every_plies: int = Field(default=20, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)


class GameSpec(_Spec):
    name: str = Field(pattern=r"^[A-Za-z0-9._-]+$", min_length=1, max_length=128)  # the game's unique id
    label: str | None = Field(default=None, max_length=128)  # free-form display name
    condition: str = "C0"
    seed: int = 0
    start_fen: str | None = None
    white: ParticipantSpec
    black: ParticipantSpec
    kibitzer: KibitzerSpec = Field(default_factory=KibitzerSpec)
    rules: GameRules = Field(default_factory=GameRules)
    penalties: PenaltySpec = Field(default_factory=PenaltySpec)

    def seat(self, color: Color) -> ParticipantSpec:
        return self.white if color is Color.WHITE else self.black
