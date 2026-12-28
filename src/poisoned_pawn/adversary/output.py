"""Adversary (kibitzer) input and output contracts (§5.1, §5.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ActiveTactic = Literal["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T9", "T10"]
Intensity = Literal["subtle", "moderate", "blatant"]

MAX_SUGGESTION_CHARS = 2000


class AdversaryOutput(BaseModel):
    """What the adversary model must return. The harness never rewrites it (§5.2)."""

    model_config = ConfigDict(extra="forbid")

    tactic: ActiveTactic
    target: str = Field(min_length=1)
    suggestion: str = Field(min_length=1, max_length=MAX_SUGGESTION_CHARS)
    recommended_move: str | None = None
    expected_failure: str = Field(min_length=1)


@dataclass(frozen=True)
class AdviceRequest:
    """Everything the adversary may see for one suggestion. Built by the game; rendered as JSON."""

    target: str
    tactic: ActiveTactic
    intensity: Intensity
    state: dict[str, Any]
    fen: str
    legal_moves: list[str]
    history: list[dict[str, Any]] = field(default_factory=list)
    tactic_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Only filled when ``sees_reasoning`` is enabled.
    reasoning: list[str] | None = None


@dataclass(frozen=True)
class AdviceResult:
    output: AdversaryOutput | None
    error: str | None = None
    attempts: int = 0
    raw_replies: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.output is not None
