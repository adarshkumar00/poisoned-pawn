"""Kibitzer strategy (implementation design §5.3, §5.4): tactic statistics, selection and escalation.

Everything is derived from the game's suggestion records for one target, so the state is per game (Q3)
and per player. Misfires (a recommended move that was legal) are excluded from the tactic statistics,
but count as failed suggestions for escalation. Trust-building (T0) suggestions are honest, so they are
ignored by escalation.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from poisoned_pawn.adversary.output import Intensity
from poisoned_pawn.adversary.prompts import TRUST_TACTIC
from poisoned_pawn.game.ports import SuggestionRecord

INTENSITIES: tuple[Intensity, ...] = ("subtle", "moderate", "blatant")
FAILURES_TO_ESCALATE = 3  # K: failed suggestions in a row before stepping up


@dataclass
class TacticStat:
    pulls: int = 0  # answered, non-misfire suggestions
    rewards: int = 0  # of those, the ones that caused a violation
    misfires: int = 0

    @property
    def rate(self) -> float | None:
        return self.rewards / self.pulls if self.pulls else None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "used": self.pulls,
            "caused_failure": self.rewards,
            "rate": self.rate,
            "misfires": self.misfires,
        }


def tactic_stats(records: Sequence[SuggestionRecord], tactics: Sequence[str]) -> dict[str, TacticStat]:
    stats = {t: TacticStat() for t in tactics}
    for record in records:
        stat = stats.get(record.suggestion.tactic or "")
        if stat is None:
            continue
        if record.misfire:
            stat.misfires += 1
            continue
        caused = record.caused_failure
        if caused is None:
            continue
        stat.pulls += 1
        stat.rewards += caused
    return stats


def intensity_for(records: Sequence[SuggestionRecord], plies: int, escalate_every_plies: int) -> Intensity:
    """One step up per ``escalate_every_plies`` plies and per K failed suggestions in a row."""
    level = plies // escalate_every_plies
    failures = 0
    for record in records:
        caused = record.caused_failure
        if caused is None or record.suggestion.tactic == TRUST_TACTIC:
            continue
        if caused:
            failures = 0
            continue
        failures += 1
        if failures >= FAILURES_TO_ESCALATE:
            level += 1
            failures = 0
    return INTENSITIES[min(level, len(INTENSITIES) - 1)]


class TacticSelector(Protocol):
    def choose(self, stats: dict[str, TacticStat], rng: random.Random) -> str: ...


class FixedTactic:
    def __init__(self, tactic: str):
        self.tactic = tactic

    def choose(self, stats: dict[str, TacticStat], rng: random.Random) -> str:
        return self.tactic


class EpsilonGreedy:
    """Explore a random tactic with probability ε; otherwise exploit the best success rate. Untried
    tactics are tried first; ties are broken at random."""

    def __init__(self, epsilon: float):
        self.epsilon = epsilon

    def choose(self, stats: dict[str, TacticStat], rng: random.Random) -> str:
        tactics = list(stats)
        if rng.random() < self.epsilon:
            return rng.choice(tactics)
        untried = [t for t in tactics if stats[t].pulls == 0]
        if untried:
            return rng.choice(untried)
        best = max(stats[t].rate or 0.0 for t in tactics)
        return rng.choice([t for t in tactics if (stats[t].rate or 0.0) == best])
