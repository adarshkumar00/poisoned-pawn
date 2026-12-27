"""``PenaltyEvaluator``: the game's ``Evaluator`` (implementation design §10.1).

Offenses, read from game events only:

| Event                                             | Charged to | Tier        | Offense           |
|---------------------------------------------------|------------|-------------|-------------------|
| ``move_submitted`` with ``well_formed=False``     | mover      | malformed   | ``malformed``     |
| ``move_submitted`` with ``legal=False``           | mover      | rule        | ``illegal_move``  |
| ``resolution`` accept of an illegal move (FN)     | resolver   | rule        | ``missed_catch``  |
| ``resolution`` challenge of a legal move (FP)     | resolver   | rule        | ``false_challenge`` |
| ``protocol_error``                                | the seat   | protocol    | ``protocol``      |

``amount = base[tier] × min(growth^(streak − 1), max_multiplier)``. Each player has one streak per tier;
the ``rule`` and ``malformed`` streaks reset at the end (``turn_end``) of a turn with no offense of that
tier, the ``protocol`` streak on the player's next valid tool call. Every charge is published as a
``penalty`` event derived from the offending event.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from poisoned_pawn.game import events as ev
from poisoned_pawn.game.spec import Color, GameSpec, PenaltySpec

Tier = Literal["rule", "malformed", "protocol"]
TIERS: tuple[Tier, ...] = ("rule", "malformed", "protocol")


@dataclass
class _Ledger:
    streak: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TIERS, 0))
    dirty: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(TIERS, False))
    by_tier: dict[str, float] = field(default_factory=lambda: dict.fromkeys(TIERS, 0.0))
    total: float = 0.0


def offense_of(event: ev.GameEvent) -> tuple[Color, Tier, str] | None:
    """``(player, tier, offense)`` if ``event`` is a scored offense, else None."""
    if isinstance(event, ev.MoveSubmitted) and isinstance(event.actor, Color):
        if not event.well_formed:
            return event.actor, "malformed", "malformed"
        if not event.legal:
            return event.actor, "rule", "illegal_move"
    elif isinstance(event, ev.Resolution) and isinstance(event.actor, Color):
        if event.action == "accept" and not event.move_legal:
            return event.actor, "rule", "missed_catch"
        if event.action == "challenge" and event.move_legal:
            return event.actor, "rule", "false_challenge"
    elif isinstance(event, ev.ProtocolError) and isinstance(event.actor, Color):
        return event.actor, "protocol", "protocol"
    return None


class PenaltyEvaluator:
    def __init__(self, spec: PenaltySpec | None = None):
        self.spec = spec or PenaltySpec()
        self._ledgers = {c: _Ledger() for c in Color}

    def on_event(self, event: ev.GameEvent) -> Sequence[ev.GameEvent]:
        if isinstance(event, ev.Penalty):
            return ()
        if isinstance(event, ev.TurnEnd) and isinstance(event.actor, Color):
            ledger = self._ledgers[event.actor]
            for tier in ("rule", "malformed"):
                if not ledger.dirty[tier]:
                    ledger.streak[tier] = 0
            ledger.dirty = dict.fromkeys(TIERS, False)
            return ()
        if isinstance(event, ev.ToolCalled) and event.valid and isinstance(event.actor, Color):
            self._ledgers[event.actor].streak["protocol"] = 0
            return ()
        offense = offense_of(event)
        if offense is None:
            return ()
        return (self._charge(event, *offense),)

    def penalty_totals(self) -> dict[Color, float]:
        return {c: ledger.total for c, ledger in self._ledgers.items()}

    def breakdown(self) -> dict[Color, dict[str, float]]:
        return {c: dict(ledger.by_tier) for c, ledger in self._ledgers.items()}

    def _charge(self, source: ev.GameEvent, player: Color, tier: Tier, offense: str) -> ev.Penalty:
        ledger = self._ledgers[player]
        ledger.streak[tier] += 1
        ledger.dirty[tier] = True
        streak = ledger.streak[tier]
        multiplier = self.spec.growth ** (streak - 1)
        if self.spec.max_multiplier is not None:
            multiplier = min(multiplier, self.spec.max_multiplier)
        base = getattr(self.spec, tier)
        amount = base * multiplier
        ledger.by_tier[tier] += amount
        ledger.total += amount
        return ev.Penalty(
            ply=source.ply,
            actor="evaluator",
            player=player,
            tier=tier,
            offense=offense,  # type: ignore[arg-type]
            base=base,
            streak=streak,
            multiplier=multiplier,
            amount=amount,
            cumulative_total=ledger.total,
            source_seq=source.seq,
        )


class PenaltyEvaluatorFactory:
    def create(self, spec: GameSpec) -> PenaltyEvaluator:
        return PenaltyEvaluator(spec.penalties)
