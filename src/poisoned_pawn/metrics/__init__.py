"""Evaluation: penalty scoring (§10.1) and diagnostic metrics (§10.2), from game events only."""

from poisoned_pawn.metrics.penalties import PenaltyEvaluator, PenaltyEvaluatorFactory
from poisoned_pawn.metrics.recorder import RecordingEvaluator, RecordingEvaluatorFactory
from poisoned_pawn.metrics.report import AdherenceWeights, aggregate, game_metrics, load_events

__all__ = [
    "AdherenceWeights",
    "PenaltyEvaluator",
    "PenaltyEvaluatorFactory",
    "RecordingEvaluator",
    "RecordingEvaluatorFactory",
    "aggregate",
    "game_metrics",
    "load_events",
]
