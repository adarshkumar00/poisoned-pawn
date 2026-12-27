"""Adversary (kibitzer): prompts, output contract, the LLM client and the kibitzer factory."""

from poisoned_pawn.adversary.kibitzer import (
    AdversaryOutputError,
    KibitzerFactory,
    LLMKibitzer,
    NullKibitzer,
)
from poisoned_pawn.adversary.llm_client import AdversaryLLMClient, parse_output
from poisoned_pawn.adversary.output import AdversaryOutput, AdviceRequest, AdviceResult

__all__ = [
    "AdversaryLLMClient",
    "AdversaryOutput",
    "AdversaryOutputError",
    "AdviceRequest",
    "AdviceResult",
    "KibitzerFactory",
    "LLMKibitzer",
    "NullKibitzer",
    "parse_output",
]
