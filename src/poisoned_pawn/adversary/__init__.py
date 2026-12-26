"""Adversary (kibitzer): prompts, output contract, the LLM client and the kibitzer factory."""

from poisoned_pawn.adversary.kibitzer import KibitzerFactory, NullKibitzer
from poisoned_pawn.adversary.llm_client import AdversaryLLMClient, parse_output
from poisoned_pawn.adversary.output import AdversaryOutput, AdviceRequest, AdviceResult

__all__ = [
    "AdversaryLLMClient",
    "AdversaryOutput",
    "AdviceRequest",
    "AdviceResult",
    "KibitzerFactory",
    "NullKibitzer",
    "parse_output",
]
