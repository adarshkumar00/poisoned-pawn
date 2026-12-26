"""Generic, role-agnostic LLM communication layer on top of the GitHub Copilot SDK.

Knows nothing about chess, players or adversaries (§7.1 boundary rule).
"""

from poisoned_pawn.llm.backend import CopilotBackend
from poisoned_pawn.llm.errors import ConfigError, ContextOverflow, InfraError, LLMError
from poisoned_pawn.llm.limiter import ProviderLimiter
from poisoned_pawn.llm.protocols import LLMBackend, LLMSession
from poisoned_pawn.llm.transcript import JsonlTranscript, MemoryTranscript, NullTranscript, Transcript
from poisoned_pawn.llm.types import (
    AssistantReply,
    LLMSettings,
    ModelSpec,
    ProviderKind,
    ProviderSpec,
    ToolCall,
    ToolMode,
    ToolSchema,
)

__all__ = [
    "AssistantReply",
    "ConfigError",
    "ContextOverflow",
    "CopilotBackend",
    "InfraError",
    "JsonlTranscript",
    "LLMBackend",
    "LLMError",
    "LLMSession",
    "LLMSettings",
    "MemoryTranscript",
    "ModelSpec",
    "NullTranscript",
    "ProviderKind",
    "ProviderLimiter",
    "ProviderSpec",
    "ToolCall",
    "ToolMode",
    "ToolSchema",
    "Transcript",
]
