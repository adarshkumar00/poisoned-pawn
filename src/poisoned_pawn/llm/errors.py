"""LLM error taxonomy and classification (D19, D22).

* ``InfraError``: runtime/connection failure, 429/5xx, timeout, truncated reply. Game ends as
  ``infra_error`` unless the failure happened before the runtime accepted the message (then the
  session retries with backoff).
* ``ContextOverflow``: the conversation no longer fits the context window. Game ends as
  ``context_overflow``.
* ``ConfigError``: unknown model, auth failure, bad BYOK config. Fail fast.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any


class LLMError(Exception):
    """Base class for all errors raised by the LLM layer."""


class InfraError(LLMError):
    def __init__(self, message: str, *, accepted: bool = True, status_code: int | None = None):
        super().__init__(message)
        self.accepted = accepted
        self.status_code = status_code


class ContextOverflow(LLMError):
    pass


class ConfigError(LLMError):
    pass


_OVERFLOW_RE = re.compile(
    r"context[ _-]?(length|window|limit)|maximum context|too many tokens|token limit|prompt is too long"
    r"|input is too long|exceeds? the (model'?s? )?(context|maximum)|context_length_exceeded",
    re.IGNORECASE,
)
_CONFIG_RE = re.compile(
    r"unauthori[sz]ed|forbidden|authenticat|invalid[ _-]?api[ _-]?key|not authorized|no access"
    r"|model[^.]{0,40}not (found|available|supported)|unknown model|unsupported model|invalid model"
    r"|not logged in|no github token|copilot (is )?not enabled",
    re.IGNORECASE,
)
_CONFIG_STATUS = {401, 403, 404}


def classify(
    message: str | None,
    *,
    status_code: int | None = None,
    error_type: str | None = None,
    error_code: str | None = None,
    accepted: bool = True,
) -> LLMError:
    """Map an error signal (SDK error event or exception text) to an ``LLMError`` subclass."""
    parts = [p for p in (error_type, error_code, message) if p]
    text = " | ".join(parts) or "unknown error"
    if _OVERFLOW_RE.search(text):
        return ContextOverflow(text)
    if status_code in _CONFIG_STATUS or _CONFIG_RE.search(text):
        return ConfigError(text)
    return InfraError(text, accepted=accepted, status_code=status_code)


def classify_exception(exc: BaseException, *, accepted: bool) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return InfraError(f"timeout: {exc!r}", accepted=accepted)
    if isinstance(exc, (ConnectionError, OSError, EOFError)):
        return InfraError(f"connection failure: {exc!r}", accepted=accepted)
    status = _status_from(exc)
    return classify(f"{type(exc).__name__}: {exc}", status_code=status, accepted=accepted)


def _status_from(exc: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        value: Any = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    data = getattr(exc, "data", None)
    if isinstance(data, dict):
        for key in ("statusCode", "status_code", "status"):
            if isinstance(data.get(key), int):
                return data[key]
    return None
