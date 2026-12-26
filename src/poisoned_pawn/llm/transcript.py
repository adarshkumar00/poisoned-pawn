"""Per-session JSONL transcripts of raw SDK events and harness-side actions, with secret redaction."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

REDACTED = "***"
_SECRET_MARKERS = ("api_key", "apikey", "token", "authorization", "secret", "password", "bearer")


def _is_secret_key(key: str) -> bool:
    lowered = key.lower().replace("-", "_")
    if lowered.endswith(("_tokens", "_token_count")) or lowered in {
        "tokens",
        "output_tokens",
        "input_tokens",
    }:
        return False  # token *counts*, not credentials
    return any(marker in lowered for marker in _SECRET_MARKERS)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: (REDACTED if isinstance(k, str) and _is_secret_key(k) and v else redact(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class Transcript(Protocol):
    def write(self, kind: str, payload: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class NullTranscript:
    def write(self, kind: str, payload: dict[str, Any]) -> None:
        return None

    def close(self) -> None:
        return None


class JsonlTranscript:
    """Append-only JSONL file. Each line: ``{"ts", "kind", ...context, "payload"}``."""

    def __init__(self, path: Path | str, **context: Any):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._context = context
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, kind: str, payload: dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            **self._context,
            "payload": redact(payload),
        }
        line = json.dumps(record, default=str, ensure_ascii=False)
        with self._lock:
            if self._fh.closed:
                return
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


class MemoryTranscript:
    """In-memory transcript, for tests."""

    def __init__(self) -> None:
        self.records: list[tuple[str, dict[str, Any]]] = []

    def write(self, kind: str, payload: dict[str, Any]) -> None:
        self.records.append((kind, redact(payload)))

    def close(self) -> None:
        return None
