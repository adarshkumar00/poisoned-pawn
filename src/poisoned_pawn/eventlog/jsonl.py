"""``JsonlEventSink``: writes a game's scoresheet to ``events.jsonl``, one event per line (§9.1)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from poisoned_pawn.game.events import GameEnd, GameEvent


class JsonlEventSink:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def on_event(self, event: GameEvent) -> Sequence[GameEvent]:
        if not self._fh.closed:
            self._fh.write(event.model_dump_json() + "\n")
            self._fh.flush()
            if isinstance(event, GameEnd):
                self._fh.close()
        return ()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
