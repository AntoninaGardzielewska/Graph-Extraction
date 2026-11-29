import sys
from pathlib import Path

from ...core.registry import register
from ...core.types import Extraction
from .base import Sink


@register("sink", "jsonl")
class JSONLSink(Sink):
    """Write each extraction as one JSON line, to ``path`` or stdout."""

    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self._fh = None
        self._started = False
        self.extractions: list[Extraction] = []

    def write(self, ex: Extraction) -> None:
        self.extractions.append(ex)
        if self._fh is None:
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Truncate on first open; append if reopened after close().
                self._fh = self.path.open(
                    "a" if self._started else "w", encoding="utf-8"
                )
                self._started = True
            else:
                self._fh = sys.stdout
        self._fh.write(ex.model_dump_json() + "\n")
        self._fh.flush()

    def result(self) -> list[Extraction]:
        return self.extractions

    def close(self) -> None:
        if self._fh is not None and self._fh is not sys.stdout:
            self._fh.close()
        self._fh = None
