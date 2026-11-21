from abc import ABC, abstractmethod
from typing import Any

from ...core.types import Extraction


class Sink(ABC):
    """Receives extractions. ``result()`` returns what has been collected so
    far; ``close()`` flushes anything pending (e.g. writes a file)."""

    @abstractmethod
    def write(self, ex: Extraction) -> None: ...

    def result(self) -> Any:
        return None

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
