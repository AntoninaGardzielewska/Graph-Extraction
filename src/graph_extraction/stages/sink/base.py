from abc import ABC, abstractmethod
from typing import Any

from ...core.sources import Source
from ...core.types import Extraction


class Sink(ABC):
    """Receives extractions. ``result()`` returns what has been collected so
    far; ``close()`` flushes anything pending (e.g. writes a file).

    The pipeline hands each source (with its study parameters) to
    ``add_source`` before that source's extractions; by default sinks keep
    them in ``source_table``.
    """

    @abstractmethod
    def write(self, ex: Extraction) -> None: ...

    def add_source(self, source: Source) -> None:
        self.source_table[source.name] = source

    @property
    def source_table(self) -> dict[str, Source]:
        # Lazily created, so subclasses needn't call a base __init__.
        return self.__dict__.setdefault("_source_table", {})

    def result(self) -> Any:
        return None

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
