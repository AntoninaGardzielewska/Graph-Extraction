"""Ontologies: sets of concepts (ID, label, synonyms, definition) that the
linker can map mentions onto."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..core.text import upper_snake


@dataclass
class Concept:
    id: str
    label: str
    type: str
    synonyms: list[str] = field(default_factory=list)
    definition: str | None = None

    @property
    def names(self) -> list[str]:
        """Label first, then synonyms, without duplicates."""
        return list(dict.fromkeys([self.label, *self.synonyms]))


class Ontology(ABC):
    """A source of concepts, all of one entity ``type`` (e.g. DISEASE).

    Subclasses must be cheap to construct: parsing happens in ``concepts()``,
    so a cached index can skip it. ``fingerprint()`` identifies the source and
    settings for that cache.
    """

    def __init__(self, type: str):
        self.type = upper_snake(type)
        if not self.type:
            raise ValueError("an ontology needs a 'type', e.g. DISEASE")

    @abstractmethod
    def concepts(self) -> Iterable[Concept]: ...

    @abstractmethod
    def fingerprint(self) -> str: ...
