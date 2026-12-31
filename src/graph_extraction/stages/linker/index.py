"""Candidate indexes for linking.

An index holds the canonical entities a mention can be linked to. The
in-memory index starts empty and grows with every entity the pipeline sees
(cross-chunk merging). A knowledge-base or ontology index (UMLS, HGNC,
MONDO...) would implement the same interface with a fixed, pre-embedded set
of concepts.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(eq=False)
class Canonical:
    """A canonical entity and the running sums of its mention vectors."""

    name: str
    type: str
    aliases: list[str] = field(default_factory=list)
    id: str | None = None  # ontology concept ID, if linked to one
    name_sum: Any = None  # np.ndarray
    ctx_sum: Any = None  # np.ndarray

    @property
    def surface_forms(self) -> list[str]:
        return [self.name, *self.aliases]


def compatible(a: str, b: str) -> bool:
    """Types match, or one of them is the catch-all ``OTHER``."""
    return a == b or "OTHER" in (a, b)


class CandidateIndex(ABC):
    @abstractmethod
    def lookup(self, surface: str, type_: str | None) -> Canonical | None:
        """Exact match on a name or alias (``type_=None``: any type)."""

    @abstractmethod
    def search(
        self, name_vec, ctx_vec, type_: str | None, name_weight: float
    ) -> tuple[Canonical, float] | None:
        """Best candidate by ``w*cos(name) + (1-w)*cos(context)``."""

    @abstractmethod
    def add(self, surface: str, type_: str, name_vec, ctx_vec, concept=None) -> Canonical:
        """Create a new canonical entity, named after ``concept`` if given."""

    @abstractmethod
    def get_id(self, id_: str) -> Canonical | None:
        """The canonical entity linked to ontology concept ``id_``."""

    @abstractmethod
    def set_id(self, c: Canonical, id_: str) -> None:
        """Link an existing canonical entity to ontology concept ``id_``."""

    @abstractmethod
    def merge(self, c: Canonical, surface: str, type_: str, name_vec, ctx_vec) -> None:
        """Record another mention of ``c``."""

    @abstractmethod
    def add_alias(self, c: Canonical, alias: str) -> None:
        """Record another name of ``c`` without a mention vector."""


class InMemoryIndex(CandidateIndex):
    """Grows from the entities seen so far; brute-force cosine search."""

    def __init__(self):
        import numpy as np

        self._np = np
        self.entities: list[Canonical] = []
        self._by_surface: dict[str, list[Canonical]] = {}
        self._by_id: dict[str, Canonical] = {}
        self._matrices = None  # cached (names, contexts), rebuilt when dirty

    def _key(self, s: str) -> str:
        return s.casefold()

    def lookup(self, surface, type_):
        for c in self._by_surface.get(self._key(surface), []):
            if type_ is None or compatible(c.type, type_):
                return c
        return None

    def _unit(self, v):
        n = self._np.linalg.norm(v)
        return v / n if n else v

    def search(self, name_vec, ctx_vec, type_, name_weight):
        if not self.entities:
            return None
        np = self._np
        if self._matrices is None:
            self._matrices = (
                np.stack([self._unit(c.name_sum) for c in self.entities]),
                np.stack([self._unit(c.ctx_sum) for c in self.entities]),
            )
        names, contexts = self._matrices
        scores = name_weight * (names @ name_vec) + (1 - name_weight) * (contexts @ ctx_vec)
        if type_ is not None:
            mask = np.array([compatible(c.type, type_) for c in self.entities])
            scores = np.where(mask, scores, -np.inf)
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]):
            return None
        return self.entities[best], float(scores[best])

    def _index_surface(self, c: Canonical, surface: str) -> None:
        bucket = self._by_surface.setdefault(self._key(surface), [])
        if c not in bucket:
            bucket.append(c)

    def get_id(self, id_):
        return self._by_id.get(id_)

    def set_id(self, c: Canonical, id_: str) -> None:
        c.id = id_
        self._by_id[id_] = c

    def add(self, surface, type_, name_vec, ctx_vec, concept=None):
        c = Canonical(name=surface, type=type_, name_sum=name_vec.copy(), ctx_sum=ctx_vec.copy())
        if concept is not None:
            c.name, c.type = concept.label, concept.type
            if surface != concept.label:
                c.aliases.append(surface)
            self.set_id(c, concept.id)
        self.entities.append(c)
        for s in c.surface_forms:
            self._index_surface(c, s)
        self._matrices = None
        return c

    def merge(self, c, surface, type_, name_vec, ctx_vec):
        c.name_sum = c.name_sum + name_vec
        c.ctx_sum = c.ctx_sum + ctx_vec
        if c.type == "OTHER" and type_ != "OTHER":
            c.type = type_
        if surface not in c.surface_forms:
            c.aliases.append(surface)
        self._index_surface(c, surface)
        self._matrices = None

    def add_alias(self, c, alias):
        if alias not in c.surface_forms:
            c.aliases.append(alias)
        self._index_surface(c, alias)
