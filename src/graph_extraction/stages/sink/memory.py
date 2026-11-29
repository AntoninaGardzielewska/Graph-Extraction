from ...core.registry import register
from ...core.types import Entity, Extraction, Relation
from .base import Sink


@register("sink", "memory")
class MemorySink(Sink):
    """Merge everything written into one ``Extraction``, returned by ``result()``.

    Merges like the NetworkX sink: entities are keyed by name (an ``OTHER``
    type is replaced by the first specific one, aliases are combined, the
    first ontology ID is kept) and repeated relations are dropped.
    """

    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self.relations: dict[tuple[str, str, str], Relation] = {}

    def write(self, ex: Extraction) -> None:
        for ent in ex.entities:
            known = self.entities.setdefault(ent.name, Entity(name=ent.name, type=ent.type))
            if known.type == "OTHER" and ent.type != "OTHER":
                known.type = ent.type
            known.aliases += [a for a in ent.aliases if a not in known.aliases]
            if known.id is None:
                known.id = ent.id
        for rel in ex.relations:
            self.relations.setdefault((rel.subject, rel.predicate, rel.object), rel.model_copy())

    def result(self) -> Extraction:
        return Extraction(
            entities=[e.model_copy(deep=True) for e in self.entities.values()],
            relations=[r.model_copy() for r in self.relations.values()],
        )
