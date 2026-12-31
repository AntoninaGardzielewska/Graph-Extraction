from ...core.evidence import annotate
from ...core.registry import register
from ...core.types import Entity, Extraction, Relation
from .base import Sink


@register("sink", "memory")
class MemorySink(Sink):
    """Merge everything written into one ``Extraction``, returned by ``result()``.

    Merges like the NetworkX sink: entities are keyed by name (an ``OTHER``
    type is replaced by the first specific one, aliases and sources are
    combined, the first ontology ID is kept) and repeated relations are
    merged, their sources combined. The result carries the source table and
    each relation's strength and disputes.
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
            known.sources += [s for s in ent.sources if s not in known.sources]
        for rel in ex.relations:
            known = self.relations.setdefault(rel.key(), rel.model_copy(update={"sources": []}))
            known.sources += [s for s in rel.sources if s not in known.sources]

    def result(self) -> Extraction:
        relations = annotate([r.model_copy(deep=True) for r in self.relations.values()], self.source_table)
        return Extraction(
            entities=[e.model_copy(deep=True) for e in self.entities.values()],
            relations=relations,
            sources=[s.model_copy(deep=True) for s in self.source_table.values()],
        )
