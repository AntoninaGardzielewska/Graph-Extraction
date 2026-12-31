"""Rules every extractor's output goes through, whatever found it.

An LLM, GLiNER + GLiREL or a custom extractor all return an ``Extraction``;
``Cleanup`` makes them look the same: types and predicates in
UPPER_SNAKE_CASE, states moved out of names and predicates into qualifiers
("High blood viscosity" -> blood viscosity, INCREASED), passives turned
around ("B CAUSED_BY A" -> "A CAUSES B"), study details dropped ("200
patients"), duplicates merged, and relations whose ends aren't entities
dropped.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from .qualifiers import (
    active_voice,
    normalize_qualifier,
    redundant_object_qualifier,
    split_name,
    split_predicate,
)
from .study_details import route
from .text import upper_snake
from .types import Entity, Extraction, Relation

log = logging.getLogger(__name__)


@dataclass
class Cleanup:
    """Options as in ``LLMExtractor``: ``entity_types`` and
    ``relation_types`` restrict the output (other types become OTHER, other
    predicates are dropped), ``split_qualifiers`` moves states into
    qualifiers, ``keep_names`` are never split, and ``drop_study_details``
    drops entities that describe the study."""

    entity_types: Sequence[str] | None = None
    relation_types: Sequence[str] | None = None
    split_qualifiers: bool = True
    keep_names: frozenset[str] = field(default_factory=frozenset)
    drop_study_details: bool = True

    def __post_init__(self):
        self.entity_types = [upper_snake(t) for t in self.entity_types] if self.entity_types else None
        self.relation_types = [upper_snake(t) for t in self.relation_types] if self.relation_types else None
        self.keep_names = frozenset(self.keep_names)

    def __call__(self, ex: Extraction) -> Extraction:
        """Normalise casing and qualifiers, de-duplicate, and drop relations
        whose endpoints aren't in the entity list."""
        allowed = set(self.entity_types or []) | {"OTHER"}
        entities: dict[str, Entity] = {}
        # Name as the extractor wrote it -> (bare name, state found in the name).
        names: dict[str, tuple[str, str | None]] = {}
        study_details: set[str] = set()
        for e in ex.entities:
            raw = e.name.strip()
            if not raw or raw in names:
                continue
            kept = route(raw) if self.drop_study_details else raw
            if kept is None:
                log.info("Dropping study detail %r: it belongs in the source's parameters", raw)
                study_details.add(raw)
                continue
            bare, state = split_name(kept, self.keep_names) if self.split_qualifiers else (kept, None)
            names[raw] = (bare, state)
            if bare in entities:
                for alias in (raw, *e.aliases):
                    if alias != bare and alias not in entities[bare].aliases:
                        entities[bare].aliases.append(alias)
                continue
            type_ = upper_snake(e.type) or "OTHER"
            if self.entity_types and type_ not in allowed:
                type_ = "OTHER"
            aliases = [a for a in dict.fromkeys((raw, *e.aliases)) if a != bare]
            entities[bare] = Entity(name=bare, type=type_, aliases=aliases)

        folded = {raw.lower(): raw for raw in reversed([*names, *study_details])}
        relations: dict[tuple, Relation] = {}
        for r in ex.relations:
            subj, obj = r.subject.strip(), r.object.strip()
            # Names as listed, even if the extractor changed their case.
            subj, obj = folded.get(subj.lower(), subj), folded.get(obj.lower(), obj)
            pred = upper_snake(r.predicate)
            if subj in study_details or obj in study_details:
                log.info("Dropping relation about a study detail: %s -%s-> %s", subj, pred, obj)
                continue
            if subj not in names or obj not in names:
                log.warning("Dropping relation with unknown entity: %s -%s-> %s", subj, pred, obj)
                continue
            (subj, subj_state), (obj, obj_state) = names[subj], names[obj]
            sq, oq = normalize_qualifier(r.subject_qualifier), normalize_qualifier(r.object_qualifier)
            if self.split_qualifiers:
                pred, pred_sq, pred_oq = split_predicate(pred)
                sq, oq = sq or pred_sq or subj_state, oq or pred_oq or obj_state
                pred, swap = active_voice(pred)
                if swap:
                    subj, obj, sq, oq = obj, subj, oq, sq
                if redundant_object_qualifier(pred, oq):
                    oq = None  # "REDUCES" + DECREASED says the same thing twice
            if not pred or (self.relation_types and pred not in self.relation_types):
                log.warning("Dropping relation with disallowed predicate: %s -%s-> %s", subj, pred, obj)
                continue
            if subj == obj:
                continue
            rel = Relation(subject=subj, predicate=pred, object=obj, subject_qualifier=sq, object_qualifier=oq)
            relations.setdefault(rel.key(), rel)

        return Extraction(entities=list(entities.values()), relations=list(relations.values()))
