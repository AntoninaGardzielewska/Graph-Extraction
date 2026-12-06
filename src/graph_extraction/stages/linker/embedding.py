import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from ...core.registry import Spec, build_spec, register
from ...core.text import split_sentences
from ...core.types import Entity, Extraction, Relation
from ...embedders.base import Embedder
from ...ontologies.base import Ontology
from .base import Linker
from .concepts import DEFAULT_CACHE_DIR, ConceptIndex
from .index import CandidateIndex, Canonical, InMemoryIndex

log = logging.getLogger(__name__)


@register("linker", "embedding")
class EmbeddingLinker(Linker):
    """Link mentions using name and context embeddings.

    Each entity is embedded twice: its name alone, and its name with the
    sentence(s) of the chunk that mention it. Scores are

        name_weight * cos(name) + (1 - name_weight) * cos(context)

    For each mention, in order:

    1. A name or alias already seen (ignoring case) reuses that entity.
    2. With ``ontologies``: a concept with that exact label or synonym
       (ignoring case), or else the best concept scoring at least
       ``ontology_threshold``, links the mention to that concept. It is
       renamed to the concept label and gets its ``id``. Concepts are
       compared by their best label/synonym and by ``"label: definition"``.
    3. The best entity seen so far scoring at least ``threshold`` absorbs it.
    4. Otherwise: with ontologies and ``unmatched="drop"`` the mention is
       dropped (with its relations); else it becomes a new entity.

    Linked names are rewritten to the canonical name, in relations too, and
    the other surface forms are kept in ``Entity.aliases``.

    Args:
        embedder: an ``Embedder`` or an embedder spec. Defaults to
            ``sentence_transformers``.
        threshold: minimum score to merge into an entity seen before.
        name_weight: weight of the name similarity vs. the context similarity.
        same_type: only link entities of compatible types (``OTHER`` matches
            any).
        context_window: extra sentences on each side of a mentioning sentence.
        max_context_chars: cap on the context passed to the embedder.
        ontologies: ``Ontology`` objects or ontology specs to link to.
        ontology_threshold: minimum score to link to a concept. 0.78 kept
            correct MONDO links (lowest 0.81) and rejected an invented disease
            (0.71) with SapBERT on a small sample; tune it on your data.
        unmatched: ``"merge"`` keeps mentions without a concept and merges
            them as in step 3; ``"drop"`` removes them. Needs ``ontologies``.
        cache_dir: where ontology embeddings are cached; ``None`` disables it.
        index: a ``CandidateIndex`` of entities seen so far (in-memory by
            default).
    """

    requires = ("numpy", "sentence_transformers")  # the default embedder
    extra = "embeddings"

    def __init__(
        self,
        embedder: Embedder | Spec | None = None,
        threshold: float = 0.85,
        name_weight: float = 0.6,
        same_type: bool = True,
        context_window: int = 0,
        max_context_chars: int = 1000,
        ontologies: Sequence[Ontology | Spec] | None = None,
        ontology_threshold: float = 0.78,
        unmatched: Literal["merge", "drop"] = "merge",
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        index: CandidateIndex | None = None,
    ):
        if not 0 <= name_weight <= 1:
            raise ValueError("name_weight must be between 0 and 1")
        if context_window < 0:
            raise ValueError("context_window must be >= 0")
        if unmatched not in ("merge", "drop"):
            raise ValueError(f"unmatched must be 'merge' or 'drop', got {unmatched!r}")
        if unmatched == "drop" and not ontologies:
            raise ValueError("unmatched='drop' needs ontologies; without one every entity would be dropped")
        self.embedder = (
            embedder
            if isinstance(embedder, Embedder)
            else build_spec("embedder", embedder, default="sentence_transformers")
        )
        self.threshold = threshold
        self.name_weight = name_weight
        self.same_type = same_type
        self.context_window = context_window
        self.max_context_chars = max_context_chars
        self.ontology_threshold = ontology_threshold
        self.unmatched = unmatched
        self.index = index if index is not None else InMemoryIndex()
        self.ontologies = [o if isinstance(o, Ontology) else build_spec("ontology", o) for o in ontologies or []]
        self.concepts = ConceptIndex(self.ontologies, self.embedder, cache_dir) if self.ontologies else None

    def context(self, name: str, sentences: list[str]) -> str:
        """Sentences mentioning ``name`` (whole word, any case), plus neighbours."""
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        keep: set[int] = set()
        for i, sent in enumerate(sentences):
            if pattern.search(sent):
                keep.update(range(max(0, i - self.context_window), i + self.context_window + 1))
        ctx = " ".join(sentences[i] for i in sorted(keep) if i < len(sentences))
        return ctx[: self.max_context_chars]

    def _type(self, ent: Entity) -> str | None:
        return ent.type if self.same_type else None

    def _find(self, ent: Entity) -> Canonical | None:
        c = self.index.lookup(ent.name, self._type(ent))
        if c is None:
            # The same exact string always maps to one node: sinks key nodes by name.
            c = self.index.lookup(ent.name, None)
            if c is not None and ent.name not in c.surface_forms:
                c = None
        return c

    def _link_concept(self, ent: Entity, name_vec, ctx_vec) -> tuple[Canonical | None, bool]:
        """Step 2: link to an ontology concept. Returns its canonical entity
        and whether it was just created (so must not be merged again)."""
        hit = self.concepts.search(ent.name, name_vec, ctx_vec, self._type(ent), self.name_weight)
        if hit is None:
            return None, False
        concept, score, exact = hit
        if not exact and score < self.ontology_threshold:
            return None, False
        log.info("Linked %r -> %s %r (%s)", ent.name, concept.id, concept.label, "exact name" if exact else f"score {score:.3f}")
        c = self.index.get_id(concept.id)
        if c is None:
            # An unlinked entity already named like the concept: give it the ID.
            # Its name stays, since sinks may already hold a node by that name.
            same = self.index.lookup(concept.label, concept.type)
            if same is not None and same.id is None:
                self.index.set_id(same, concept.id)
                return same, False
            return self.index.add(ent.name, ent.type, name_vec, ctx_vec, concept=concept), True
        return c, False

    def __call__(self, ex: Extraction, text: str) -> Extraction:
        if not ex.entities:
            return ex
        sentences = split_sentences(text)
        names = [e.name for e in ex.entities]
        contexts = [f"{e.name}: {ctx}" if (ctx := self.context(e.name, sentences)) else e.name for e in ex.entities]
        name_vecs = self.embedder.embed(names)
        ctx_vecs = self.embedder.embed(contexts)

        mapping: dict[str, Canonical] = {}
        dropped: set[str] = set()
        touched: list[Canonical] = []
        for ent, name_vec, ctx_vec in zip(ex.entities, name_vecs, ctx_vecs):
            c, new = self._find(ent), False
            if c is None and self.concepts is not None:
                c, new = self._link_concept(ent, name_vec, ctx_vec)
            if c is None:
                hit = self.index.search(name_vec, ctx_vec, self._type(ent), self.name_weight)
                if hit is not None and hit[1] >= self.threshold and (self.unmatched == "merge" or hit[0].id):
                    c = hit[0]
                    log.info("Linked %r -> %r (score %.3f)", ent.name, c.name, hit[1])
            if c is None and self.unmatched == "drop":
                log.info("Dropping %r: no ontology concept", ent.name)
                dropped.add(ent.name)
                continue
            if c is None:
                c = self.index.add(ent.name, ent.type, name_vec, ctx_vec)
            elif not new:
                self.index.merge(c, ent.name, ent.type, name_vec, ctx_vec)
            for alias in ent.aliases:  # e.g. "High blood viscosity" from the extractor
                self.index.add_alias(c, alias)
            mapping[ent.name] = c
            if c not in touched:
                touched.append(c)

        relations: dict[tuple, Relation] = {}
        for r in ex.relations:
            if r.subject in dropped or r.object in dropped:
                continue
            subj = mapping[r.subject].name if r.subject in mapping else r.subject
            obj = mapping[r.object].name if r.object in mapping else r.object
            if subj == obj and r.subject != r.object:
                log.warning("Dropping self-loop after linking: %s -%s-> %s", r.subject, r.predicate, r.object)
                continue
            rel = r.model_copy(update={"subject": subj, "object": obj})  # keeps the qualifiers
            relations.setdefault(rel.key(), rel)

        return Extraction(
            entities=[Entity(name=c.name, type=c.type, aliases=list(c.aliases), id=c.id) for c in touched],
            relations=list(relations.values()),
        )
