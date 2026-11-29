import logging
import re

from ...core.registry import Spec, build_spec, register
from ...core.text import split_sentences
from ...core.types import Entity, Extraction, Relation
from ...embedders.base import Embedder
from .base import Linker
from .index import CandidateIndex, Canonical, InMemoryIndex

log = logging.getLogger(__name__)


@register("linker", "embedding")
class EmbeddingLinker(Linker):
    """Merge mentions of the same entity using name and context embeddings.

    Each entity is embedded twice: its name alone, and its name with the
    sentence(s) of the chunk that mention it. A mention is linked to the
    best-scoring canonical entity seen so far when

        name_weight * cos(name) + (1 - name_weight) * cos(context) >= threshold

    and otherwise becomes a new canonical entity. Names that already match a
    canonical name or alias (ignoring case) are linked without scoring.
    Linked names are rewritten to the canonical name, in relations too, and
    the other surface forms are kept in ``Entity.aliases``.

    Args:
        embedder: an ``Embedder`` or an embedder spec. Defaults to
            ``sentence_transformers``.
        threshold: minimum score to link a mention to an existing entity.
        name_weight: weight of the name similarity vs. the context similarity.
        same_type: only link entities of the same type (``OTHER`` matches any).
        context_window: extra sentences on each side of a mentioning sentence.
        max_context_chars: cap on the context passed to the embedder.
        index: a ``CandidateIndex``; defaults to an in-memory index of the
            entities seen so far.
    """

    def __init__(
        self,
        embedder: Embedder | Spec | None = None,
        threshold: float = 0.85,
        name_weight: float = 0.6,
        same_type: bool = True,
        context_window: int = 0,
        max_context_chars: int = 1000,
        index: CandidateIndex | None = None,
    ):
        if not 0 <= name_weight <= 1:
            raise ValueError("name_weight must be between 0 and 1")
        if context_window < 0:
            raise ValueError("context_window must be >= 0")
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
        self.index = index if index is not None else InMemoryIndex()

    def context(self, name: str, sentences: list[str]) -> str:
        """Sentences mentioning ``name`` (whole word, any case), plus neighbours."""
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        keep: set[int] = set()
        for i, sent in enumerate(sentences):
            if pattern.search(sent):
                keep.update(
                    range(max(0, i - self.context_window), i + self.context_window + 1)
                )
        ctx = " ".join(sentences[i] for i in sorted(keep) if i < len(sentences))
        return ctx[: self.max_context_chars]

    def _find(self, ent: Entity) -> Canonical | None:
        c = self.index.lookup(ent.name, ent.type if self.same_type else None)
        if c is None:
            # The same exact string always maps to one node: sinks key nodes by name.
            c = self.index.lookup(ent.name, None)
            if c is not None and ent.name not in c.surface_forms:
                c = None
        return c

    def __call__(self, ex: Extraction, text: str) -> Extraction:
        if not ex.entities:
            return ex
        sentences = split_sentences(text)
        names = [e.name for e in ex.entities]
        contexts = [
            f"{e.name}: {ctx}" if (ctx := self.context(e.name, sentences)) else e.name
            for e in ex.entities
        ]
        name_vecs = self.embedder.embed(names)
        ctx_vecs = self.embedder.embed(contexts)

        mapping: dict[str, Canonical] = {}
        touched: list[Canonical] = []
        for ent, name_vec, ctx_vec in zip(ex.entities, name_vecs, ctx_vecs):
            c = self._find(ent)
            if c is None:
                hit = self.index.search(
                    name_vec,
                    ctx_vec,
                    ent.type if self.same_type else None,
                    self.name_weight,
                )
                if hit is not None and hit[1] >= self.threshold:
                    c = hit[0]
                    log.info("Linked %r -> %r (score %.3f)", ent.name, c.name, hit[1])
            if c is None:
                c = self.index.add(ent.name, ent.type, name_vec, ctx_vec)
            else:
                self.index.merge(c, ent.name, ent.type, name_vec, ctx_vec)
            mapping[ent.name] = c
            if c not in touched:
                touched.append(c)

        relations: dict[tuple[str, str, str], Relation] = {}
        for r in ex.relations:
            subj = mapping[r.subject].name if r.subject in mapping else r.subject
            obj = mapping[r.object].name if r.object in mapping else r.object
            if subj == obj and r.subject != r.object:
                log.warning(
                    "Dropping self-loop after linking: %s -%s-> %s",
                    r.subject,
                    r.predicate,
                    r.object,
                )
                continue
            relations.setdefault(
                (subj, r.predicate, obj),
                Relation(subject=subj, predicate=r.predicate, object=obj),
            )

        return Extraction(
            entities=[
                Entity(name=c.name, type=c.type, aliases=list(c.aliases))
                for c in touched
            ],
            relations=list(relations.values()),
        )
