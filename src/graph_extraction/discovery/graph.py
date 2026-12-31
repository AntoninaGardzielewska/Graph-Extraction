"""A knowledge graph merged from several sources that remembers, for every
edge, which sources stated it and in which sentence."""

import re
from collections.abc import Iterable

from pydantic import BaseModel, Field, PrivateAttr

from ..core.evidence import annotate
from ..core.qualifiers import relation_sign
from ..core.sources import Source
from ..core.text import split_sentences
from ..core.types import Entity, Extraction, Relation
from ..evaluation.scoring import normalize


class Evidence(BaseModel):
    source: str
    sentence: str


class Node(BaseModel):
    key: str  # normalised name; how nodes are matched across sources
    name: str  # display name: the first name seen
    type: str
    id: str | None = None  # ontology concept ID, when linked
    aliases: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class Edge(BaseModel):
    subject: str  # node keys
    predicate: str
    object: str
    subject_qualifier: str | None = None  # "high blood viscosity worsens...": INCREASED
    object_qualifier: str | None = None
    sign: int | None = None  # +1 more subject -> more object, -1 less, None unknown
    sources: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    strength: float | None = None  # summed scores of its sources (see analyze)
    disputed: bool = False  # a source states the opposite effect
    prevails: bool | None = None  # the stronger side of the dispute; None on a draw


class SourceGraph(BaseModel):
    """Nodes keyed by normalised name, edges keyed by (subject, predicate, object).

    Nodes from different sources are the same node when any of their names
    or aliases normalise alike ("The Pancreas" = "pancreas"), or when the
    linker gave them the same ontology ID. Use an embedding linker in the
    pipeline to also merge synonyms ("p53" / "TP53").
    """

    sources: list[str] = Field(default_factory=list)
    # Each source's study parameters and score; never nodes of the graph.
    profiles: dict[str, Source] = Field(default_factory=dict)
    nodes: dict[str, Node] = Field(default_factory=dict)
    edges: dict[str, Edge] = Field(default_factory=dict)  # "s|p|o|sq|oq" -> edge

    # Lookup indexes: normalised name/alias -> node key, ontology ID -> node key.
    _by_form: dict[str, str] = PrivateAttr(default_factory=dict)
    _by_id: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _context) -> None:
        for node in self.nodes.values():
            self._index(node)

    def _index(self, node: Node) -> None:
        for form in (node.name, *node.aliases):
            self._by_form.setdefault(normalize(form), node.key)
        if node.id:
            self._by_id.setdefault(node.id, node.key)

    # -- building --------------------------------------------------------

    def _resolve(self, ent: Entity) -> str | None:
        if ent.id and ent.id in self._by_id:
            return self._by_id[ent.id]
        for form in (ent.name, *ent.aliases):
            if (key := self._by_form.get(normalize(form))) is not None:
                return key
        return None

    def _add_node(self, ent: Entity, source: str) -> str:
        key = self._resolve(ent)
        if key is None:
            key = normalize(ent.name) or ent.name
            self.nodes[key] = Node(key=key, name=ent.name, type=ent.type, id=ent.id)
        node = self.nodes[key]
        if node.type == "OTHER" and ent.type != "OTHER":
            node.type = ent.type
        node.id = node.id or ent.id
        for form in (ent.name, *ent.aliases):
            if form != node.name and form not in node.aliases:
                node.aliases.append(form)
        self._index(node)
        if source not in node.sources:
            node.sources.append(source)
        return key

    def add_source(self, source: Source) -> None:
        """Record a source's study parameters (before or after its extractions)."""
        if source.name not in self.sources:
            self.sources.append(source.name)
        self.profiles[source.name] = source

    def analyze(self, min_source_score: float = 0.0) -> None:
        """Set each edge's strength and disputes from the source scores.
        Disputed edges both stay: nothing is removed."""
        edges = list(self.edges.values())
        relations = [
            Relation(subject=e.subject, predicate=e.predicate, object=e.object,
                     subject_qualifier=e.subject_qualifier, object_qualifier=e.object_qualifier, sources=e.sources)
            for e in edges
        ]
        for e, r in zip(edges, annotate(relations, self.profiles, min_source_score)):
            e.strength, e.disputed, e.prevails = r.strength, r.disputed, r.prevails

    def add(self, source: str, chunk: str, ex: Extraction) -> None:
        """Add one chunk's extraction, attributed to ``source``."""
        if source not in self.sources:
            self.sources.append(source)
        keys = {ent.name: self._add_node(ent, source) for ent in ex.entities}
        forms = {ent.name: [ent.name, *ent.aliases] for ent in ex.entities}
        sentences = split_sentences(chunk)
        for rel in ex.relations:
            for end in (rel.subject, rel.object):
                if end not in keys:  # an extractor that didn't list it
                    keys[end] = self._add_node(Entity(name=end, type="OTHER"), source)
                    forms[end] = [end]
            s, o = keys[rel.subject], keys[rel.object]
            if s == o:
                continue
            sq, oq = rel.subject_qualifier, rel.object_qualifier
            edge = self.edges.setdefault(
                f"{s}|{rel.predicate}|{o}|{sq or ''}|{oq or ''}",
                Edge(subject=s, predicate=rel.predicate, object=o, subject_qualifier=sq, object_qualifier=oq,
                     sign=relation_sign(rel.predicate, sq, oq)),
            )
            if source not in edge.sources:
                edge.sources.append(source)
            sentence = evidence_sentence(sentences, forms[rel.subject], forms[rel.object]) or chunk[:300]
            ev = Evidence(source=source, sentence=sentence)
            if ev not in edge.evidence:
                edge.evidence.append(ev)

    @classmethod
    def from_chunks(cls, chunks: Iterable[tuple[str, str, Extraction]]) -> "SourceGraph":
        """Build from ``(source, chunk, extraction)`` triples."""
        g = cls()
        for source, chunk, ex in chunks:
            g.add(source, chunk, ex)
        return g


def _mentions(sentence: str, forms: list[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(f)}(?!\w)", sentence, re.IGNORECASE) for f in forms if f)


def evidence_sentence(sentences: list[str], subject: list[str], object_: list[str]) -> str | None:
    """The first sentence naming both ends, else one naming either."""
    both = [s for s in sentences if _mentions(s, subject) and _mentions(s, object_)]
    if both:
        return both[0]
    either = [s for s in sentences if _mentions(s, subject) or _mentions(s, object_)]
    return either[0] if either else None
