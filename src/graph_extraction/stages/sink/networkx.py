import json
from pathlib import Path

from ...core.evidence import annotate
from ...core.registry import register
from ...core.types import Extraction, Relation
from .base import Sink

_FORMATS = (".graphml", ".gexf", ".json")
# GraphML/GEXF attributes must be scalars, so aliases are stored joined.
ALIAS_SEP = "|"


def edge_key(rel) -> str:
    """The predicate, plus qualifiers when there are any: "WORSENS",
    "WORSENS|INCREASED|" (subject increased), "CAUSES||DECREASED"."""
    if not (rel.subject_qualifier or rel.object_qualifier):
        return rel.predicate
    return f"{rel.predicate}|{rel.subject_qualifier or ''}|{rel.object_qualifier or ''}"


@register("sink", "networkx")
class NetworkXSink(Sink):
    """Accumulate extractions into a ``networkx.MultiDiGraph``.

    Nodes are entity names (attributes ``type`` and, after linking,
    ``aliases`` joined with ``|`` and ``ontology_id``); edges are keyed by
    predicate (plus qualifiers, see ``edge_key``) and carry ``predicate`` and
    any ``subject_qualifier`` / ``object_qualifier``. Nodes and edges list
    the ``sources`` that state them (joined with ``|``); edges also get
    ``strength``, ``disputed`` and, for disputes with a clear winner,
    ``prevails``. The source table with study parameters is the graph
    attribute ``sources`` (JSON), never nodes. If ``path`` is given the graph is written on ``close()``;
    the format follows the extension (.graphml, .gexf, or .json node-link).
    """

    requires = ("networkx",)

    def __init__(self, path: str | None = None):
        try:
            import networkx as nx
        except ImportError as e:
            raise ImportError(
                "NetworkXSink requires the 'networkx' extra: "
                "pip install graph-extraction[networkx]"
            ) from e
        self._nx = nx
        self.path = Path(path) if path else None
        if self.path and self.path.suffix not in _FORMATS:
            raise ValueError(
                f"Unsupported graph file type {self.path.suffix!r}; use one of {_FORMATS}"
            )
        self.graph = nx.MultiDiGraph()

    def _add_sources(self, attrs: dict, sources: list[str]) -> None:
        known = [s for s in attrs.get("sources", "").split(ALIAS_SEP) if s]
        known += [s for s in sources if s not in known]
        if known:
            attrs["sources"] = ALIAS_SEP.join(known)

    def write(self, ex: Extraction) -> None:
        for ent in ex.entities:
            if ent.name not in self.graph:
                self.graph.add_node(ent.name, type=ent.type)
            node = self.graph.nodes[ent.name]
            if node.get("type") == "OTHER" and ent.type != "OTHER":
                node["type"] = ent.type
            if ent.id:
                node["ontology_id"] = ent.id
            if ent.aliases:
                aliases = [a for a in node.get("aliases", "").split(ALIAS_SEP) if a]
                aliases += [a for a in ent.aliases if a not in aliases]
                node["aliases"] = ALIAS_SEP.join(aliases)
            self._add_sources(node, ent.sources)
        for rel in ex.relations:
            key = edge_key(rel)
            if not self.graph.has_edge(rel.subject, rel.object, key=key):
                attrs = {"predicate": rel.predicate}
                # GraphML/GEXF can't store None, so only set qualifiers that exist.
                if rel.subject_qualifier:
                    attrs["subject_qualifier"] = rel.subject_qualifier
                if rel.object_qualifier:
                    attrs["object_qualifier"] = rel.object_qualifier
                self.graph.add_edge(rel.subject, rel.object, key=key, **attrs)
            self._add_sources(self.graph.edges[rel.subject, rel.object, key], rel.sources)

    def _evidence(self) -> None:
        """Strength and disputes on every edge, and the source table on the
        graph (``graph.graph["sources"]``, a JSON list of sources)."""
        edges = list(self.graph.edges(keys=True, data=True))
        relations = [
            Relation(
                subject=s, predicate=d["predicate"], object=o,
                subject_qualifier=d.get("subject_qualifier"), object_qualifier=d.get("object_qualifier"),
                sources=[x for x in d.get("sources", "").split(ALIAS_SEP) if x],
            )
            for s, o, _, d in edges
        ]
        for (_, _, _, d), r in zip(edges, annotate(relations, self.source_table)):
            # Only what's there: GraphML can't store None, and most edges aren't disputed.
            for attr, value in (("strength", r.strength), ("disputed", r.disputed or None), ("prevails", r.prevails)):
                if value is None:
                    d.pop(attr, None)
                else:
                    d[attr] = value
        self.graph.graph["sources"] = json.dumps(
            [s.model_dump(mode="json") for s in self.source_table.values()], ensure_ascii=False
        )

    def result(self):
        self._evidence()
        return self.graph

    def close(self) -> None:
        if not self.path:
            return
        self._evidence()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        nx = self._nx
        if self.path.suffix == ".graphml":
            nx.write_graphml(self.graph, self.path)
        elif self.path.suffix == ".gexf":
            nx.write_gexf(self.graph, self.path)
        else:
            data = nx.node_link_data(self.graph, edges="links")
            data["graph"]["sources"] = json.loads(data["graph"]["sources"])  # real JSON here
            self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
