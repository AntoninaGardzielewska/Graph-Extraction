import json
from pathlib import Path

from ...core.registry import register
from ...core.types import Extraction
from .base import Sink

_FORMATS = (".graphml", ".gexf", ".json")


@register("sink", "networkx")
class NetworkXSink(Sink):
    """Accumulate extractions into a ``networkx.MultiDiGraph``.

    Nodes are entity names (attribute ``type``); edges are keyed by
    predicate. If ``path`` is given the graph is written on ``close()``;
    the format follows the extension (.graphml, .gexf, or .json node-link).
    """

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
            raise ValueError(f"Unsupported graph file type {self.path.suffix!r}; use one of {_FORMATS}")
        self.graph = nx.MultiDiGraph()

    def write(self, ex: Extraction) -> None:
        for ent in ex.entities:
            if ent.name not in self.graph:
                self.graph.add_node(ent.name, type=ent.type)
        for rel in ex.relations:
            if not self.graph.has_edge(rel.subject, rel.object, key=rel.predicate):
                self.graph.add_edge(rel.subject, rel.object, key=rel.predicate, predicate=rel.predicate)

    def result(self):
        return self.graph

    def close(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        nx = self._nx
        if self.path.suffix == ".graphml":
            nx.write_graphml(self.graph, self.path)
        elif self.path.suffix == ".gexf":
            nx.write_gexf(self.graph, self.path)
        else:
            data = nx.node_link_data(self.graph, edges="links")
            self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
