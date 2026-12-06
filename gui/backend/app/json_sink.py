"""A sink that turns extractions into a JSON-ready graph for the browser.

Lives in the GUI addon, not in the package: it registers itself through the
package's public registry, so `build("sink", "json")` works once this module
is imported.
"""

from graph_extraction.core.registry import register
from graph_extraction.core.types import Extraction
from graph_extraction.stages.sink.base import Sink


@register("sink", "json")
class JSONGraphSink(Sink):
    """Accumulates extractions into {"nodes": [...], "links": [...]}.

    Nodes are keyed by entity name; links are de-duplicated on
    (source, predicate, target). Relations that mention an entity the model
    didn't list still get a node (type "UNKNOWN") so no edge dangles.
    """

    def __init__(self):
        self._nodes: dict[str, dict] = {}
        self._links: dict[tuple, dict] = {}

    def _node(self, name: str, type_: str = "UNKNOWN") -> None:
        existing = self._nodes.get(name)
        if existing is None:
            self._nodes[name] = {"id": name, "type": type_}
        elif existing["type"] == "UNKNOWN" and type_ != "UNKNOWN":
            existing["type"] = type_

    def write(self, ex: Extraction) -> dict:
        for ent in ex.entities:
            self._node(ent.name, ent.type)
        for rel in ex.relations:
            self._node(rel.subject)
            self._node(rel.object)
            link = {"source": rel.subject, "target": rel.object, "predicate": rel.predicate}
            if rel.subject_qualifier:
                link["subject_qualifier"] = rel.subject_qualifier
            if rel.object_qualifier:
                link["object_qualifier"] = rel.object_qualifier
            self._links.setdefault(rel.key(), link)
        return self.graph

    @property
    def graph(self) -> dict:
        return {
            "nodes": list(self._nodes.values()),
            "links": list(self._links.values()),
        }
