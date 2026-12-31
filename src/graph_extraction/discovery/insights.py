"""What the merged graph says about the state of knowledge, beyond paths.

- **Clusters**: areas of knowledge, groups of entities densely related to
  each other (Louvain communities, ignoring arrow direction).
- **Bottlenecks**: two clusters joined by only one relation (or a few, see
  ``max_links``), or a single relation whose removal splits the graph. The
  sources say a lot within each area and little about how they connect: a
  place to look for missing knowledge. A bottleneck stated by one source
  only is the thinnest.
- **Islands**: areas with no relation at all to the rest of the graph.
- **Connectors**: entities that lie on many of the shortest routes between
  others (betweenness centrality), the concepts that tie the areas together.
- **Consensus**: relations stated by several sources, the best-supported
  claims; how many claims rest on a single source.
- **Disputes**: pairs of entities that sources relate with opposite effects.
"""

import networkx as nx
from pydantic import BaseModel, Field

from .graph import Edge, SourceGraph


class InsightOptions(BaseModel):
    min_cluster_size: int = Field(3, ge=2)  # smaller groups aren't areas of knowledge
    max_links: int = Field(1, ge=1)  # clusters joined by at most this many relations are a bottleneck
    resolution: float = Field(1.0, gt=0)  # higher: more, smaller clusters
    top_connectors: int = Field(10, ge=0)
    top_consensus: int = Field(20, ge=0)


class EdgeRef(BaseModel):
    """A relation, by display names (as the GUI draws it)."""

    subject: str
    predicate: str
    object: str
    subject_qualifier: str | None = None
    object_qualifier: str | None = None
    sources: list[str] = Field(default_factory=list)
    disputed: bool = False
    prevails: bool | None = None

    def describe(self) -> str:
        mark = {"INCREASED": "↑", "DECREASED": "↓"}
        q = lambda v: mark.get(v, v.lower()) if v else ""  # noqa: E731
        return f"{self.subject} -{q(self.subject_qualifier)}{self.predicate}{q(self.object_qualifier)}-> {self.object}"


class Area(BaseModel):
    """A group of entities: a cluster, or one side of a bottleneck."""

    nodes: list[str]  # display names, most connected first
    sources: list[str]  # sources stating relations inside it
    cluster: int | None = None  # index in Insights.clusters, when it is one

    @property
    def label(self) -> str:
        head = ", ".join(self.nodes[:3])
        return head + (f" (+{len(self.nodes) - 3})" if len(self.nodes) > 3 else "")


class Bottleneck(BaseModel):
    areas: tuple[Area, Area]
    links: list[EdgeRef]  # every relation between the two areas
    sources: list[str]  # the sources behind those links
    bridge: bool = False  # a single relation whose removal splits the graph

    def describe(self) -> str:
        a, b = self.areas
        via = "; ".join(f"{e.describe()} [{_n(len(e.sources), 'source')}]" for e in self.links)
        return f"{a.label}  <->  {b.label}\n      only via {via}"


class Connector(BaseModel):
    node: str
    type: str
    betweenness: float  # share of shortest routes through it (0-1)
    degree: int
    clusters: int  # clusters among its neighbours, its own included
    sources: list[str]


class Dispute(BaseModel):
    subject: str
    object: str
    edges: list[EdgeRef]


class Insights(BaseModel):
    clusters: list[Area]
    bottlenecks: list[Bottleneck]
    islands: list[Area]  # areas not connected to the largest one
    connectors: list[Connector]
    consensus: list[EdgeRef]  # stated by 2+ sources, most first
    single_source: int  # relations only one source states
    disputes: list[Dispute]

    def summary(self, max_items: int = 5) -> str:
        lines = [_n(len(self.clusters), "knowledge cluster")]
        for i, c in enumerate(self.clusters[:max_items]):
            lines.append(f"  {i + 1}. {c.label}  [{_n(len(c.nodes), 'entity').replace('entitys', 'entities')}, {_n(len(c.sources), 'source')}]")
        if self.bottlenecks:
            lines.append(f"\n{_n(len(self.bottlenecks), 'bottleneck')} (areas joined by little evidence; worth investigating)")
            for b in self.bottlenecks[:max_items]:
                lines.append(f"  {b.describe()}" + ("  (a bridge: the only route)" if b.bridge else ""))
        if self.islands:
            lines.append(f"\n{_n(len(self.islands), 'unconnected area')}")
            lines += [f"  {a.label}" for a in self.islands[:max_items]]
        if self.connectors:
            lines.append("\nKey connectors")
            lines += [
                f"  {c.node} ({c.type}): touches {_n(c.clusters, 'cluster')}, betweenness {c.betweenness:.2f}"
                for c in self.connectors[:max_items]
            ]
        if self.consensus:
            lines.append("\nBest-supported relations")
            lines += [f"  {e.describe()}  [{len(e.sources)} sources]" for e in self.consensus[:max_items]]
        if self.single_source:
            lines.append(f"  {_n(self.single_source, 'relation')} rest{'s' * (self.single_source == 1)} on a single source")
        if self.disputes:
            lines.append(f"\n{_n(len(self.disputes), 'dispute')}")
            lines += [f"  {d.subject} / {d.object}: " + " vs ".join(e.describe() for e in d.edges) for d in self.disputes[:max_items]]
        return "\n".join(lines)


def _ref(graph: SourceGraph, e: Edge) -> EdgeRef:
    return EdgeRef(
        subject=graph.nodes[e.subject].name,
        predicate=e.predicate,
        object=graph.nodes[e.object].name,
        subject_qualifier=e.subject_qualifier,
        object_qualifier=e.object_qualifier,
        sources=list(e.sources),
        disputed=e.disputed,
        prevails=e.prevails,
    )


def _undirected(graph: SourceGraph) -> nx.Graph:
    """One undirected edge per related pair, weighted by its sources."""
    g = nx.Graph()
    g.add_nodes_from(graph.nodes)
    for e in graph.edges.values():
        if g.has_edge(e.subject, e.object):
            data = g.edges[e.subject, e.object]
            data["edges"].append(e)
            data["sources"] |= set(e.sources)
        else:
            g.add_edge(e.subject, e.object, edges=[e], sources=set(e.sources))
    for _, _, data in g.edges(data=True):
        data["weight"] = max(len(data["sources"]), 1)
    return g


def _area(graph: SourceGraph, g: nx.Graph, nodes, cluster: int | None = None) -> Area:
    ordered = sorted(nodes, key=lambda n: (-g.degree(n), graph.nodes[n].name.lower()))
    sources = sorted({s for u, v, d in g.subgraph(nodes).edges(data=True) for s in d["sources"]})
    return Area(nodes=[graph.nodes[n].name for n in ordered], sources=sources, cluster=cluster)


def _keys(graph: SourceGraph, b: Bottleneck) -> list[list[str]]:
    by_name = {n.name: k for k, n in graph.nodes.items()}
    return [[by_name[name] for name in area.nodes] for area in b.areas]


def _similar(a: set, b: set) -> bool:
    return len(a & b) / len(a | b) >= 0.6


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def analyze_graph(graph: SourceGraph, options: InsightOptions | None = None) -> Insights:
    """Clusters, bottlenecks, islands, connectors, consensus and disputes."""
    opts = options or InsightOptions()
    g = _undirected(graph)
    connected = g.subgraph([n for n in g if g.degree(n) > 0])

    # Clusters: communities of the related entities, big enough to be areas.
    communities = (
        nx.community.louvain_communities(connected, weight="weight", resolution=opts.resolution, seed=0)
        if connected.number_of_edges()
        else []
    )
    big = sorted((c for c in communities if len(c) >= opts.min_cluster_size), key=len, reverse=True)
    cluster_of = {n: i for i, c in enumerate(big) for n in c}
    clusters = [_area(graph, g, c, i) for i, c in enumerate(big)]

    # Bottlenecks between clusters: few relations from one to the other.
    between: dict[tuple[int, int], list[tuple]] = {}
    for u, v, data in connected.edges(data=True):
        a, b = cluster_of.get(u), cluster_of.get(v)
        if a is not None and b is not None and a != b:
            between.setdefault((min(a, b), max(a, b)), []).append((u, v, data))
    bridges = {frozenset(e) for e in nx.bridges(connected)} if connected.number_of_edges() else set()
    bottlenecks: list[Bottleneck] = []
    covered: set[frozenset] = set()
    for (a, b), pairs in between.items():
        if len(pairs) > opts.max_links:
            continue
        edges = [e for _, _, d in pairs for e in d["edges"]]
        covered |= {frozenset((u, v)) for u, v, _ in pairs}
        bottlenecks.append(
            Bottleneck(
                areas=(clusters[a], clusters[b]),
                links=[_ref(graph, e) for e in edges],
                sources=sorted({s for e in edges for s in e.sources}),
                bridge=len(pairs) == 1 and frozenset(pairs[0][:2]) in bridges,
            )
        )

    # Single relations that split the graph into two areas, inside a cluster
    # or between small groups the clustering left out.
    for pair in bridges - covered:
        u, v = tuple(pair)
        cut = connected.copy()
        cut.remove_edge(u, v)
        sides = [nx.node_connected_component(cut, u), nx.node_connected_component(cut, v)]
        if min(len(s) for s in sides) < opts.min_cluster_size:
            continue
        # Bridges in a row ("A -> x -> B") cut off nearly the same area: one is enough.
        small = min(sides, key=len)
        if any(_similar(small, set(area)) for found in bottlenecks for area in _keys(graph, found)):
            continue
        edges = connected.edges[u, v]["edges"]
        bottlenecks.append(
            Bottleneck(
                areas=(_area(graph, g, sides[0]), _area(graph, g, sides[1])),
                links=[_ref(graph, e) for e in edges],
                sources=sorted({s for e in edges for s in e.sources}),
                bridge=True,
            )
        )
    # Biggest areas joined by the least evidence first.
    bottlenecks.sort(key=lambda b: (-min(len(b.areas[0].nodes), len(b.areas[1].nodes)), len(b.sources), len(b.links)))

    # Islands: components apart from the largest one.
    components = sorted(nx.connected_components(connected), key=len, reverse=True)
    islands = [_area(graph, g, c) for c in components[1:] if len(c) >= opts.min_cluster_size]

    # Connectors: betweenness on the simple undirected graph.
    centrality = nx.betweenness_centrality(connected) if connected.number_of_nodes() > 2 else {}
    connectors = []
    for n, score in sorted(centrality.items(), key=lambda x: -x[1])[: opts.top_connectors]:
        if score <= 0:
            break
        around = {cluster_of[m] for m in (n, *connected.neighbors(n)) if m in cluster_of}
        node = graph.nodes[n]
        connectors.append(
            Connector(node=node.name, type=node.type, betweenness=round(score, 4),
                      degree=connected.degree(n), clusters=len(around), sources=list(node.sources))
        )

    # Consensus and single-source claims.
    edges = list(graph.edges.values())
    supported = sorted((e for e in edges if len(e.sources) >= 2), key=lambda e: (-len(e.sources), -(e.strength or 0)))
    consensus = [_ref(graph, e) for e in supported[: opts.top_consensus]]
    single = sum(1 for e in edges if len(e.sources) <= 1)

    # Disputes: disputed edges grouped by the pair they relate.
    by_pair: dict[frozenset, list[Edge]] = {}
    for e in edges:
        if e.disputed:
            by_pair.setdefault(frozenset((e.subject, e.object)), []).append(e)
    disputes = [
        Dispute(subject=graph.nodes[group[0].subject].name, object=graph.nodes[group[0].object].name,
                edges=[_ref(graph, e) for e in group])
        for group in by_pair.values()
    ]

    return Insights(
        clusters=clusters,
        bottlenecks=bottlenecks,
        islands=islands,
        connectors=connectors,
        consensus=consensus,
        single_source=single,
        disputes=disputes,
    )
