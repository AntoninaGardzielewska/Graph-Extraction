"""Find paths that exist only when several sources are combined.

A path a -> b -> c is *cross-source* when no single source states all of its
edges: source A says a -> b and source B says b -> c. If one source says the
whole path (even if others repeat parts of it), it is already known and is
not reported.
"""

from collections import defaultdict

from pydantic import BaseModel, Field

from .graph import Edge, Evidence, Node, SourceGraph


class Hop(BaseModel):
    subject: str  # display names, in the order the edge was stated
    predicate: str
    object: str
    reversed: bool = False  # walked against the arrow (undirected search)
    sources: list[str]
    evidence: list[Evidence]


class PathNode(BaseModel):
    name: str
    type: str
    id: str | None = None


class DiscoveredPath(BaseModel):
    nodes: list[PathNode]
    hops: list[Hop]
    sources: list[str]  # every source contributing an edge

    def describe(self) -> str:
        out = self.nodes[0].name
        for hop, node in zip(self.hops, self.nodes[1:]):
            out += f" <-{hop.predicate}- {node.name}" if hop.reversed else f" -{hop.predicate}-> {node.name}"
        return out


class PathOptions(BaseModel):
    max_hops: int = Field(2, ge=2, le=5)
    undirected: bool = False  # also walk edges against their direction
    minimal: bool = True  # drop paths that only extend a shorter cross-source path
    start_types: list[str] | None = None  # e.g. [CHEMICAL]
    end_types: list[str] | None = None  # e.g. [DISEASE]
    limit: int | None = Field(1000, gt=0)


def _common(edges: list[Edge]) -> set[str]:
    """Sources that state every edge."""
    common = set(edges[0].sources)
    for e in edges[1:]:
        common &= set(e.sources)
    return common


def find_paths(graph: SourceGraph, options: PathOptions | None = None) -> list[DiscoveredPath]:
    """All simple paths of 2..max_hops edges that no single source states.

    With ``minimal`` (the default) a path is only reported if dropping its
    first or its last edge leaves a path some single source states, so each
    reported path joins sources at exactly the points that make it new
    instead of also listing every longer path through it.
    """
    opts = options or PathOptions()
    starts = {t.upper() for t in opts.start_types} if opts.start_types else None
    ends = {t.upper() for t in opts.end_types} if opts.end_types else None

    # node key -> [(edge, next node key, reversed)]
    adjacency: dict[str, list[tuple[Edge, str, bool]]] = defaultdict(list)
    for edge in graph.edges.values():
        adjacency[edge.subject].append((edge, edge.object, False))
        if opts.undirected:
            adjacency[edge.object].append((edge, edge.subject, True))

    found: list[tuple[list[str], list[tuple[Edge, bool]]]] = []
    seen: set[tuple] = set()

    def visit(nodes: list[str], steps: list[tuple[Edge, bool]]) -> None:
        edges = [e for e, _ in steps]
        if len(steps) >= 2 and not _common(edges):
            # Cross-source. Minimal: the suffix must be single-source too (the
            # prefix is, or the search would have stopped there).
            if not opts.minimal or _common(edges[1:]):
                if (not starts or graph.nodes[nodes[0]].type in starts) and (
                    not ends or graph.nodes[nodes[-1]].type in ends
                ):
                    key = tuple((e.subject, e.predicate, e.object) for e in edges)
                    if opts.undirected:
                        key = min(key, key[::-1])
                    if key not in seen:
                        seen.add(key)
                        found.append((list(nodes), list(steps)))
            if opts.minimal:
                return  # every extension has this cross-source prefix
        if len(steps) == opts.max_hops:
            return
        for edge, nxt, rev in adjacency[nodes[-1]]:
            if nxt not in nodes:
                nodes.append(nxt)
                steps.append((edge, rev))
                visit(nodes, steps)
                nodes.pop()
                steps.pop()

    for start in list(adjacency):
        visit([start], [])

    paths = [_to_path(graph, nodes, steps) for nodes, steps in found]
    # Shortest first, then the best supported (more evidence per hop).
    paths.sort(key=lambda p: (len(p.hops), -min(len(h.evidence) for h in p.hops), p.describe()))
    return paths[: opts.limit] if opts.limit else paths


def _node(n: Node) -> PathNode:
    return PathNode(name=n.name, type=n.type, id=n.id)


def _to_path(graph: SourceGraph, nodes: list[str], steps: list[tuple[Edge, bool]]) -> DiscoveredPath:
    hops = [
        Hop(
            subject=graph.nodes[e.subject].name,
            predicate=e.predicate,
            object=graph.nodes[e.object].name,
            reversed=rev,
            sources=list(e.sources),
            evidence=list(e.evidence),
        )
        for e, rev in steps
    ]
    sources = list(dict.fromkeys(s for e, _ in steps for s in e.sources))
    return DiscoveredPath(nodes=[_node(graph.nodes[k]) for k in nodes], hops=hops, sources=sources)
