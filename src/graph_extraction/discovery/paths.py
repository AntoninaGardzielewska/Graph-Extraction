"""Find paths that exist only when several sources are combined.

The graph is walked as undirected by default, so every shape is found: a
chain a -> b -> c (a acts on c through b), a shared target a -> b <- c (a
and c both act on b) and a common cause a <- b -> c (b acts on both). Only
chains get an effect ("may alleviate"): in the other shapes the ends are
linked, not one acting on the other.

A path a -> b -> c is *cross-source* when no single source states all of its
edges: source A says a -> b and source B says b -> c. If one source says the
whole path (even if others repeat parts of it), it is already known and is
not reported.
"""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from .graph import Edge, Evidence, Node, SourceGraph


_ARROWS = {"INCREASED": "↑", "DECREASED": "↓"}


def qualifier_mark(q: str | None) -> str:
    return "" if q is None else _ARROWS.get(q, q.lower())


class Hop(BaseModel):
    subject: str  # display names, in the order the edge was stated
    predicate: str
    object: str
    subject_qualifier: str | None = None
    object_qualifier: str | None = None
    sign: int | None = None
    reversed: bool = False  # walked against the arrow (undirected or symmetric)
    # forward: along the arrow; backward: against it; either: a symmetric
    # predicate such as ASSOCIATED_WITH, which states no direction.
    direction: Literal["forward", "backward", "either"] = "forward"
    sources: list[str]
    evidence: list[Evidence]
    strength: float | None = None
    disputed: bool = False
    prevails: bool | None = None

    def label(self) -> str:
        """Predicate with qualifiers: "↑WORSENS" = high subject worsens."""
        return f"{qualifier_mark(self.subject_qualifier)}{self.predicate}{qualifier_mark(self.object_qualifier)}"


# End types for which an increase reads as "worsen" and a decrease as "alleviate".
CONDITION_TYPES = {"DISEASE", "DISORDER", "PHENOTYPE", "SYMPTOM", "SIGN", "CONDITION", "SYNDROME", "PATHOLOGY", "ADVERSE_EVENT"}


class PathNode(BaseModel):
    name: str
    type: str
    id: str | None = None


Shape = Literal["chain", "shared_target", "common_cause", "mixed"]


class DiscoveredPath(BaseModel):
    nodes: list[PathNode]
    hops: list[Hop]
    sources: list[str]  # every source contributing an edge
    # chain: a -> b -> c; shared_target: a -> b <- c; common_cause: a <- b -> c;
    # mixed: a longer path that changes direction more than once.
    shape: Shape = "chain"
    # What the chain suggests the first entity does to the last: the product
    # of the hop signs; None when any hop's direction of effect is unknown.
    effect: Literal["increase", "decrease"] | None = None
    effect_label: str | None = None  # "may alleviate", "may worsen", "may increase"...
    strength: float | None = None  # of its weakest hop
    disputed: bool = False  # a hop is disputed (and isn't the weaker side)
    contradicted: bool = False  # a hop is the weaker side of a dispute

    def describe(self) -> str:
        out = self.nodes[0].name
        for hop, node in zip(self.hops, self.nodes[1:]):
            out += f" <-{hop.label()}- {node.name}" if hop.reversed else f" -{hop.label()}-> {node.name}"
        return out + (f"  => {self.effect_label}" if self.effect_label else "")


class PathOptions(BaseModel):
    max_hops: int = Field(2, ge=2, le=5)
    # Walk relations both ways, finding every shape (see the module docs).
    # False only follows the arrows: chains only.
    undirected: bool = True
    minimal: bool = True  # drop paths that only extend a shorter cross-source path
    # Walked both ways even in a directed search: "A ASSOCIATED_WITH B" says
    # nothing about direction.
    symmetric_predicates: list[str] = Field(
        default_factory=lambda: [
            "ASSOCIATED_WITH", "CORRELATED_WITH", "INTERACTS_WITH", "RELATED_TO", "LINKED_TO",
            "COOCCURS_WITH", "COEXPRESSED_WITH", "SIMILAR_TO", "BINDS", "BINDS_TO",
        ]
    )
    start_types: list[str] | None = None  # e.g. [CHEMICAL]
    end_types: list[str] | None = None  # e.g. [DISEASE]
    limit: int | None = Field(1000, gt=0)
    # Ignore sources scoring below this when weighing relations; relations
    # only such sources state are left out of paths (they stay in the graph).
    min_source_score: float = Field(0.0, ge=0)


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

    # node key -> [(edge, next node key, reversed)]
    symmetric = {p.upper() for p in opts.symmetric_predicates}
    adjacency: dict[str, list[tuple[Edge, str, bool]]] = defaultdict(list)
    for edge in graph.edges.values():
        if opts.min_source_score > 0 and edge.strength == 0:
            continue  # only weak sources state it
        adjacency[edge.subject].append((edge, edge.object, False))
        if opts.undirected or edge.predicate in symmetric:
            adjacency[edge.object].append((edge, edge.subject, True))

    found: list[tuple[list[str], list[tuple[Edge, bool]]]] = []
    seen: set[tuple] = set()

    def visit(nodes: list[str], steps: list[tuple[Edge, bool]]) -> None:
        edges = [e for e, _ in steps]
        if len(steps) >= 2 and not _common(edges):
            # Cross-source. Minimal: the suffix must be single-source too (the
            # prefix is, or the search would have stopped there).
            if not opts.minimal or _common(edges[1:]):
                key = tuple((e.subject, e.predicate, e.object, e.subject_qualifier, e.object_qualifier) for e in edges)
                if opts.undirected or all(e.predicate in symmetric for e in edges):
                    key = min(key, key[::-1])  # the same path walked backwards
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

    paths = []
    for nodes, steps in found:
        path = _to_path(graph, nodes, steps, symmetric)
        if opts.start_types or opts.end_types:
            # A chain reads one way; other shapes may be read from either end.
            ends = [path] if path.shape == "chain" else [path, reverse_path(path)]
            path = next((p for p in ends if _types_match(p, opts)), None)
        if path is not None:
            paths.append(path)
    # Paths resting on the weaker side of a dispute last; then shortest, then
    # strongest (the weakest hop's strength; evidence count without scores).
    paths.sort(
        key=lambda p: (
            p.contradicted,
            len(p.hops),
            -(p.strength if p.strength is not None else min(len(h.evidence) for h in p.hops)),
            p.describe(),
        )
    )
    return paths[: opts.limit] if opts.limit else paths


def _node(n: Node) -> PathNode:
    return PathNode(name=n.name, type=n.type, id=n.id)


def _types_match(path: DiscoveredPath, opts: PathOptions) -> bool:
    starts = {t.upper() for t in opts.start_types or []}
    ends = {t.upper() for t in opts.end_types or []}
    return (not starts or path.nodes[0].type in starts) and (not ends or path.nodes[-1].type in ends)


def _shape(directions: list[str]) -> str:
    """chain, shared_target (arrows meet), common_cause (arrows part) or mixed.
    Direction-free hops (either) fit any shape."""
    turns = [d for d in directions if d != "either"]
    runs = [d for i, d in enumerate(turns) if i == 0 or d != turns[i - 1]]
    if len(runs) <= 1:
        return "chain"
    if runs == ["forward", "backward"]:
        return "shared_target"
    if runs == ["backward", "forward"]:
        return "common_cause"
    return "mixed"


_FLIP = {"forward": "backward", "backward": "forward", "either": "either"}


def reverse_path(path: DiscoveredPath) -> DiscoveredPath:
    """The same path read from the other end."""
    hops = [h.model_copy(update={"reversed": not h.reversed, "direction": _FLIP[h.direction]}) for h in reversed(path.hops)]
    nodes = list(reversed(path.nodes))
    return _finish(path.model_copy(update={"nodes": nodes, "hops": hops}))


def _finish(path: DiscoveredPath) -> DiscoveredPath:
    """Shape and effect from the hops; only a chain has an effect."""
    path.shape = _shape([h.direction for h in path.hops])
    if path.shape == "chain":
        path.effect, path.effect_label = path_effect(path.hops, path.nodes[-1].type)
    else:
        path.effect = path.effect_label = None
    return path


def _to_path(graph: SourceGraph, nodes: list[str], steps: list[tuple[Edge, bool]], symmetric: set[str] = frozenset()) -> DiscoveredPath:
    hops = [
        Hop(
            subject=graph.nodes[e.subject].name,
            predicate=e.predicate,
            object=graph.nodes[e.object].name,
            subject_qualifier=e.subject_qualifier,
            object_qualifier=e.object_qualifier,
            sign=e.sign,
            reversed=rev,
            sources=list(e.sources),
            evidence=list(e.evidence),
            strength=e.strength,
            disputed=e.disputed,
            prevails=e.prevails,
            direction="either" if e.predicate in symmetric else "backward" if rev else "forward",
        )
        for e, rev in steps
    ]
    sources = list(dict.fromkeys(s for e, _ in steps for s in e.sources))
    path_nodes = [_node(graph.nodes[k]) for k in nodes]
    strengths = [h.strength for h in hops]
    path = _finish(DiscoveredPath(
        nodes=path_nodes,
        hops=hops,
        sources=sources,
        strength=None if None in strengths else min(strengths),
        disputed=any(h.disputed and h.prevails is not False for h in hops),
        contradicted=any(h.prevails is False for h in hops),
    ))
    # A chain found back to front (c <- b <- a) is turned to read a -> b -> c.
    if path.shape == "chain" and any(h.direction == "backward" for h in hops):
        path = reverse_path(path)
    return path


def path_effect(hops: list[Hop], end_type: str) -> tuple[str | None, str | None]:
    """Multiply the hop signs: fish oil REDUCES (-) blood viscosity, high
    viscosity WORSENS (+) Raynaud's -> decrease -> "may alleviate".

    A hop walked backwards keeps its sign: its predicate is symmetric or the
    search is undirected, so the sign is a correlation either way.
    """
    sign = 1
    for h in hops:
        if h.sign is None:
            return None, None
        sign *= h.sign
    effect = "increase" if sign > 0 else "decrease"
    if end_type.upper() in CONDITION_TYPES:
        return effect, "may worsen" if sign > 0 else "may alleviate"
    return effect, f"may {effect}"
