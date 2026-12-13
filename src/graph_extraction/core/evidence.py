"""How strongly each relation is supported, and where sources disagree.

A relation's ``strength`` is the summed score of the sources that state it,
so independent confirmation adds up. Two relations between the same subject
and object with opposite effects (REDUCES vs INCREASES) are ``disputed``:
both stay in the graph, and the better supported side ``prevails`` (on a
draw, neither). Nothing is ever removed here.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping

from .qualifiers import relation_sign
from .sources import Source
from .types import Relation

# Sides whose strengths differ by less than this share of the stronger one draw.
DRAW_MARGIN = 0.2


def source_score(name: str, sources: Mapping[str, Source], min_score: float = 0.0) -> float:
    """A source's score, or 0 below ``min_score``; unknown sources weigh 1."""
    src = sources.get(name)
    value = src.score if src is not None else 1.0
    return value if value >= min_score else 0.0


def annotate(
    relations: Iterable[Relation],
    sources: Mapping[str, Source],
    min_source_score: float = 0.0,
    draw_margin: float = DRAW_MARGIN,
) -> list[Relation]:
    """Set ``strength``, ``disputed`` and ``prevails`` on each relation (in place)."""
    relations = list(relations)
    for r in relations:
        r.strength = round(sum(source_score(s, sources, min_source_score) for s in r.sources), 3) if r.sources else None
        r.disputed, r.prevails = False, None

    # Signed statements per (subject, object): the effect each claims.
    by_pair: dict[tuple[str, str], list[tuple[Relation, int]]] = defaultdict(list)
    for r in relations:
        sign = relation_sign(r.predicate, r.subject_qualifier, r.object_qualifier)
        if sign is not None:
            by_pair[(r.subject, r.object)].append((r, sign))

    for claims in by_pair.values():
        if len({sign for _, sign in claims}) < 2:
            continue
        side = {+1: 0.0, -1: 0.0}
        for r, sign in claims:
            side[sign] += r.strength if r.strength is not None else 1.0
        stronger = max(side.values())
        draw = stronger == 0 or abs(side[+1] - side[-1]) < draw_margin * stronger
        winner = None if draw else (+1 if side[+1] > side[-1] else -1)
        for r, sign in claims:
            r.disputed = True
            r.prevails = None if winner is None else sign == winner
    return relations
