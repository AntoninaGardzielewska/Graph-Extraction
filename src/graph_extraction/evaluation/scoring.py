"""Score a predicted Extraction against a gold one. Pure: no pipeline, no LLM.

The matching rules are in the README ("Evaluation").
"""

import re
import unicodedata
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..core.types import Entity, Extraction, Relation
from .metrics import Metrics, Typing, breakdown, prf, ratio

MatchKind = Literal["exact", "fuzzy"]


class MatchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: MatchKind = "exact"
    fuzzy_threshold: float = Field(0.8, gt=0, le=1)
    case_insensitive: bool = True
    use_aliases: bool = True
    require_type: bool = False  # relation endpoints must also have the gold type


class Match(BaseModel):
    gold: Entity | Relation
    predicted: Entity | Relation
    match: MatchKind


class EntityMiss(Entity):
    reason: str | None = None  # FPs: duplicate | no_match


class RelationMiss(Relation):
    # FPs: unresolved_endpoint | duplicate | wrong_predicate | reversed | no_gold_relation
    # FNs: entity_missed | relation_missed
    reason: str


class Alignment(BaseModel):
    matches: list[Match] = []
    false_positives: list[EntityMiss | RelationMiss] = []
    false_negatives: list[EntityMiss | RelationMiss] = []


class Score(BaseModel):
    exact: Metrics
    fuzzy: Metrics | None = None  # only with match="fuzzy"
    entities: Alignment
    relations: Alignment


def normalize(name: str, case_insensitive: bool = True) -> str:
    """NFKC, punctuation (hyphens, en dashes, brackets...) to spaces, whitespace collapsed, case folded."""
    s = "".join(" " if unicodedata.category(c)[0] == "P" else c for c in unicodedata.normalize("NFKC", name))
    s = " ".join(s.split())
    return s.casefold() if case_insensitive else s


def label(s: str) -> str:
    """UPPER_SNAKE_CASE form of a type or predicate."""
    return re.sub(r"[\W_]+", "_", s).strip("_").upper()


def token_overlap(a: str, b: str) -> float:
    """2 * |common tokens| / (|a| + |b|) of two normalised names."""
    ta, tb = a.split(), b.split()
    return ratio(2 * sum((Counter(ta) & Counter(tb)).values()), len(ta) + len(tb))


def contains_words(a: str, b: str) -> bool:
    """One normalised name occurs in the other as a run of whole words."""
    short, long = sorted((a.split(), b.split()), key=len)
    return bool(short) and any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def _forms(e: Entity, opts: MatchOptions | None = None) -> set[str]:
    names = [e.name, *e.aliases] if opts is None or opts.use_aliases else [e.name]
    return {n for n in (normalize(x, opts is None or opts.case_insensitive) for x in names) if n}


def _lookup(entities: list[Entity]):
    """Endpoint name -> index of the entity it names (exact name first, then any name or alias)."""
    names, forms = {}, {}
    for i, e in enumerate(entities):
        names.setdefault(e.name, i)
        for f in _forms(e):
            forms.setdefault(f, i)
    return lambda name: names.get(name, forms.get(normalize(name)))


def _key(r: Relation, find) -> tuple[int, str, int] | None:
    s, o = find(r.subject), find(r.object)
    return None if s is None or o is None else (s, label(r.predicate), o)


def align(gold: Extraction, pred: Extraction, opts: MatchOptions) -> tuple[Alignment, Alignment]:
    """Align predicted entities and relations one-to-one with the gold ones."""
    G, P = gold.entities, pred.entities
    gforms, pforms = [_forms(e, opts) for e in G], [_forms(e, opts) for e in P]
    exact = [[gi for gi, g in enumerate(gforms) if p & g] for p in pforms]

    # Exact candidates in prediction order, then fuzzy ones (for predictions with
    # no exact candidate) from the best token overlap down.
    cands = [(0, 0.0, pi, gi) for pi, gis in enumerate(exact) for gi in gis]
    if opts.match == "fuzzy":
        for pi, p in enumerate(pforms):
            for gi, g in enumerate(gforms if not exact[pi] else []):
                s = max(
                    (token_overlap(a, b) for a in p for b in g
                     if contains_words(a, b) or token_overlap(a, b) >= opts.fuzzy_threshold),
                    default=0,
                )
                if s:
                    cands.append((1, -s, pi, gi))
    matched: dict[int, tuple[int, MatchKind]] = {}
    taken: set[int] = set()
    for tier, _, pi, gi in sorted(cands):
        if pi not in matched and gi not in taken:
            matched[pi] = (gi, "fuzzy" if tier else "exact")
            taken.add(gi)

    # Each predicted entity's gold node: its match, or for a duplicate what it exactly matches.
    node = {}
    for pi, e in enumerate(P):
        gi = matched[pi][0] if pi in matched else (exact[pi][0] if exact[pi] else None)
        if gi is not None and not (opts.require_type and label(e.type) != label(G[gi].type)):
            node[pi] = gi
    fuzzy_ents = {pi for pi, (_, kind) in matched.items() if kind == "fuzzy"}

    find, find_gold = _lookup(P), _lookup(G)
    gkeys = [_key(r, find_gold) for r in gold.relations]
    pkeys = [_key(r, lambda name: node.get(find(name))) for r in pred.relations]
    kinds = ["fuzzy" if {find(r.subject), find(r.object)} & fuzzy_ents else "exact" for r in pred.relations]
    rel_matched: dict[int, int] = {}
    for ri in sorted((ri for ri, k in enumerate(pkeys) if k), key=lambda ri: (kinds[ri] == "fuzzy", ri)):
        gri = next((i for i, k in enumerate(gkeys) if k == pkeys[ri] and i not in rel_matched.values()), None)
        if gri is not None:
            rel_matched[ri] = gri

    pairs = {(k[0], k[2]) for k in gkeys if k}
    found = set(node.values())

    def fp_reason(k):
        if k is None:
            return "unresolved_endpoint"
        if k in gkeys:
            return "duplicate"
        return "wrong_predicate" if (k[0], k[2]) in pairs else "reversed" if (k[2], k[0]) in pairs else "no_gold_relation"

    entities = Alignment(
        matches=[Match(gold=G[gi], predicted=P[pi], match=kind) for pi, (gi, kind) in sorted(matched.items(), key=lambda m: m[1])],
        false_positives=[
            EntityMiss(**e.model_dump(), reason="duplicate" if exact[pi] else "no_match")
            for pi, e in enumerate(P) if pi not in matched
        ],
        false_negatives=[EntityMiss(**e.model_dump()) for gi, e in enumerate(G) if gi not in taken],
    )
    relations = Alignment(
        matches=[Match(gold=gold.relations[gri], predicted=pred.relations[ri], match=kinds[ri]) for ri, gri in rel_matched.items()],
        false_positives=[
            RelationMiss(**r.model_dump(), reason=fp_reason(pkeys[ri]))
            for ri, r in enumerate(pred.relations) if ri not in rel_matched
        ],
        false_negatives=[
            RelationMiss(**r.model_dump(), reason="relation_missed" if k and {k[0], k[2]} <= found else "entity_missed")
            for gri, (r, k) in enumerate(zip(gold.relations, gkeys)) if gri not in rel_matched.values()
        ],
    )
    return entities, relations


def metrics(entities: Alignment, relations: Alignment, fuzzy: bool = False) -> Metrics:
    """Metrics of an alignment. Unless ``fuzzy``, a fuzzy match counts as one FP plus one FN."""

    def tally(al: Alignment, key):
        tp, fp, fn, counted = Counter(), Counter(), Counter(), []
        for m in al.matches:
            ok = fuzzy or m.match == "exact"
            if ok:
                counted.append(m)
            if ok and key(m.gold) == key(m.predicted):
                tp[key(m.gold)] += 1
            else:
                fp[key(m.predicted)] += 1
                fn[key(m.gold)] += 1
        fp.update(key(x) for x in al.false_positives)
        fn.update(key(x) for x in al.false_negatives)
        return breakdown(tp, fp, fn), counted

    types, ents = tally(entities, lambda e: label(e.type))
    predicates, _ = tally(relations, lambda r: label(r.predicate))
    confusion: dict[str, dict[str, int]] = {}
    for m in ents:
        row = confusion.setdefault(label(m.gold.type), {})
        row[label(m.predicted.type)] = row.get(label(m.predicted.type), 0) + 1
    correct = sum(row.get(g, 0) for g, row in confusion.items())
    uncounted = len(entities.matches) - len(ents)
    return Metrics(
        entities=prf(len(ents), len(entities.false_positives) + uncounted, len(entities.false_negatives) + uncounted),
        entities_typed=types.micro,
        relations=predicates.micro,
        entity_types=types,
        predicates=predicates,
        typing=Typing(accuracy=ratio(correct, len(ents)), confusion=confusion),
    )


def score(gold: Extraction, pred: Extraction, options: MatchOptions | None = None, **kwargs) -> Score:
    """Score ``pred`` against ``gold``; options as a ``MatchOptions`` or keywords (``match="fuzzy"``)."""
    opts = options or MatchOptions(**kwargs)
    entities, relations = align(gold, pred, opts)
    return Score(
        exact=metrics(entities, relations),
        fuzzy=metrics(entities, relations, fuzzy=True) if opts.match == "fuzzy" else None,
        entities=entities,
        relations=relations,
    )
