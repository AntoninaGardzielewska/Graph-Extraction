"""Score a predicted Extraction against a gold one. Pure: no pipeline, no LLM.

The matching rules are in the README ("Evaluation").
"""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..core.types import Entity, Extraction, Relation
from .metrics import Metrics, Typing, breakdown, prf, ratio

MatchKind = Literal["exact", "fuzzy"]

# Dropped from the start of a name ("the chromosomes" -> "chromosomes") when
# strip_determiners is on and a word is left.
DETERMINERS = frozenset("the a an this that these those its their".split())


class MatchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: MatchKind = "exact"
    fuzzy_threshold: float = Field(0.8, gt=0, le=1)
    case_insensitive: bool = True
    strip_determiners: bool = True
    use_aliases: bool = True
    require_type: bool = False  # relation endpoints must also have the gold type


_LENIENT = MatchOptions()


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
    relations_unlabeled: Alignment  # one item per (subject, object) pair, predicate ignored


def normalize(name: str, case_insensitive: bool = True, strip_determiners: bool = True) -> str:
    """NFKC, punctuation (hyphens, en dashes, brackets...) to spaces, whitespace
    collapsed, case folded, a leading determiner dropped."""
    s = "".join(" " if unicodedata.category(c)[0] == "P" else c for c in unicodedata.normalize("NFKC", name))
    words = s.split()
    if strip_determiners and len(words) > 1 and words[0].casefold() in DETERMINERS:
        words = words[1:]
    s = " ".join(words)
    return s.casefold() if case_insensitive else s


def label(s: str) -> str:
    """UPPER_SNAKE_CASE form of a type or predicate."""
    return re.sub(r"[\W_]+", "_", s).strip("_").upper()


def token_overlap(a: str, b: str) -> float:
    """2 * |common tokens| / (|a| + |b|) of two normalised names."""
    ta, tb = a.split(), b.split()
    return ratio(2 * sum((Counter(ta) & Counter(tb)).values()), len(ta) + len(tb))


def _forms(e: Entity, opts: MatchOptions | None = None) -> set[str]:
    """Normalised names (and aliases) of an entity. Without ``opts``, the
    lenient defaults used to resolve relation endpoints within one extraction."""
    opts = opts or _LENIENT
    names = [e.name, *e.aliases] if opts.use_aliases else [e.name]
    return {n for n in (normalize(x, opts.case_insensitive, opts.strip_determiners) for x in names) if n}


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


def _pair(k: tuple[int, str, int] | None) -> tuple[int, int] | None:
    return None if k is None else (k[0], k[2])


def _one_to_one(pkeys: dict, gkeys: dict, order) -> dict[int, int]:
    """Prediction index -> index of a gold item with an equal key, each gold item
    used once, predictions taken in ``order``. ``None`` keys never match."""
    free = defaultdict(list)
    for gi, k in gkeys.items():
        if k is not None:
            free[k].append(gi)
    matched = {}
    for pi in order:
        k = pkeys[pi]
        if k is not None and free[k]:
            matched[pi] = free[k].pop(0)
    return matched


def _first_per_pair(keys: list, order) -> list[int]:
    """One index per (subject, object) pair, the first in ``order``; unresolved keys all kept."""
    seen, kept = set(), []
    for i in order:
        p = _pair(keys[i])
        if p is None or p not in seen:
            seen.add(p)
            kept.append(i)
    return kept


def align(gold: Extraction, pred: Extraction, opts: MatchOptions) -> tuple[Alignment, Alignment, Alignment]:
    """Align predicted entities and relations one-to-one with the gold ones.

    Returns the entity alignment, the relation alignment and the unlabeled
    relation alignment (predicates ignored, one item per subject-object pair).
    """
    G, P = gold.entities, pred.entities
    gforms, pforms = [_forms(e, opts) for e in G], [_forms(e, opts) for e in P]
    exact = [[gi for gi, g in enumerate(gforms) if p & g] for p in pforms]

    # Exact candidates in prediction order, then fuzzy ones (for predictions with
    # no exact candidate) from the best token overlap down.
    cands = [(0, 0.0, pi, gi) for pi, gis in enumerate(exact) for gi in gis]
    if opts.match == "fuzzy":
        for pi, p in enumerate(pforms):
            for gi, g in enumerate(gforms if not exact[pi] else []):
                s = max((token_overlap(a, b) for a in p for b in g), default=0)
                if s >= opts.fuzzy_threshold:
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
    order = sorted(range(len(pkeys)), key=lambda ri: (kinds[ri] == "fuzzy", ri))  # exact first

    pairs = {_pair(k) for k in gkeys if k}
    found = set(node.values())

    def fp_reason(k):
        if k is None:
            return "unresolved_endpoint"
        if k in gkeys:
            return "duplicate"
        return "wrong_predicate" if (k[0], k[2]) in pairs else "reversed" if (k[2], k[0]) in pairs else "no_gold_relation"

    def fn_reason(k):
        return "relation_missed" if k and {k[0], k[2]} <= found else "entity_missed"

    def relation_alignment(rel_matched: dict[int, int], pred_idx, gold_idx) -> Alignment:
        used = set(rel_matched.values())
        return Alignment(
            matches=[
                Match(gold=gold.relations[gri], predicted=pred.relations[ri], match=kinds[ri])
                for ri, gri in rel_matched.items()
            ],
            false_positives=[
                RelationMiss(**pred.relations[ri].model_dump(), reason=fp_reason(pkeys[ri]))
                for ri in pred_idx if ri not in rel_matched
            ],
            false_negatives=[
                RelationMiss(**gold.relations[gri].model_dump(), reason=fn_reason(gkeys[gri]))
                for gri in gold_idx if gri not in used
            ],
        )

    entities = Alignment(
        matches=[Match(gold=G[gi], predicted=P[pi], match=kind) for pi, (gi, kind) in sorted(matched.items(), key=lambda m: m[1])],
        false_positives=[
            EntityMiss(**e.model_dump(), reason="duplicate" if exact[pi] else "no_match")
            for pi, e in enumerate(P) if pi not in matched
        ],
        false_negatives=[EntityMiss(**e.model_dump()) for gi, e in enumerate(G) if gi not in taken],
    )

    all_p, all_g = range(len(pkeys)), range(len(gkeys))
    relations = relation_alignment(_one_to_one(dict(enumerate(pkeys)), dict(enumerate(gkeys)), order), all_p, all_g)

    # Unlabeled: a pair counts once however many predicates it has, on either side.
    p_idx, g_idx = _first_per_pair(pkeys, order), _first_per_pair(gkeys, all_g)
    unlabeled = _one_to_one({ri: _pair(pkeys[ri]) for ri in p_idx}, {gri: _pair(gkeys[gri]) for gri in g_idx}, p_idx)
    relations_unlabeled = relation_alignment(unlabeled, sorted(p_idx), g_idx)
    return entities, relations, relations_unlabeled


def metrics(entities: Alignment, relations: Alignment, relations_unlabeled: Alignment, fuzzy: bool = False) -> Metrics:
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
    unlabeled, _ = tally(relations_unlabeled, lambda r: "")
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
        relations_unlabeled=unlabeled.micro,
        entity_types=types,
        predicates=predicates,
        typing=Typing(accuracy=ratio(correct, len(ents)), confusion=confusion),
    )


def score(gold: Extraction, pred: Extraction, options: MatchOptions | None = None, **kwargs) -> Score:
    """Score ``pred`` against ``gold``; options as a ``MatchOptions`` or keywords (``match="fuzzy"``)."""
    opts = options or MatchOptions(**kwargs)
    alignments = align(gold, pred, opts)
    return Score(
        exact=metrics(*alignments),
        fuzzy=metrics(*alignments, fuzzy=True) if opts.match == "fuzzy" else None,
        entities=alignments[0],
        relations=alignments[1],
        relations_unlabeled=alignments[2],
    )


def combine(scores: Iterable[Score], fuzzy: bool = False) -> Metrics:
    """Micro-average several documents' scores (their alignments are pooled)."""
    scores = list(scores)
    parts = ("entities", "relations", "relations_unlabeled")
    alignments = [
        Alignment(**{f: [x for sc in scores for x in getattr(getattr(sc, part), f)] for f in Alignment.model_fields})
        for part in parts
    ]
    return metrics(*alignments, fuzzy=fuzzy)
