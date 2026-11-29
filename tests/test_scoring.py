import pytest

from graph_extraction import Entity, Extraction, Relation, score
from graph_extraction.evaluation.scoring import normalize


def ex(entities=(), relations=()):
    """Entities as (name, type) or (name, type, aliases); relations as (subject, predicate, object)."""
    return Extraction(
        entities=[Entity(name=e[0], type=e[1], aliases=list(e[2]) if len(e) > 2 else []) for e in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def counts(prf):
    return prf.tp, prf.fp, prf.fn


GOLD_ENTITIES = [
    ("antidiuretic hormone", "HORMONE", ["ADH"]), ("kidneys", "ANATOMICAL_STRUCTURE"), ("water reabsorption", "PROCESS"),
]
GOLD = ex(
    GOLD_ENTITIES,
    [("antidiuretic hormone", "TARGETS", "kidneys"), ("antidiuretic hormone", "ACTIVATES", "water reabsorption")],
)


# Gold against itself: every score is 1.
def test_perfect_match():
    s = score(GOLD, GOLD)
    assert counts(s.exact.entities) == counts(s.exact.entities_typed) == (3, 0, 0)
    assert counts(s.exact.relations) == counts(s.exact.relations_unlabeled) == (2, 0, 0)
    assert s.exact.typing.accuracy == s.exact.predicates.macro.f1 == 1.0
    assert s.fuzzy is None and not s.entities.false_negatives and not s.relations.false_positives


# Case and punctuation are ignored, unless case_insensitive=False.
def test_normalisation():
    assert normalize("Tryptophan–Repressor  (complex)") == "tryptophan repressor complex"
    gold = ex([("tryptophan–repressor complex", "PROTEIN"), ("E. coli", "ORGANISM")])
    pred = ex([("Tryptophan-repressor complex", "PROTEIN"), ("e coli", "ORGANISM")])
    assert score(gold, pred).exact.entities.tp == 2
    assert score(gold, pred, case_insensitive=False).exact.entities.tp == 0


# A leading determiner is dropped, unless strip_determiners=False; a lone word is kept.
def test_determiners():
    assert normalize("The  chromosomes") == normalize("these chromosomes") == "chromosomes"
    assert normalize("the") == "the" and normalize("vitamin A") == "vitamin a"
    gold = ex([("the diploid cell", "ENTITY")])
    pred = ex([("diploid cell", "ENTITY")])
    assert score(gold, pred).exact.entities.tp == 1
    assert score(gold, pred, strip_determiners=False).exact.entities.tp == 0


# Names match aliases both ways, unless use_aliases=False.
def test_alias_match():
    pred = ex([("ADH", "HORMONE"), ("renal organs", "ANATOMICAL_STRUCTURE", ["Kidneys"])])
    s = score(GOLD, pred)
    assert [(m.gold.name, m.predicted.name) for m in s.entities.matches] == [
        ("antidiuretic hormone", "ADH"), ("kidneys", "renal organs"),
    ]
    assert score(GOLD, pred, use_aliases=False).exact.entities.tp == 0


# Wrong type: an entity match but not a typed one; shows up in typing.
def test_wrong_type():
    m = score(GOLD, ex([("ADH", "PROTEIN"), ("kidneys", "ANATOMICAL_STRUCTURE")])).exact
    assert counts(m.entities) == (2, 0, 1)
    assert counts(m.entities_typed) == (1, 1, 2)
    assert m.typing.accuracy == 0.5
    assert m.typing.confusion == {"HORMONE": {"PROTEIN": 1}, "ANATOMICAL_STRUCTURE": {"ANATOMICAL_STRUCTURE": 1}}
    assert counts(m.entity_types.labels["PROTEIN"]) == (0, 1, 0)
    # Macro over the gold types HORMONE 0, ANATOMICAL_STRUCTURE 1, PROCESS 0; PROTEIN is predicted only.
    assert m.entity_types.macro.f1 == pytest.approx(1 / 3)


# require_type=True: a wrongly typed endpoint doesn't resolve.
def test_require_type():
    pred = ex([("ADH", "PROTEIN"), ("kidneys", "ANATOMICAL_STRUCTURE")], [("ADH", "TARGETS", "kidneys")])
    assert score(GOLD, pred).exact.relations.tp == 1
    s = score(GOLD, pred, require_type=True)
    assert s.exact.relations.tp == 0 and s.relations.false_positives[0].reason == "unresolved_endpoint"


# Repeat predictions are FPs; their relations resolve to the same node.
def test_duplicate_predictions():
    pred = ex(
        [("antidiuretic hormone", "HORMONE"), ("ADH", "HORMONE"), ("kidneys", "ANATOMICAL_STRUCTURE")],
        [("antidiuretic hormone", "TARGETS", "kidneys"), ("ADH", "TARGETS", "kidneys")],
    )
    s = score(GOLD, pred)
    assert counts(s.exact.entities) == (2, 1, 1)
    assert [(e.name, e.reason) for e in s.entities.false_positives] == [("ADH", "duplicate")]
    assert counts(s.exact.relations) == (1, 1, 1)
    assert [(r.subject, r.reason) for r in s.relations.false_positives] == [("ADH", "duplicate")]


# Relation endpoints resolve through aliases, in predictions and gold.
def test_relation_endpoint_alias():
    pred = ex([("ADH", "HORMONE"), ("Kidneys", "ANATOMICAL_STRUCTURE")], [("ADH", "targets", "Kidneys")])
    assert score(GOLD, pred).exact.relations.tp == 1
    gold = GOLD.model_copy(update={"relations": [Relation(subject="ADH", predicate="TARGETS", object="kidneys")]})
    assert score(gold, pred).exact.relations.tp == 1


# Each relation FP and FN gets the right reason.
def test_relation_reasons():
    pred = ex(
        [("ADH", "HORMONE"), ("kidneys", "ANATOMICAL_STRUCTURE"), ("liver", "ANATOMICAL_STRUCTURE"),
         ("water reabsorption", "PROCESS")],
        [("ADH", "INHIBITS", "kidneys"), ("kidneys", "TARGETS", "ADH"), ("liver", "TARGETS", "kidneys"),
         ("kidneys", "ACTIVATES", "water reabsorption")],
    )
    s = score(GOLD, pred)
    assert [r.reason for r in s.relations.false_positives] == [
        "wrong_predicate", "reversed", "unresolved_endpoint", "no_gold_relation",
    ]
    assert [r.reason for r in s.relations.false_negatives] == ["relation_missed"] * 2
    missed = score(GOLD, ex([("ADH", "HORMONE")])).relations.false_negatives
    assert [r.reason for r in missed] == ["entity_missed"] * 2


# Per-predicate scores with micro and macro averages; macro is over gold labels only.
def test_micro_and_macro():
    pred = ex(
        [("ADH", "HORMONE"), ("kidneys", "ANATOMICAL_STRUCTURE")],
        [("ADH", "TARGETS", "kidneys"), ("ADH", "INHIBITS", "kidneys")],
    )
    p = score(GOLD, pred).exact.predicates
    assert {k: counts(v) for k, v in p.labels.items()} == {
        "ACTIVATES": (0, 0, 1), "INHIBITS": (0, 1, 0), "TARGETS": (1, 0, 0),
    }
    assert p.micro.f1 == pytest.approx(0.5)
    assert p.macro.f1 == pytest.approx(1 / 2)  # ACTIVATES 0, TARGETS 1; INHIBITS is predicted only


# Unlabeled relations ignore the predicate but not the direction; a pair counts once.
def test_unlabeled_relations():
    pred = ex(
        [("ADH", "HORMONE"), ("kidneys", "ANATOMICAL_STRUCTURE"), ("water reabsorption", "PROCESS")],
        [("ADH", "INHIBITS", "kidneys"), ("ADH", "BINDS", "kidneys"), ("water reabsorption", "ACTIVATES", "ADH")],
    )
    s = score(GOLD, pred)
    assert counts(s.exact.relations) == (0, 3, 2)
    assert counts(s.exact.relations_unlabeled) == (1, 1, 1)
    assert [(m.predicted.predicate, m.gold.predicate) for m in s.relations_unlabeled.matches] == [("INHIBITS", "TARGETS")]
    assert [r.reason for r in s.relations_unlabeled.false_positives] == ["reversed"]
    # Two gold predicates on one pair are one unlabeled edge.
    gold = ex(GOLD_ENTITIES, [("ADH", "TARGETS", "kidneys"), ("ADH", "ACTIVATES", "kidneys")])
    assert counts(score(gold, pred).exact.relations_unlabeled) == (1, 1, 0)


# A near-miss name counts only in fuzzy mode and is marked fuzzy.
def test_fuzzy_only_in_fuzzy_mode():
    gold = ex([("trp repressor", "PROTEIN"), ("trp operator", "GENE")], [("trp repressor", "BINDS", "trp operator")])
    pred = ex(
        [("trp repressor protein", "PROTEIN"), ("trp operator", "GENE")],
        [("trp repressor protein", "BINDS", "trp operator")],
    )
    exact = score(gold, pred)
    assert exact.fuzzy is None
    assert counts(exact.exact.entities) == (1, 1, 1) and counts(exact.exact.relations) == (0, 1, 1)

    s = score(gold, pred, match="fuzzy")
    assert s.exact == exact.exact
    assert counts(s.fuzzy.entities) == (2, 0, 0) and counts(s.fuzzy.relations) == (1, 0, 0)
    assert [m.match for m in s.entities.matches] == ["fuzzy", "exact"]
    assert [m.match for m in s.relations.matches] == ["fuzzy"]


# fuzzy_threshold sets the token overlap a fuzzy match needs.
@pytest.mark.parametrize("threshold, matched", [(0.8, 0), (0.5, 1)])
def test_fuzzy_threshold(threshold, matched):
    gold = ex([("facilitative glucose transporters", "PROTEIN")])
    pred = ex([("facilitative glucose transporter proteins", "PROTEIN")])  # token overlap 4/7
    assert score(gold, pred, match="fuzzy", fuzzy_threshold=threshold).fuzzy.entities.tp == matched


# A name inside a longer one is not a fuzzy match by itself: "insulin" is not "insulin receptor".
def test_fuzzy_needs_overlap_not_containment():
    gold = ex([("insulin receptor", "PROTEIN")])
    assert score(gold, ex([("insulin", "HORMONE")]), match="fuzzy").fuzzy.entities.tp == 0
    assert score(gold, ex([("insulin receptors", "PROTEIN")]), match="fuzzy").fuzzy.entities.tp == 0  # 1/2 < 0.8
    assert score(gold, ex([("the insulin receptor", "PROTEIN")]), match="fuzzy").exact.entities.tp == 1


# An exact match wins over an earlier fuzzy candidate.
def test_exact_beats_fuzzy():
    pred = ex([("trp repressor protein", "PROTEIN"), ("trp repressor", "PROTEIN")])
    s = score(ex([("trp repressor", "PROTEIN")]), pred, match="fuzzy")
    assert [(m.predicted.name, m.match) for m in s.entities.matches] == [("trp repressor", "exact")]


# Empty gold and/or prediction: every metric is 0, no division by zero.
@pytest.mark.parametrize("gold, pred", [(GOLD, ex()), (ex(), GOLD), (ex(), ex())], ids=["no-pred", "no-gold", "both"])
def test_empty(gold, pred):
    s = score(gold, pred, match="fuzzy")
    for m in (s.exact, s.fuzzy):
        for v in (m.entities, m.entities_typed, m.relations, m.relations_unlabeled, m.entity_types.macro,
                  m.predicates.macro):
            assert (v.precision, v.recall, v.f1) == (0.0, 0.0, 0.0)
        assert m.typing.accuracy == 0.0
    assert len(s.entities.false_negatives) == len(gold.entities)
    assert len(s.entities.false_positives) == len(pred.entities)
