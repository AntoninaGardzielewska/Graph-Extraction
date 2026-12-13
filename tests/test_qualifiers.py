import networkx as nx
import pytest

from graph_extraction import Entity, Extraction, Relation, build
from graph_extraction.core.qualifiers import (
    active_voice,
    normalize_qualifier,
    predicate_sign,
    relation_sign,
    split_name,
    split_predicate,
)
from graph_extraction.discovery import PathOptions, SourceGraph, find_paths
from graph_extraction.stages.linker.embedding import EmbeddingLinker
from graph_extraction.stages.sink.memory import MemorySink
from graph_extraction.stages.sink.networkx import NetworkXSink


@pytest.mark.parametrize(
    "name, expected",
    [
        ("High blood viscosity", ("blood viscosity", "INCREASED")),
        ("elevated levels of triglycerides", ("triglycerides", "INCREASED")),
        ("Reduced platelet count", ("platelet count", "DECREASED")),
        ("Abnormal liver function", ("liver function", "ABNORMAL")),
        ("high density lipoprotein", ("high density lipoprotein", None)),  # part of the name
        ("Low-density lipoprotein", ("Low-density lipoprotein", None)),
        ("low back pain", ("low back pain", None)),  # a concept of its own
        ("insulin", ("insulin", None)),
        ("higher", ("higher", None)),
    ],
)
def test_split_name(name, expected):
    assert split_name(name) == expected


def test_split_name_keep_list():
    assert split_name("High-grade glioma") == ("High-grade glioma", None)
    assert split_name("high grade glioma") == ("high grade glioma", None)
    assert split_name("Elevated mood", keep={"elevated mood"}) == ("Elevated mood", None)


@pytest.mark.parametrize(
    "predicate, expected",
    [
        ("ASSOCIATED_WITH_INCREASED", ("ASSOCIATED_WITH", None, "INCREASED")),
        ("LEADS_TO_REDUCED", ("LEADS_TO", None, "DECREASED")),
        ("HIGH_WORSENS", ("WORSENS", "INCREASED", None)),
        ("INCREASES", ("INCREASES", None, None)),  # the verb is the relation
        ("INCREASED_RISK_OF", ("INCREASED_RISK_OF", None, None)),
    ],
)
def test_split_predicate(predicate, expected):
    assert split_predicate(predicate) == expected


def test_active_voice():
    assert active_voice("CAUSED_BY") == ("CAUSES", True)
    assert active_voice("IS_TREATED_BY") == ("TREATS", True)
    assert active_voice("PRODUCED_IN") == ("PRODUCED_IN", False)
    assert active_voice("DONE_BY") == ("DONE_BY", False)  # unknown passive: left alone


def test_normalize_qualifier():
    assert normalize_qualifier("high") == normalize_qualifier("Elevated") == "INCREASED"
    assert normalize_qualifier("DECREASED") == "DECREASED"
    assert normalize_qualifier("mutated") == "MUTATED"
    assert normalize_qualifier("  ") is None and normalize_qualifier(None) is None


def test_signs():
    assert predicate_sign("CAUSES") == predicate_sign("WORSENS") == 1
    assert predicate_sign("REDUCES") == predicate_sign("TREATS") == -1
    assert predicate_sign("PART_OF") is None
    assert predicate_sign("DOES_NOT_CAUSE") is None
    assert relation_sign("WORSENS", "INCREASED", None) == 1  # high X worsens Y
    assert relation_sign("CAUSES", "DECREASED", None) == -1  # low X causes Y
    assert relation_sign("ASSOCIATED_WITH", None, "INCREASED") == 1
    assert relation_sign("ASSOCIATED_WITH", None, None) is None
    assert relation_sign("CAUSES", "ABNORMAL", None) is None


# -- the extractor ---------------------------------------------------------

def extractor(**kw):
    return build("extractor", "llm", llm=build("llm", "anthropic", client=object()), **kw)


def ex(entities, relations):
    return Extraction(
        entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def test_extractor_moves_states_to_qualifiers():
    raw = ex(
        [("High blood viscosity", "PHENOTYPE"), ("Raynaud's disease", "DISEASE"), ("platelet aggregation", "PROCESS")],
        [("High blood viscosity", "WORSENS", "Raynaud's disease"),
         ("Raynaud's disease", "associated with increased", "platelet aggregation")],
    )
    out = extractor().clean(raw)
    assert [(e.name, e.aliases) for e in out.entities] == [
        ("blood viscosity", ["High blood viscosity"]), ("Raynaud's disease", []), ("platelet aggregation", []),
    ]
    assert [r.key() for r in out.relations] == [
        ("blood viscosity", "WORSENS", "Raynaud's disease", "INCREASED", None),
        ("Raynaud's disease", "ASSOCIATED_WITH", "platelet aggregation", None, "INCREASED"),
    ]


def test_extractor_keeps_model_qualifiers_and_turns_passives():
    raw = Extraction(
        entities=[Entity(name="Raynaud's disease", type="DISEASE"), Entity(name="nifedipine", type="CHEMICAL")],
        relations=[Relation(subject="Raynaud's disease", predicate="TREATED_BY", object="nifedipine", subject_qualifier="severe")],
    )
    (rel,) = extractor().clean(raw).relations
    assert rel.key() == ("nifedipine", "TREATS", "Raynaud's disease", None, "SEVERE")  # swapped with its qualifier


def test_extractor_merges_bare_and_stated_names():
    out = extractor().clean(ex([("insulin", "PROTEIN"), ("high insulin", "PROTEIN")], []))
    assert [(e.name, e.aliases) for e in out.entities] == [("insulin", ["high insulin"])]


def test_extractor_split_can_be_turned_off():
    raw = ex([("High blood viscosity", "PHENOTYPE"), ("x", "DISEASE")], [("High blood viscosity", "CAUSED_BY", "x")])
    out = extractor(split_qualifiers=False).clean(raw)
    assert out.entities[0].name == "High blood viscosity"
    assert out.relations[0].key() == ("High blood viscosity", "CAUSED_BY", "x", None, None)


def test_extractor_schema_shows_qualifiers_to_the_model():
    props = Extraction.model_json_schema()["$defs"]["Relation"]["properties"]
    assert {"subject_qualifier", "object_qualifier"} <= set(props)
    assert "INCREASED" in props["subject_qualifier"]["description"]


# -- qualifiers survive linking and sinks -----------------------------------

QUALIFIED = Extraction(
    entities=[Entity(name="blood viscosity", type="PHENOTYPE", aliases=["High blood viscosity"]),
              Entity(name="Raynaud's disease", type="DISEASE")],
    relations=[Relation(subject="blood viscosity", predicate="WORSENS", object="Raynaud's disease", subject_qualifier="INCREASED"),
               Relation(subject="blood viscosity", predicate="WORSENS", object="Raynaud's disease")],
)


def test_linker_keeps_qualifiers_and_aliases():
    out = EmbeddingLinker(embedder=build("embedder", "fake"), cache_dir=None)(QUALIFIED, "")
    assert [r.subject_qualifier for r in out.relations] == ["INCREASED", None]  # two statements
    assert out.entities[0].aliases == ["High blood viscosity"]


def test_memory_sink_keeps_qualified_statements_apart():
    sink = MemorySink()
    sink.write(QUALIFIED)
    assert len(sink.result().relations) == 2


def test_networkx_sink_stores_qualifiers(tmp_path):
    path = tmp_path / "g.graphml"
    sink = NetworkXSink(str(path))
    sink.write(QUALIFIED)
    sink.close()
    edges = {k: d for _, _, k, d in nx.read_graphml(path, force_multigraph=True).edges(keys=True, data=True)}
    assert edges["WORSENS|INCREASED|"] == {"predicate": "WORSENS", "subject_qualifier": "INCREASED"}
    assert edges["WORSENS"] == {"predicate": "WORSENS"}


# -- discovery: symmetric predicates and effects ----------------------------

def source_graph(*sources):
    g = SourceGraph()
    for name, extraction in sources:
        g.add(name, "", extraction)
    return g


def rel(s, p, o, sq=None, oq=None):
    return Relation(subject=s, predicate=p, object=o, subject_qualifier=sq, object_qualifier=oq)


def extraction(types, *relations):
    return Extraction(entities=[Entity(name=n, type=t) for n, t in types.items()], relations=list(relations))


TYPES = {"fish oil": "CHEMICAL", "blood viscosity": "PHENOTYPE", "platelet aggregation": "PROCESS", "Raynaud's disease": "DISEASE"}


def test_effect_follows_the_signs():
    g = source_graph(
        ("A", extraction(TYPES, rel("fish oil", "REDUCES", "blood viscosity"))),
        ("B", extraction(TYPES, rel("blood viscosity", "WORSENS", "Raynaud's disease", sq="INCREASED"))),
    )
    (p,) = find_paths(g)
    assert (p.effect, p.effect_label) == ("decrease", "may alleviate")
    assert p.describe() == "fish oil -REDUCES-> blood viscosity -↑WORSENS-> Raynaud's disease  => may alleviate"


def test_effect_with_low_state_and_non_condition_end():
    types = {"drug": "CHEMICAL", "vitamin D": "CHEMICAL", "calcium absorption": "PROCESS"}
    g = source_graph(
        ("A", extraction(types, rel("drug", "INCREASES", "vitamin D"))),
        ("B", extraction(types, rel("vitamin D", "IMPAIRS", "calcium absorption", sq="DECREASED"))),
    )
    (p,) = find_paths(g)
    # IMPAIRS has no known sign, so no effect is claimed.
    assert p.effect is None and p.effect_label is None


def test_effect_increase_for_non_condition():
    types = {"drug": "CHEMICAL", "x": "GENE", "y": "PROTEIN"}
    g = source_graph(("A", extraction(types, rel("drug", "INHIBITS", "x"))), ("B", extraction(types, rel("x", "REDUCES", "y"))))
    (p,) = find_paths(g)
    assert p.effect_label == "may increase"  # (-) x (-) = (+)


def test_symmetric_predicates_are_walked_both_ways():
    g = source_graph(
        ("A", extraction(TYPES, rel("fish oil", "INHIBITS", "platelet aggregation"))),
        ("B", extraction(TYPES, rel("Raynaud's disease", "ASSOCIATED_WITH", "platelet aggregation", oq="INCREASED"))),
    )
    (p,) = find_paths(g)  # found without undirected=True
    assert p.describe() == "fish oil -INHIBITS-> platelet aggregation <-ASSOCIATED_WITH↑- Raynaud's disease  => may alleviate"
    # Without the symmetric list, ASSOCIATED_WITH has a direction: the same
    # path is then a shared target, which claims no effect.
    (p,) = find_paths(g, PathOptions(symmetric_predicates=[]))
    assert (p.shape, p.effect) == ("shared_target", None)
    assert find_paths(g, PathOptions(symmetric_predicates=[], undirected=False)) == []


def test_differently_qualified_statements_are_separate_edges():
    g = source_graph(("A", QUALIFIED))
    assert sorted((e.subject_qualifier or "") for e in g.edges.values()) == ["", "INCREASED"]


# -- a verb that already states the object's change -------------------------

def test_object_qualifier_repeating_the_verb_is_not_counted_twice():
    # Seen with Sonnet: "fish oil REDUCES blood viscosity" plus object DECREASED.
    assert relation_sign("REDUCES", None, "DECREASED") == -1  # not (-) x (-) = +
    assert relation_sign("INHIBITS", None, "DECREASED") == -1
    assert relation_sign("INCREASES", None, "INCREASED") == 1
    assert relation_sign("REDUCES", None, "INCREASED") is None  # contradiction: no guess
    # Verbs that don't state an amount still take the direction from the qualifier.
    assert relation_sign("CAUSES", None, "DECREASED") == -1
    # Subject qualifiers are a condition, not a repeat: "low X reduces Y" is +.
    assert relation_sign("REDUCES", "DECREASED", None) == 1


def test_extractor_drops_redundant_object_qualifier():
    raw = Extraction(
        entities=[Entity(name="fish oil", type="CHEMICAL"), Entity(name="blood viscosity", type="PHENOTYPE"),
                  Entity(name="platelet count", type="PHENOTYPE")],
        relations=[
            Relation(subject="fish oil", predicate="REDUCES", object="blood viscosity", object_qualifier="DECREASED"),
            Relation(subject="fish oil", predicate="CAUSES", object="platelet count", object_qualifier="low"),
        ],
    )
    out = extractor().clean(raw)
    assert [r.key() for r in out.relations] == [
        ("fish oil", "REDUCES", "blood viscosity", None, None),
        ("fish oil", "CAUSES", "platelet count", None, "DECREASED"),  # kept: CAUSES says no amount
    ]


def test_screenshot_case_says_alleviate():
    g = source_graph(
        ("A", extraction(TYPES, rel("fish oil", "REDUCES", "blood viscosity", oq="DECREASED"))),
        ("B", extraction(TYPES, rel("blood viscosity", "WORSENS", "Raynaud's disease", sq="INCREASED"))),
    )
    (p,) = find_paths(g)
    assert p.effect_label == "may alleviate"
