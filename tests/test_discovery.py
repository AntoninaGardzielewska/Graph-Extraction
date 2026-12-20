import json

import pytest

from graph_extraction import ConfigError, Entity, Extraction, Relation, discover, main, register
from graph_extraction.discovery import PathOptions, SourceGraph, find_paths
from graph_extraction.discovery.graph import evidence_sentence
from graph_extraction.stages.extractor.base import Extractor


def ex(entities, relations=()):
    return Extraction(
        entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def graph(*sources):
    g = SourceGraph()
    for name, text, extraction in sources:
        g.add(name, text, extraction)
    return g


A = ("A", "Fish oil reduces blood viscosity.", ex([("fish oil", "CHEMICAL"), ("blood viscosity", "PHENOTYPE")], [("fish oil", "REDUCES", "blood viscosity")]))
B = ("B", "High blood viscosity worsens Raynaud's disease.", ex([("Blood Viscosity", "PHENOTYPE"), ("Raynaud's disease", "DISEASE")], [("Blood Viscosity", "WORSENS", "Raynaud's disease")]))


def describe(paths):
    return [p.describe() for p in paths]


def test_two_sources_make_a_new_path():
    g = graph(A, B)
    assert set(g.nodes) == {"fish oil", "blood viscosity", "raynaud s disease"}  # "Blood Viscosity" merged
    paths = find_paths(g)
    assert describe(paths) == ["fish oil -REDUCES-> blood viscosity -WORSENS-> Raynaud's disease  => may alleviate"]
    p = paths[0]
    assert p.sources == ["A", "B"]
    assert [h.sources for h in p.hops] == [["A"], ["B"]]
    assert p.hops[1].evidence[0].sentence == "High blood viscosity worsens Raynaud's disease."
    assert p.nodes[2].type == "DISEASE"


def test_path_one_source_already_states_is_not_new():
    c = ("C", "Fish oil reduces blood viscosity, which raises stroke risk.",
         ex([("fish oil", "CHEMICAL"), ("blood viscosity", "PHENOTYPE"), ("stroke", "DISEASE")],
            [("fish oil", "REDUCES", "blood viscosity"), ("blood viscosity", "RAISES", "stroke")]))
    paths = find_paths(graph(A, B, c))
    chains = [p for p in paths if p.shape == "chain"]
    assert describe(chains) == ["fish oil -REDUCES-> blood viscosity -WORSENS-> Raynaud's disease  => may alleviate"]
    # The shared first edge is credited to both sources that state it.
    assert chains[0].hops[0].sources == ["A", "C"]
    # Not a chain, but new too: blood viscosity acts on both diseases (B + C).
    assert [(p.shape, p.effect) for p in paths if p.shape != "chain"] == [("common_cause", None)]


def test_single_source_alone_finds_nothing():
    c = ("C", "x", ex([("a", "X"), ("b", "X"), ("c", "X")], [("a", "R", "b"), ("b", "R", "c")]))
    assert find_paths(graph(c)) == []


def test_every_shape_by_default_and_directed_option():
    # Two drugs that both treat b: a shared target, found by default only.
    a = ("A", "x", ex([("drug1", "CHEMICAL"), ("b", "DISEASE")], [("drug1", "TREATS", "b")]))
    b = ("B", "x", ex([("drug2", "CHEMICAL"), ("b", "DISEASE")], [("drug2", "TREATS", "b")]))
    paths = find_paths(graph(a, b))
    assert len(paths) == 1  # drug1 -> b <- drug2, reported once, not also reversed
    assert (paths[0].shape, paths[0].effect) == ("shared_target", None)  # no effect claimed
    assert [h.direction for h in paths[0].hops] == ["forward", "backward"]
    assert find_paths(graph(a, b), PathOptions(undirected=False)) == []  # arrows only


def test_common_cause_and_chains_read_forward():
    a = ("A", "x", ex([("smoking", "X"), ("cancer", "DISEASE")], [("smoking", "CAUSES", "cancer")]))
    b = ("B", "x", ex([("smoking", "X"), ("stroke", "DISEASE")], [("smoking", "CAUSES", "stroke")]))
    (p,) = find_paths(graph(a, b))
    assert p.shape == "common_cause" and p.effect is None
    assert p.nodes[1].name == "smoking"  # the cause sits in the middle
    # A chain found from its far end is turned to read forward.
    c = ("C", "x", ex([("x", "X"), ("y", "X")], [("x", "INHIBITS", "y")]))
    d = ("D", "x", ex([("y", "X"), ("z", "X")], [("y", "INHIBITS", "z")]))
    (chain,) = find_paths(graph(c, d))
    assert chain.describe() == "x -INHIBITS-> y -INHIBITS-> z  => may increase"
    assert [h.direction for h in chain.hops] == ["forward", "forward"]


def test_type_filters_read_non_chains_from_either_end():
    a = ("A", "x", ex([("aspirin", "CHEMICAL"), ("platelets", "PROCESS")], [("aspirin", "INHIBITS", "platelets")]))
    b = ("B", "x", ex([("clopidogrel", "DRUG"), ("platelets", "PROCESS")], [("clopidogrel", "INHIBITS", "platelets")]))
    (p,) = find_paths(graph(a, b), PathOptions(start_types=["DRUG"]))
    assert p.nodes[0].name == "clopidogrel"


def chain():
    # a -A-> b -A-> c -B-> d -B-> e
    a = ("A", "x", ex([("a", "X"), ("b", "X"), ("c", "X")], [("a", "R", "b"), ("b", "R", "c")]))
    b = ("B", "x", ex([("c", "X"), ("d", "X"), ("e", "X")], [("c", "R", "d"), ("d", "R", "e")]))
    return graph(a, b)


def test_minimal_paths_join_sources_once():
    assert describe(find_paths(chain(), PathOptions(max_hops=4))) == ["b -R-> c -R-> d"]


def test_all_paths_includes_longer_ones():
    paths = describe(find_paths(chain(), PathOptions(max_hops=4, minimal=False)))
    assert "b -R-> c -R-> d" in paths and "a -R-> b -R-> c -R-> d -R-> e" in paths
    assert "a -R-> b -R-> c" not in paths  # source A states it


def test_max_hops_limits_length():
    paths = find_paths(chain(), PathOptions(max_hops=2, minimal=False))
    assert all(len(p.hops) == 2 for p in paths)


def test_start_and_end_type_filters():
    g = graph(A, B)
    assert len(find_paths(g, PathOptions(start_types=["chemical"], end_types=["DISEASE"]))) == 1
    assert find_paths(g, PathOptions(end_types=["GENE"])) == []


def test_ontology_ids_merge_nodes():
    a = ("A", "x", Extraction(entities=[Entity(name="BC", type="DISEASE", id="MONDO:1"), Entity(name="x", type="GENE")],
                               relations=[Relation(subject="x", predicate="CAUSES", object="BC")]))
    b = ("B", "x", Extraction(entities=[Entity(name="breast cancer", type="DISEASE", id="MONDO:1"), Entity(name="y", type="CHEMICAL")],
                               relations=[Relation(subject="breast cancer", predicate="TREATED_BY", object="y")]))
    g = graph(a, b)
    assert len(g.nodes) == 3 and g.nodes["bc"].aliases == ["breast cancer"]
    assert describe(find_paths(g)) == ["x -CAUSES-> BC -TREATED_BY-> y  => may decrease"]


def test_evidence_sentence():
    sents = ["Insulin is a hormone.", "The pancreas makes insulin.", "Other text."]
    assert evidence_sentence(sents, ["pancreas"], ["insulin"]) == "The pancreas makes insulin."
    assert evidence_sentence(sents, ["insulin"], ["liver"]) == "Insulin is a hormone."
    assert evidence_sentence(sents, ["liver"], ["kidney"]) is None
    assert evidence_sentence(["Insulinoma is rare."], ["insulin"], ["x"]) is None  # whole words only


def test_graph_round_trips_through_json():
    g = graph(A, B)
    again = SourceGraph.model_validate_json(g.model_dump_json())
    again.add("C", "Blood viscosity x.", ex([("BLOOD VISCOSITY", "PHENOTYPE")]))
    assert "C" in again.nodes["blood viscosity"].sources  # indexes rebuilt


# -- end to end through the pipeline --------------------------------------

EXTRACTIONS = {
    "Fish oil": A[2],
    "viscosity worsens": B[2],
}


@register("extractor", "by_text")
class ByTextExtractor(Extractor):
    """Returns the canned extraction whose key appears in the chunk."""

    def __call__(self, text):
        return next((e for k, e in EXTRACTIONS.items() if k in text), Extraction(entities=[], relations=[]))


CONFIG = {"extractor": "by_text", "sink": "networkx"}


def test_discover_api():
    report = discover(CONFIG, {"A": A[1], "B": B[1]})
    assert describe(report.paths) == ["fish oil -REDUCES-> blood viscosity -WORSENS-> Raynaud's disease  => may alleviate"]
    assert report.graph.sources == ["A", "B"]
    assert "fish oil" in report.summary()
    assert report.insights.connectors[0].node == "blood viscosity"  # the only node both sources share
    assert "Key connectors" in report.summary()


def test_discover_settings_and_errors():
    report = discover({**CONFIG, "discovery": {"undirected": True, "max_hops": 3}}, {"A": A[1], "B": B[1]})
    assert report.settings.undirected and report.settings.max_hops == 3
    with pytest.raises(ConfigError, match="Invalid discovery config"):
        discover({**CONFIG, "discovery": {"max_hop": 3}}, {"A": A[1], "B": B[1]})
    with pytest.raises(ValueError, match="at least two"):
        discover(CONFIG, {"A": A[1]})


def test_cli(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("extractor: by_text\nsink: networkx\n")
    (tmp_path / "a.txt").write_text(A[1])
    (tmp_path / "b.txt").write_text(B[1])
    out = tmp_path / "report.json"
    assert main(["discover", str(cfg), str(tmp_path / "a.txt"), str(tmp_path / "b.txt"), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "1 cross-source paths" in printed and "[a]" in printed and "[b]" in printed
    data = json.loads(out.read_text())
    assert data["paths"][0]["sources"] == ["a", "b"]
    assert main(["discover", str(cfg), str(tmp_path / "a.txt")]) == 2  # one source
