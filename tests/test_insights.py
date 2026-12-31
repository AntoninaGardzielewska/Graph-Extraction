from graph_extraction import Entity, Extraction, Relation
from graph_extraction.discovery import InsightOptions, SourceGraph, analyze_graph


def ex(*rels):
    names = dict.fromkeys(n for r in rels for n in (r[0], r[2]))
    return Extraction(
        entities=[Entity(name=n, type="X") for n in names],
        relations=[Relation(subject=a, predicate=p, object=b) for a, p, b in rels],
    )


def two_fields() -> SourceGraph:
    """Lipids and Raynaud's, two dense areas joined by one short note."""
    g = SourceGraph()
    g.add("lipids 1", "", ex(
        ("fish oil", "REDUCES", "triglycerides"), ("triglycerides", "CAUSES", "atherosclerosis"),
        ("statins", "REDUCES", "atherosclerosis"), ("statins", "REDUCES", "triglycerides"),
        ("fish oil", "REDUCES", "atherosclerosis"),
    ))
    g.add("lipids 2", "", ex(("fish oil", "REDUCES", "triglycerides"), ("statins", "REDUCES", "triglycerides")))
    g.add("raynaud", "", ex(
        ("nifedipine", "TREATS", "raynaud's disease"), ("vasospasm", "CAUSES", "raynaud's disease"),
        ("nifedipine", "REDUCES", "vasospasm"), ("cold", "TRIGGERS", "vasospasm"),
        ("blood viscosity", "WORSENS", "raynaud's disease"),
    ))
    g.add("note", "", ex(("fish oil", "REDUCES", "blood viscosity")))
    g.add("genes", "", ex(("TP53", "CAUSES", "li-fraumeni syndrome"), ("MDM2", "INHIBITS", "TP53"),
                          ("nutlin", "INHIBITS", "MDM2")))
    g.analyze()
    return g


def test_clusters_are_the_dense_areas():
    ins = analyze_graph(two_fields())
    areas = [set(c.nodes) for c in ins.clusters]
    assert {"statins", "triglycerides", "atherosclerosis"} <= next(a for a in areas if "statins" in a)
    assert {"nifedipine", "vasospasm", "raynaud's disease"} <= next(a for a in areas if "nifedipine" in a)
    assert not any("statins" in a and "nifedipine" in a for a in areas)


def test_bottleneck_is_the_single_link_between_fields():
    ins = analyze_graph(two_fields())
    assert len(ins.bottlenecks) == 1  # bridges in a row count once
    (b,) = ins.bottlenecks
    sides = [set(a.nodes) for a in b.areas]
    assert any("statins" in s for s in sides) and any("nifedipine" in s for s in sides)
    assert b.bridge and len(b.links) == 1
    assert b.sources in (["note"], ["raynaud"])  # one source states the only route
    assert "only via" in b.describe()


def test_several_links_are_no_bottleneck_unless_allowed():
    g = two_fields()
    g.add("more", "", ex(("statins", "REDUCES", "blood viscosity"), ("fish oil", "PREVENTS", "vasospasm")))
    g.analyze()
    assert not any(b.bridge for b in analyze_graph(g).bottlenecks)
    assert analyze_graph(g, InsightOptions(max_links=5)).bottlenecks


def test_islands_connectors_consensus_and_disputes():
    g = two_fields()
    g.add("trial", "", ex(("statins", "INCREASES", "atherosclerosis")))  # opposite of lipids 1
    g.analyze()
    ins = analyze_graph(g)
    assert [set(a.nodes) for a in ins.islands] == [{"TP53", "MDM2", "nutlin", "li-fraumeni syndrome"}]
    assert {c.node for c in ins.connectors[:3]} & {"blood viscosity", "fish oil", "raynaud's disease"}
    top = ins.connectors[0]
    assert top.betweenness > 0 and top.clusters >= 1
    assert [(e.subject, e.object, len(e.sources)) for e in ins.consensus] == [
        ("fish oil", "triglycerides", 2), ("statins", "triglycerides", 2),
    ]
    assert ins.single_source == len(g.edges) - 2
    (d,) = ins.disputes
    assert {e.predicate for e in d.edges} == {"REDUCES", "INCREASES"}
    text = ins.summary()
    assert "bottleneck" in text and "unconnected area" in text and "dispute" in text


def test_empty_and_tiny_graphs():
    assert analyze_graph(SourceGraph()).clusters == []
    g = SourceGraph()
    g.add("a", "", ex(("a", "CAUSES", "b")))
    ins = analyze_graph(g)
    assert ins.bottlenecks == [] and ins.single_source == 1
