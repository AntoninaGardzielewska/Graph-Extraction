import networkx as nx
import pytest

from graph_extraction import (
    ConfigError,
    Entity,
    Extraction,
    Pipeline,
    Relation,
    available,
    build,
)
from graph_extraction.stages.extractor.base import Extractor
from graph_extraction.stages.linker.embedding import EmbeddingLinker
from graph_extraction.stages.linker.simple import NoLinker
from graph_extraction.stages.sink.networkx import NetworkXSink

TABLE = {
    "TP53": [1, 0],
    "p53": [1, 0],
    "tumor protein p53": [0.9, 0.436],  # cos 0.9 with TP53
}


def linker(**kw):
    return EmbeddingLinker(embedder=build("embedder", "fake", table=TABLE), **kw)


def ex(entities, relations=()):
    return Extraction(
        entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def test_registered():
    assert {"none", "embedding"} <= set(available("linker"))
    assert "sentence_transformers" in available("embedder")


def test_merges_across_chunks_and_rewrites_relations():
    lk = linker()
    first = lk(
        ex([("TP53", "GENE"), ("cancer", "DISEASE")]), "TP53 is linked to cancer."
    )
    assert [e.name for e in first.entities] == ["TP53", "cancer"]

    out = lk(
        ex(
            [("p53", "GENE"), ("apoptosis", "PROCESS")],
            [("p53", "REGULATES", "apoptosis")],
        ),
        "p53 regulates apoptosis.",
    )
    tp53 = next(e for e in out.entities if e.name == "TP53")
    assert tp53.aliases == ["p53"]
    assert [(r.subject, r.object) for r in out.relations] == [("TP53", "apoptosis")]


def test_same_type_gating():
    lk = linker()
    lk(ex([("TP53", "GENE")]), "")
    assert lk(ex([("p53", "PROTEIN")]), "").entities[0].name == "p53"

    lk = linker(same_type=False)
    lk(ex([("TP53", "GENE")]), "")
    assert lk(ex([("p53", "PROTEIN")]), "").entities[0].name == "TP53"


def test_other_type_is_compatible_and_upgraded():
    lk = linker()
    lk(ex([("p53", "OTHER")]), "")
    out = lk(ex([("TP53", "GENE")]), "")
    assert (out.entities[0].name, out.entities[0].type) == ("p53", "GENE")


@pytest.mark.parametrize("threshold, merged", [(0.85, True), (0.95, False)])
def test_threshold(threshold, merged):
    lk = linker(threshold=threshold)
    lk(ex([("TP53", "GENE")]), "")
    name = lk(ex([("tumor protein p53", "GENE")]), "").entities[0].name
    assert (name == "TP53") is merged


def test_case_insensitive_name_match_skips_scoring():
    lk = linker(threshold=1.01)  # nothing can pass by score
    lk(ex([("Insulin", "PROTEIN")]), "")
    out = lk(ex([("insulin", "PROTEIN")]), "")
    assert out.entities[0].name == "Insulin" and out.entities[0].aliases == ["insulin"]


def test_exact_name_ignores_type_gating():
    lk = linker()
    lk(ex([("insulin", "PROTEIN")]), "")
    assert lk(ex([("insulin", "HORMONE")]), "").entities[0].name == "insulin"
    assert len(lk.index.entities) == 1


def test_merge_within_chunk_drops_self_loop():
    out = linker()(
        ex([("TP53", "GENE"), ("p53", "GENE")], [("TP53", "SAME_AS", "p53")]), ""
    )
    assert [e.name for e in out.entities] == ["TP53"]
    assert out.relations == []


def test_context_window():
    lk = linker(context_window=1)
    sents = ["A first.", "Second.", "INS encodes insulin.", "Fourth.", "Last one."]
    assert lk.context("INS", sents) == "Second. INS encodes insulin. Fourth."
    assert lk.context("ins", sents[2:3]) == "INS encodes insulin."  # any case
    assert linker().context("INS", ["Insulin only."]) == ""  # whole words only


def test_context_is_embedded():
    emb = build("embedder", "fake")
    seen: list[str] = []
    embed = emb.embed
    emb.embed = lambda texts: (seen.extend(texts), embed(texts))[1]
    EmbeddingLinker(embedder=emb)(
        ex([("INS", "GENE"), ("x", "OTHER")]), "INS encodes insulin. Other."
    )
    assert "INS: INS encodes insulin." in seen
    assert "x" in seen  # no mention in the text: name only


def test_bad_params():
    with pytest.raises(ValueError):
        linker(name_weight=2)


class ListExtractor(Extractor):
    def __init__(self, extractions):
        self.extractions = iter(extractions)

    def __call__(self, text):
        return next(self.extractions)


def test_pipeline_with_linker_and_graphml(tmp_path):
    path = tmp_path / "g.graphml"
    extractor = ListExtractor(
        [
            ex(
                [("TP53", "GENE"), ("cancer", "DISEASE")],
                [("TP53", "CAUSES", "cancer")],
            ),
            ex([("p53", "GENE"), ("cancer", "DISEASE")], [("p53", "CAUSES", "cancer")]),
            ex([("tumor protein p53", "GENE")]),
        ]
    )
    with Pipeline(extractor, NetworkXSink(str(path)), linker=linker()) as p:
        g = p.run(["a", "b"])
        p.run("c")
    assert set(g.nodes) == {"TP53", "cancer"}
    assert g.number_of_edges() == 1
    assert nx.read_graphml(path).nodes["TP53"]["aliases"] == "p53|tumor protein p53"


def config(linker):
    cfg = {"extractor": {"name": "llm", "llm": "fake"}, "sink": "networkx"}
    if linker is not None:
        cfg["linker"] = linker
    return cfg


@pytest.mark.parametrize("spec", [None, "none"])
def test_linker_disabled(spec):
    p = Pipeline.from_config(config(spec))
    assert isinstance(p.linker, NoLinker)
    assert set(p.run("text").nodes) == {"INS", "insulin", "pancreas"}


def test_linker_from_config():
    p = Pipeline.from_config(
        config({"name": "embedding", "embedder": "fake", "threshold": 0.9})
    )
    assert isinstance(p.linker, EmbeddingLinker) and p.linker.threshold == 0.9
    assert set(p.run(["one", "two"]).nodes) == {"INS", "insulin", "pancreas"}


def test_linker_bad_config():
    with pytest.raises(ConfigError, match="embedding"):
        Pipeline.from_config(
            config({"name": "embedding", "embedder": "fake", "treshold": 0.9})
        )
