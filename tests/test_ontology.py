import networkx as nx
import pytest

from graph_extraction import ConfigError, Entity, Extraction, Pipeline, Relation, build
from graph_extraction.ontologies.obo import OBOOntology
from graph_extraction.stages.linker.concepts import ConceptIndex
from graph_extraction.stages.linker.embedding import EmbeddingLinker
from graph_extraction.stages.sink.networkx import NetworkXSink

OBO = """format-version: 1.2
ontology: mondo

[Term]
id: MONDO:0
name: disease

[Term]
id: MONDO:1
name: breast cancer
def: "A cancer of the breast." []
synonym: "breast carcinoma" EXACT []
synonym: "mammary tumour" RELATED []
is_a: MONDO:0

[Term]
id: MONDO:2
name: Li-Fraumeni syndrome
synonym: "LFS" EXACT []
is_a: MONDO:0

[Term]
id: MONDO:3
name: old disease
is_obsolete: true

[Term]
id: HP:9
name: imported phenotype
is_a: MONDO:0
"""

TABLE = {"breast cancer": [1, 0], "breast carcinoma": [1, 0], "BC": [0.95, 0.31], "cancer of the breast": [0.6, 0.8]}


@pytest.fixture
def obo(tmp_path):
    path = tmp_path / "mondo.obo"
    path.write_text(OBO)
    return str(path)


def embedder():
    return build("embedder", "fake", table=TABLE)


def ex(entities, relations=()):
    return Extraction(
        entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def test_obo_parsing(obo):
    concepts = {c.id: c for c in OBOOntology(obo, type="disease", prefix="MONDO").concepts()}
    assert set(concepts) == {"MONDO:0", "MONDO:1", "MONDO:2"}  # no obsolete, no HP
    bc = concepts["MONDO:1"]
    assert (bc.type, bc.synonyms, bc.definition) == ("DISEASE", ["breast carcinoma"], "A cancer of the breast.")
    related = OBOOntology(obo, type="DISEASE", synonym_scopes=["EXACT", "RELATED"])
    assert "mammary tumour" in next(c for c in related.concepts() if c.id == "MONDO:1").synonyms
    sub = OBOOntology(obo, type="DISEASE", root="MONDO:2")
    assert [c.id for c in sub.concepts()] == ["MONDO:2"]


def test_obo_missing_file():
    with pytest.raises(ValueError, match="not found"):
        OBOOntology("nope.obo", type="DISEASE")


def test_concept_index_is_cached(obo, tmp_path, monkeypatch):
    ont = OBOOntology(obo, type="DISEASE", prefix="MONDO")
    first = ConceptIndex([ont], embedder(), cache_dir=tmp_path / "cache")
    monkeypatch.setattr(OBOOntology, "concepts", lambda self: pytest.fail("should load from cache"))
    second = ConceptIndex([ont], embedder(), cache_dir=tmp_path / "cache")
    assert [c.id for c in second.concepts] == [c.id for c in first.concepts]
    assert (second.names == first.names).all()


def linker(obo, **kw):
    return EmbeddingLinker(
        embedder=embedder(), ontologies=[{"name": "obo", "path": obo, "type": "DISEASE", "prefix": "MONDO"}], cache_dir=None, **kw
    )


def test_links_to_concept_by_embedding(obo):
    out = linker(obo)(ex([("BC", "DISEASE")]), "BC is common.")
    e = out.entities[0]
    assert (e.name, e.id, e.aliases) == ("breast cancer", "MONDO:1", ["BC"])


def test_exact_synonym_links_without_threshold(obo):
    out = linker(obo, ontology_threshold=1.01)(ex([("lfs", "DISEASE")]), "")
    assert (out.entities[0].name, out.entities[0].id) == ("Li-Fraumeni syndrome", "MONDO:2")


def test_mentions_of_one_concept_merge_across_chunks(obo):
    lk = linker(obo)
    lk(ex([("breast carcinoma", "DISEASE")]), "")
    out = lk(ex([("BC", "DISEASE"), ("TP53", "GENE")], [("TP53", "CAUSES", "BC")]), "")
    bc = next(e for e in out.entities if e.id == "MONDO:1")
    assert bc.aliases == ["breast carcinoma", "BC"]
    assert [(r.subject, r.object) for r in out.relations] == [("TP53", "breast cancer")]


@pytest.mark.parametrize("unmatched, kept", [("merge", True), ("drop", False)])
def test_unmatched(obo, unmatched, kept):
    out = linker(obo, unmatched=unmatched)(
        ex([("BC", "DISEASE"), ("TP53", "GENE")], [("TP53", "CAUSES", "BC")]), ""
    )
    names = {e.name: e.id for e in out.entities}
    assert names.pop("breast cancer") == "MONDO:1"
    assert names == ({"TP53": None} if kept else {})
    assert len(out.relations) == (1 if kept else 0)


def test_type_gating_blocks_concepts(obo):
    out = linker(obo)(ex([("breast cancer", "GENE")]), "")
    assert out.entities[0].id is None


def test_unlinked_entity_gets_id_later(obo):
    lk = EmbeddingLinker(embedder=embedder(), cache_dir=None)  # no ontology yet
    lk(ex([("Breast Cancer", "DISEASE")]), "")
    lk.concepts = linker(obo).concepts
    out = lk(ex([("BC", "DISEASE")]), "")
    assert (out.entities[0].name, out.entities[0].id) == ("Breast Cancer", "MONDO:1")


def test_drop_needs_ontologies():
    with pytest.raises(ValueError, match="needs ontologies"):
        EmbeddingLinker(embedder=embedder(), unmatched="drop")


def test_graphml_has_ontology_id(obo, tmp_path):
    path = tmp_path / "g.graphml"
    sink = NetworkXSink(str(path))
    sink.write(linker(obo)(ex([("BC", "DISEASE")]), ""))
    sink.close()
    node = nx.read_graphml(path).nodes["breast cancer"]
    assert (node["ontology_id"], node["aliases"]) == ("MONDO:1", "BC")


def config(obo, **extra):
    return {
        "ontologies": [{"name": "obo", "path": obo, "type": "disease", "prefix": "MONDO"}],
        "extractor": {"name": "llm", "llm": "fake"},
        "linker": {"embedder": "fake", "cache_dir": None},
        "sink": "networkx",
        **extra,
    }


def test_config_turns_on_linker_and_types(obo):
    p = Pipeline.from_config(config(obo))
    assert isinstance(p.linker, EmbeddingLinker) and len(p.linker.concepts.concepts) == 3
    assert p.extractor.entity_types == ["DISEASE"]
    assert set(p.run("text").nodes) == {"INS", "insulin", "pancreas"}


def test_config_keeps_explicit_entity_types(obo):
    p = Pipeline.from_config(config(obo, extractor={"name": "llm", "llm": "fake", "entity_types": ["GENE"]}))
    assert p.extractor.entity_types == ["GENE"]


def test_config_rejects_bad_ontology_setups(obo):
    with pytest.raises(ConfigError, match="does not support ontologies"):
        Pipeline.from_config(config(obo, linker="none"))
    with pytest.raises(ConfigError, match="top level"):
        Pipeline.from_config(config(obo, linker={"embedder": "fake", "ontologies": []}))
    with pytest.raises(ConfigError, match="list"):
        Pipeline.from_config(config(obo, ontologies={"name": "obo"}))
