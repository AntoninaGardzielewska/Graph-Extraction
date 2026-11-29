import json
from pathlib import Path

import pytest

from graph_extraction import ConfigError, Entity, Extraction, Pipeline, Relation, evaluate, main, register
from graph_extraction.llm_clients.base import LLMClient
from graph_extraction.stages.sink.memory import MemorySink

TEXTBOOK = Path(__file__).resolve().parents[1] / "data" / "textbook"
needs_textbook = pytest.mark.skipif(not TEXTBOOK.exists(), reason="data/textbook not present")


@register("llm", "echo")
class EchoLLM(LLMClient):
    """Predicts one GENE: the first word of the text."""

    def complete(self, prompt, system="", max_tokens=16000):
        return ""

    def complete_structured(self, prompt, schema, system="", max_tokens=16000):
        return Extraction(entities=[Entity(name=prompt.split()[1], type="GENE")], relations=[])


@pytest.fixture
def gold_dir(tmp_path):
    """Documents a and b, no manifest; each text starts with its one gold entity."""
    (tmp_path / "texts").mkdir()
    (tmp_path / "gold").mkdir()
    for doc_id, name in [("a", "TP53"), ("b", "p53")]:
        (tmp_path / "texts" / f"{doc_id}.txt").write_text(f"{name} is a gene.")
        gold = Extraction(entities=[Entity(name=name, type="GENE")], relations=[])
        (tmp_path / "gold" / f"{doc_id}.json").write_text(gold.model_dump_json())
    return tmp_path


def echo(gold_dir, **evaluation):
    return {"extractor": {"name": "llm", "llm": "echo"}, "evaluation": {"gold_dir": str(gold_dir), **evaluation}}


# End to end on a gold document with the fake LLM; the configured sink is unused.
@needs_textbook
def test_textbook_document_with_fake_llm(tmp_path):
    out, graph = tmp_path / "report.json", tmp_path / "g.graphml"
    report = evaluate({
        "extractor": {"name": "llm", "llm": "fake"},
        "sink": {"name": "networkx", "path": str(graph)},
        "evaluation": {"gold_dir": str(TEXTBOOK), "documents": ["ap2e-17-9-insulin"], "output": str(out)},
    })
    # Fake LLM: INS, insulin (PROTEIN), pancreas (ORGAN). Gold: 32 entities, 29 relations, no INS.
    m = report.exact
    assert (m.entities.tp, m.entities.fp, m.entities.fn) == (2, 1, 30)
    assert m.entities_typed.tp == 0
    assert (m.relations.tp, m.relations.fp, m.relations.fn) == (0, 2, 29)
    assert [r.reason for r in report.documents[0].relations.false_positives] == ["unresolved_endpoint", "reversed"]
    assert json.loads(out.read_text(encoding="utf-8"))["exact"]["entities"]["tp"] == 2
    assert not graph.exists()


# `eval` CLI in fuzzy mode prints the table and writes both scores.
@needs_textbook
def test_cli_eval(tmp_path, capsys):
    cfg, out = tmp_path / "c.yaml", tmp_path / "r.json"
    cfg.write_text(f"extractor: {{name: llm, llm: fake}}\nevaluation: {{gold_dir: {json.dumps(str(TEXTBOOK))}, match: fuzzy}}\n")
    assert main(["eval", str(cfg), "-d", "ap2e-17-9-insulin", "-o", str(out)]) == 0
    assert "entities (fuzzy)" in capsys.readouterr().out
    assert {"exact", "fuzzy"} <= set(json.loads(out.read_text(encoding="utf-8")))


# Linker state doesn't leak between documents, as it would in a shared pipeline.
def test_fresh_pipeline_per_document(gold_dir):
    linker = {"name": "embedding", "embedder": {"name": "fake", "table": {"TP53": [1, 0], "p53": [1, 0]}}}
    cfg = {**echo(gold_dir), "linker": linker}
    with Pipeline.from_config({**cfg, "sink": "memory"}) as shared:
        shared.run("TP53 is a gene.")
        assert [e.name for e in shared.run("p53 is a gene.").entities] == ["TP53"]
    report = evaluate(cfg)
    assert [[e.name for e in d.prediction.entities] for d in report.documents] == [["TP53"], ["p53"]]


# Keyword arguments override the evaluation section.
def test_overrides(gold_dir):
    report = evaluate(echo(gold_dir), documents=["b"], match="fuzzy")
    assert [d.id for d in report.documents] == ["b"] and report.fuzzy is not None


# Pipeline.from_config ignores the evaluation section.
def test_pipeline_ignores_evaluation_section():
    cfg = {"extractor": {"name": "llm", "llm": "fake"}, "sink": "memory", "evaluation": {"match": "fuzzy"}}
    with Pipeline.from_config(cfg) as p:
        assert p.run("text").entities


# Bad evaluation sections raise ConfigError.
@pytest.mark.parametrize("section", [{"match": "approx"}, {"treshold": 0.9}, {"fuzzy_threshold": 0}, "fuzzy"])
def test_bad_evaluation_config(section):
    with pytest.raises(ConfigError, match="Invalid evaluation config"):
        evaluate({"extractor": {"name": "llm", "llm": "echo"}, "evaluation": section})


# An unknown document id fails with a missing-file error.
def test_unknown_document(gold_dir):
    with pytest.raises(FileNotFoundError):
        evaluate(echo(gold_dir, documents=["a", "c"]))


# Without -o or evaluation.output, the CLI writes out/eval/<config name>-<gold set>.json.
def test_cli_default_report_path(gold_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "echo.yaml").write_text(f"extractor: {{name: llm, llm: echo}}\nevaluation: {{gold_dir: {json.dumps(str(gold_dir))}}}\n")
    assert main(["eval", "echo.yaml"]) == 0
    assert (tmp_path / "out" / "eval" / f"echo-{gold_dir.name}.json").exists()


@pytest.fixture
def split_gold_dir(gold_dir):
    """gold_dir with a manifest: a is dev, b is test."""
    manifest = [{"id": "a", "split": "dev"}, {"id": "b", "split": "test"}]
    (gold_dir / "manifest.json").write_text(json.dumps(manifest))
    return gold_dir


# split keeps one manifest split; it combines with documents.
def test_split(split_gold_dir):
    assert [d.id for d in evaluate(echo(split_gold_dir), split="test").documents] == ["b"]
    assert [d.id for d in evaluate(echo(split_gold_dir, documents=["a", "b"]), split="dev").documents] == ["a"]
    assert [d.id for d in evaluate(echo(split_gold_dir)).documents] == ["a", "b"]


# An unknown split, or a split without a manifest, is a ConfigError.
def test_bad_split(split_gold_dir, tmp_path):
    with pytest.raises(ConfigError, match=r"its splits are \['dev', 'test'\]"):
        evaluate(echo(split_gold_dir), split="train")
    (split_gold_dir / "manifest.json").unlink()
    with pytest.raises(ConfigError, match="needs"):
        evaluate(echo(split_gold_dir), split="test")


# limit scores a seeded random sample, in manifest order.
def test_limit(split_gold_dir):
    picks = {seed: [d.id for d in evaluate(echo(split_gold_dir), limit=1, seed=seed).documents] for seed in range(6)}
    assert all(len(p) == 1 for p in picks.values()) and {p[0] for p in picks.values()} == {"a", "b"}
    assert [d.id for d in evaluate(echo(split_gold_dir), limit=1, seed=3).documents] == picks[3]
    assert [d.id for d in evaluate(echo(split_gold_dir), limit=5).documents] == ["a", "b"]


# One config, another gold set: -g overrides evaluation.gold_dir; the default report name follows it.
def test_cli_gold_dir_and_split(split_gold_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "echo.yaml").write_text("extractor: {name: llm, llm: echo}\nevaluation: {gold_dir: nowhere}\n")
    assert main(["eval", "echo.yaml", "-g", str(split_gold_dir), "-s", "test"]) == 0
    assert "1 documents" in capsys.readouterr().out
    report = json.loads((tmp_path / "out" / "eval" / f"echo-{split_gold_dir.name}-test.json").read_text())
    assert report["settings"]["split"] == "test" and report["settings"]["documents"] == ["b"]


# A bad evaluation section makes the CLI exit with code 2.
def test_cli_bad_config(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("extractor: llm\nevaluation: {match: approx}\n")
    assert main(["eval", str(cfg)]) == 2
    assert "Invalid evaluation config" in capsys.readouterr().err


# Memory sink: OTHER type upgraded, aliases combined, duplicate relations dropped.
def test_memory_sink():
    sink = MemorySink()
    rel = Relation(subject="insulin", predicate="BINDS", object="receptor")
    sink.write(Extraction(entities=[Entity(name="insulin", type="OTHER", aliases=["Insulin"])], relations=[rel]))
    sink.write(Extraction(entities=[Entity(name="insulin", type="HORMONE", aliases=["INS"])], relations=[rel]))
    out = sink.result()
    assert [(e.name, e.type, e.aliases) for e in out.entities] == [("insulin", "HORMONE", ["Insulin", "INS"])]
    assert len(out.relations) == 1
