import json

import networkx as nx
import pytest

from graph_extraction import ConfigError, Pipeline, main
from graph_extraction.stages.chunker.simple import ParagraphChunker


def config(tmp_path, sink):
    return {"extractor": {"name": "llm", "llm": "fake"}, "sink": sink}


def test_run_networkx(tmp_path):
    with Pipeline.from_config(config(tmp_path, "networkx")) as p:
        g = p.run(["one", "two"])
    assert set(g.nodes) == {"INS", "insulin", "pancreas"}
    assert g.nodes["INS"]["type"] == "GENE"
    assert g.number_of_edges() == 2  # same facts from both texts are merged


@pytest.mark.parametrize("ext", ["graphml", "gexf", "json"])
def test_networkx_writes_file_on_close(tmp_path, ext):
    path = tmp_path / "sub" / f"g.{ext}"
    with Pipeline.from_config(
        config(tmp_path, {"name": "networkx", "path": str(path)})
    ) as p:
        p.run("text")
    assert path.exists() and path.stat().st_size > 0
    if ext == "graphml":
        assert set(nx.read_graphml(path).nodes) == {"INS", "insulin", "pancreas"}


def test_jsonl(tmp_path):
    path = tmp_path / "out.jsonl"
    with Pipeline.from_config(
        config(tmp_path, {"name": "jsonl", "path": str(path)})
    ) as p:
        p.run(["a", "b"])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    # Each source first (with its study parameters), then its extractions.
    assert [next(iter(line)) for line in lines] == ["source", "entities", "source", "entities"]
    assert [lines[0]["source"]["name"], lines[2]["source"]["name"]] == ["text 1", "text 2"]
    assert lines[1]["entities"][0]["sources"] == ["text 1"]


def test_yaml_config_and_unknown_keys(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("extractor: {name: llm, llm: fake}\nsink: networkx\n")
    assert Pipeline.from_config(f).sink.__class__.__name__ == "NetworkXSink"
    f.write_text("extractor: llm\nsink: networkx\nsinks: oops\n")
    with pytest.raises(ConfigError, match="sinks"):
        Pipeline.from_config(f)


def test_paragraph_chunker():
    text = "aaaa bbbb.\n\ncccc.\n\n" + "dddd. " * 5
    chunks = ParagraphChunker(max_chars=12)(text)
    assert all(len(c) <= 12 for c in chunks)
    assert "".join(chunks).replace("\n", "").replace(" ", "") == text.replace(
        "\n", ""
    ).replace(" ", "")


def test_cli(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    out = tmp_path / "g.json"
    cfg.write_text(
        f"extractor: {{name: llm, llm: fake}}\nsink: {{name: networkx, path: {out}}}\n"
        "tracking: {enabled: false}\n"
    )
    src = tmp_path / "in.txt"
    src.write_text("Some text")
    assert main([str(cfg), str(src)]) == 0
    assert "3 entities, 2 relations" in capsys.readouterr().err
    assert json.loads(out.read_text())["nodes"]


def test_cli_bad_config(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("extractor: llm\nsink: nope\n")
    assert main([str(cfg)]) == 2
    assert "Unknown sink 'nope'" in capsys.readouterr().err
