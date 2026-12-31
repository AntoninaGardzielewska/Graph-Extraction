import pytest
import yaml

from graph_extraction.optimization import main as optimize_main
from graph_extraction.core.types import Entity, Extraction, Relation
from graph_extraction.core.registry import ConfigError
from graph_extraction.evaluation import METRICS, BenchmarkExample, MatchOptions, graph_metrics, load_benchmark
from graph_extraction.optimization import apply_search_params, evaluate_pipeline, optimize


def test_graph_metrics_compare_exact_entities_and_relations():
    gold = BenchmarkExample(
        text="text",
        entities=[Entity(name="A", type="GENE"), Entity(name="B", type="DISEASE")],
        relations=[Relation(subject="A", predicate="CAUSES", object="B")],
    )
    prediction = Extraction(
        entities=[Entity(name="A", type="GENE"), Entity(name="B", type="OTHER")],
        relations=[Relation(subject="A", predicate="CAUSES", object="B")],
    )

    metrics = graph_metrics([prediction], [gold])

    assert metrics["entity_f1"] == pytest.approx(0.5)
    assert metrics["relation_f1"] == 1
    assert metrics["graph_f1"] == pytest.approx(2 / 3)


def test_apply_search_params_expands_stage_shorthand():
    config = {"extractor": "llm"}

    apply_search_params(
        config,
        {"extractor.max_tokens": 4096, "extractor.llm.model": "test-model"},
    )

    assert config == {
        "extractor": {
            "name": "llm",
            "max_tokens": 4096,
            "llm": {"name": "anthropic", "model": "test-model"},
        }
    }

    config = {"extractor": {"name": "llm", "llm": "ollama"}}
    apply_search_params(config, {"extractor.llm.model": "qwen2.5:7b-instruct"})
    assert config["extractor"]["llm"] == {
        "name": "ollama",
        "model": "qwen2.5:7b-instruct",
    }


def test_load_benchmark_reports_invalid_line(tmp_path):
    path = tmp_path / "benchmark.yaml"
    path.write_text("examples:\n  - text: missing graph\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"benchmark.yaml:examples\[1\]"):
        load_benchmark(path)


def test_optimize_uses_selected_metric_and_writes_best_config(tmp_path):
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(
        yaml.safe_dump(
            {
                "examples": [
                    {
                        "text": "Insulin is produced in the pancreas.",
                        "entities": [
                            {"name": "INS", "type": "GENE"},
                            {"name": "insulin", "type": "PROTEIN"},
                            {"name": "pancreas", "type": "ORGAN"},
                        ],
                        "relations": [
                            {
                                "subject": "INS",
                                "predicate": "ENCODES",
                                "object": "insulin",
                            },
                            {
                                "subject": "insulin",
                                "predicate": "PRODUCED_IN",
                                "object": "pancreas",
                            },
                        ],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    benchmark = load_benchmark(benchmark_path)
    config = {
        "extractor": {"name": "llm", "llm": "fake"},
        "sink": "networkx",
        "tracking": {"enabled": False},
        "optimization": {
            "n_trials": 1,
            "objective": "relation_f1",
            "study_name": "test-search",
            "search_space": {
                "extractor.max_tokens": {"type": "int", "low": 32, "high": 64}
            },
        },
    }

    study, best_config, metrics = optimize(config, benchmark, config["tracking"])

    assert study.best_value == 1
    assert metrics["relation_f1"] == 1
    assert (
        best_config["extractor"]["max_tokens"]
        == study.best_params["extractor.max_tokens"]
    )
    assert best_config["tracking"] == {"enabled": False}
    assert "optimization" not in best_config


def test_optimizer_cli_reads_dataset_and_output_paths_from_yaml(tmp_path, capsys):
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(
        yaml.safe_dump(
            {
                "examples": [
                    {
                        "text": "Insulin is produced in the pancreas.",
                        "entities": [
                            {"name": "INS", "type": "GENE"},
                            {"name": "insulin", "type": "PROTEIN"},
                            {"name": "pancreas", "type": "ORGAN"},
                        ],
                        "relations": [
                            {
                                "subject": "INS",
                                "predicate": "ENCODES",
                                "object": "insulin",
                            },
                            {
                                "subject": "insulin",
                                "predicate": "PRODUCED_IN",
                                "object": "pancreas",
                            },
                        ],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    experiment_path = tmp_path / "experiment_001.yaml"
    experiment_path.write_text(
        yaml.safe_dump(
            {
                "extractor": {"name": "llm", "llm": "fake"},
                "sink": "networkx",
                "tracking": {"enabled": False},
                "optimization": {
                    "dataset": "benchmark.yaml",
                    "output_config": "results/best.yaml",
                    "n_trials": 1,
                    "search_space": {
                        "extractor.max_tokens": {
                            "type": "int",
                            "low": 32,
                            "high": 64,
                        }
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    assert optimize_main([str(experiment_path)]) == 0

    output = tmp_path / "results" / "best.yaml"
    best_config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert 32 <= best_config["extractor"]["max_tokens"] <= 64
    assert "optimization" not in best_config
    assert "best_config:" in capsys.readouterr().out


def _gold(entities, relations=()):
    return BenchmarkExample(
        text="text",
        entities=[Entity(name=n, type=t) for n, t in entities],
        relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations],
    )


def test_graph_metrics_match_aliases_like_eval():
    # The linker renamed "BC" to the ontology label and kept "BC" as an alias.
    gold = _gold([("BC", "DISEASE"), ("TP53", "GENE")], [("TP53", "CAUSES", "BC")])
    prediction = Extraction(
        entities=[Entity(name="breast cancer", type="DISEASE", aliases=["BC"]), Entity(name="TP53", type="GENE")],
        relations=[Relation(subject="TP53", predicate="CAUSES", object="breast cancer")],
    )
    metrics = graph_metrics([prediction], [gold])
    assert metrics["entity_f1"] == metrics["relation_f1"] == metrics["graph_f1"] == 1
    assert graph_metrics([prediction], [gold], MatchOptions(use_aliases=False))["entity_f1"] == 0.5


def test_graph_metrics_normalise_names_and_report_extra_metrics():
    gold = _gold([("pancreas", "ORGAN"), ("insulin", "PROTEIN")], [("insulin", "PRODUCED_IN", "pancreas")])
    prediction = Extraction(
        entities=[Entity(name="the Pancreas", type="ORGAN"), Entity(name="insulin", type="HORMONE")],
        relations=[Relation(subject="insulin", predicate="MADE_IN", object="the Pancreas")],
    )
    metrics = graph_metrics([prediction], [gold])
    assert metrics["entity_untyped_f1"] == 1  # both found
    assert metrics["entity_f1"] == 0.5  # one type wrong
    assert metrics["relation_f1"] == 0  # wrong predicate
    assert metrics["relation_unlabeled_f1"] == 1  # right edge
    assert set(metrics) == METRICS


def test_graph_metrics_fuzzy_mode():
    gold = _gold([("trp repressor", "PROTEIN")])
    prediction = Extraction(entities=[Entity(name="trp repressor protein", type="PROTEIN")], relations=[])
    assert graph_metrics([prediction], [gold])["entity_f1"] == 0
    assert graph_metrics([prediction], [gold], MatchOptions(match="fuzzy"))["entity_f1"] == 1


def _benchmark():
    return [_gold([("INS", "GENE"), ("insulin", "PROTEIN"), ("pancreas", "ORGAN")],
                  [("INS", "ENCODES", "insulin"), ("insulin", "PRODUCED_IN", "pancreas")])]


def _experiment(**extra):
    return {
        "extractor": {"name": "llm", "llm": "fake"},
        "sink": "networkx",
        "optimization": {
            "n_trials": 1,
            "objective": "graph_f1",
            "search_space": {"extractor.max_tokens": {"type": "int", "low": 32, "high": 64}},
        },
        **extra,
    }


def test_optimize_reads_match_options_from_evaluation_section():
    config = _experiment(evaluation={"match": "fuzzy", "gold_dir": "ignored"})
    _, best_config, metrics = optimize(config, _benchmark(), {"enabled": False})
    assert metrics["graph_f1"] == 1
    assert best_config["evaluation"] == {"match": "fuzzy", "gold_dir": "ignored"}

    with pytest.raises(ConfigError, match="Invalid evaluation config"):
        optimize(_experiment(evaluation={"match": "approx"}), _benchmark(), {"enabled": False})


def test_optimize_keeps_ontologies(tmp_path):
    obo = tmp_path / "t.obo"
    obo.write_text("format-version: 1.2\nontology: t\n\n[Term]\nid: T:1\nname: pancreas\n")
    config = _experiment(
        ontologies=[{"name": "obo", "path": str(obo), "type": "ORGAN"}],
        linker={"embedder": "fake", "cache_dir": None},
    )
    _, best_config, _ = optimize(config, _benchmark(), {"enabled": False})
    assert best_config["ontologies"] == config["ontologies"]
    # Trials really link to the ontology: pancreas gets its concept ID.
    _, predictions = evaluate_pipeline(best_config, _benchmark())
    assert {e.name: e.id for e in predictions[0].entities}["pancreas"] == "T:1"
