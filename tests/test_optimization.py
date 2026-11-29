import pytest
import yaml

from graph_extraction.optimization import main as optimize_main
from graph_extraction.core.types import Entity, Extraction, Relation
from graph_extraction.evaluation import BenchmarkExample, graph_metrics, load_benchmark
from graph_extraction.optimization import apply_search_params, optimize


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
