"""Exact-match graph metrics for YAML extraction benchmarks."""

from collections import Counter
from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, Field

from ..core.types import Entity, Extraction, Relation


class BenchmarkExample(BaseModel):
    """One text and its gold-standard graph from a YAML benchmark."""

    text: str = Field(min_length=1)
    entities: list[Entity]
    relations: list[Relation]


def load_benchmark(path: str | Path) -> list[BenchmarkExample]:
    """Load YAML ``examples`` with text and gold entities and relations."""
    try:
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid benchmark YAML {path}: {error}") from error
    if not isinstance(content, dict) or not isinstance(content.get("examples"), list):
        raise ValueError(f"Benchmark {path} must contain an 'examples' list")
    examples = []
    for index, record in enumerate(content["examples"], start=1):
        try:
            examples.append(BenchmarkExample.model_validate(record))
        except ValueError as error:
            raise ValueError(
                f"Invalid benchmark record at {path}:examples[{index}]: {error}"
            ) from error
    if not examples:
        raise ValueError(f"Benchmark {path} contains no examples")
    return examples


def _prf(predicted: Counter, reference: Counter, prefix: str) -> dict[str, float]:
    true_positive = sum((predicted & reference).values())
    predicted_count = sum(predicted.values())
    reference_count = sum(reference.values())
    precision = (
        true_positive / predicted_count
        if predicted_count
        else float(not reference_count)
    )
    recall = (
        true_positive / reference_count
        if reference_count
        else float(not predicted_count)
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_f1": f1,
    }


def graph_metrics(
    predicted: Iterable[Extraction],
    reference: Iterable[BenchmarkExample],
) -> dict[str, float]:
    """Compute micro precision, recall, and F1 for entities, relations, and graphs."""
    predicted = list(predicted)
    reference = list(reference)
    if len(predicted) != len(reference):
        raise ValueError("Predictions and benchmark examples must have equal length")

    predicted_entities: Counter = Counter()
    reference_entities: Counter = Counter()
    predicted_relations: Counter = Counter()
    reference_relations: Counter = Counter()
    predicted_graph: Counter = Counter()
    reference_graph: Counter = Counter()

    for sample_index, (prediction, gold) in enumerate(zip(predicted, reference)):
        pred_entities = {
            (sample_index, entity.name, entity.type) for entity in prediction.entities
        }
        gold_entities = {
            (sample_index, entity.name, entity.type) for entity in gold.entities
        }
        pred_relations = {
            (sample_index, rel.subject, rel.predicate, rel.object)
            for rel in prediction.relations
        }
        gold_relations = {
            (sample_index, rel.subject, rel.predicate, rel.object)
            for rel in gold.relations
        }
        predicted_entities.update(pred_entities)
        reference_entities.update(gold_entities)
        predicted_relations.update(pred_relations)
        reference_relations.update(gold_relations)
        predicted_graph.update(("entity", *item) for item in pred_entities)
        predicted_graph.update(("relation", *item) for item in pred_relations)
        reference_graph.update(("entity", *item) for item in gold_entities)
        reference_graph.update(("relation", *item) for item in gold_relations)

    return {
        **_prf(predicted_entities, reference_entities, "entity"),
        **_prf(predicted_relations, reference_relations, "relation"),
        **_prf(predicted_graph, reference_graph, "graph"),
    }
