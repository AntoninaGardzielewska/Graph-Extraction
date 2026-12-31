"""YAML extraction benchmarks, scored with the same matcher as ``graph-extraction eval``."""

from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, Field

from ..core.types import Entity, Extraction, Relation
from .metrics import PRF, prf
from .scoring import MatchOptions, combine, score


class BenchmarkExample(BaseModel):
    """One text and its gold-standard graph from a YAML benchmark."""

    text: str = Field(min_length=1)
    entities: list[Entity]
    relations: list[Relation]

    def extraction(self) -> Extraction:
        return Extraction(entities=self.entities, relations=self.relations)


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


# Objective names -> the eval metric they read. "entity" is typed: the same
# concept *and* type, like the gold (name, type) pairs of a benchmark.
METRIC_SOURCES = {
    "entity": "entities_typed",
    "entity_untyped": "entities",
    "relation": "relations",
    "relation_unlabeled": "relations_unlabeled",
}
METRICS = frozenset(
    f"{kind}_{measure}"
    for kind in (*METRIC_SOURCES, "graph")
    for measure in ("precision", "recall", "f1")
)


def graph_metrics(
    predicted: Iterable[Extraction],
    reference: Iterable[BenchmarkExample],
    options: MatchOptions | None = None,
) -> dict[str, float]:
    """Micro precision, recall and F1 over all examples, scored like
    ``graph-extraction eval`` (normalised names, aliases, optional fuzzy mode).

    ``graph_*`` pools typed entities and relations. With ``match="fuzzy"``
    the fuzzy scores are returned.
    """
    predicted = list(predicted)
    reference = list(reference)
    if len(predicted) != len(reference):
        raise ValueError("Predictions and benchmark examples must have equal length")
    options = options or MatchOptions()
    scores = [score(gold.extraction(), pred, options) for pred, gold in zip(predicted, reference)]
    m = combine(scores, fuzzy=options.match == "fuzzy")

    out: dict[str, float] = {}
    for kind, field in METRIC_SOURCES.items():
        out.update(_flat(kind, getattr(m, field)))
    e, r = m.entities_typed, m.relations
    graph = prf(e.tp + r.tp, e.fp + r.fp, e.fn + r.fn)
    out.update(_flat("graph", graph))
    return out


def _flat(kind: str, p: PRF) -> dict[str, float]:
    return {f"{kind}_precision": p.precision, f"{kind}_recall": p.recall, f"{kind}_f1": p.f1}
