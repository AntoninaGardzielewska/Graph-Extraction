"""Evaluate a pipeline config on a gold set: texts/<id>.txt, gold/<id>.json, optional manifest.json."""

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from ..core.config import load_config
from ..core.pipeline import Pipeline
from ..core.registry import ConfigError
from ..core.types import Extraction
from ..stages.sink import memory as _memory  # noqa: F401  (registers the "memory" sink)
from .metrics import Metrics
from .scoring import Alignment, MatchOptions, Score, metrics, score

log = logging.getLogger(__name__)


class EvaluationConfig(MatchOptions):
    """The optional ``evaluation`` config section."""

    gold_dir: Path = Path("data/textbook")
    documents: list[str] | None = None  # default: all
    output: Path | None = None  # JSON report; the CLI defaults to out/eval/<config name>.json


class DocumentReport(Score):
    id: str
    prediction: Extraction


class EvaluationReport(BaseModel):
    settings: EvaluationConfig
    exact: Metrics  # micro-averaged over documents
    fuzzy: Metrics | None = None
    documents: list[DocumentReport]

    def summary(self) -> str:
        modes = [("", self.exact)] + ([(" (fuzzy)", self.fuzzy)] if self.fuzzy else [])
        rows = [("entities", "entities"), ("entities + type", "entities_typed"), ("relations", "relations"),
                ("entity types, macro", "entity_types"), ("predicates, macro", "predicates")]
        lines = [f"{len(self.documents)} documents, match: {self.settings.match}", f"{'':28}{'P':>7}{'R':>7}{'F1':>7}"]
        for name, field in rows:
            for suffix, m in modes:
                v = getattr(m, field)
                v = getattr(v, "macro", v)
                lines.append(f"{name + suffix:28}{v.precision:7.3f}{v.recall:7.3f}{v.f1:7.3f}")
        lines += [f"typing accuracy{suffix}: {m.typing.accuracy:.3f}" for suffix, m in modes]
        return "\n".join(lines)


def _documents(root: Path, ids: list[str] | None) -> list[tuple[str, str, Extraction]]:
    if ids is None:
        manifest = root / "manifest.json"
        ids = ([d["id"] for d in json.loads(manifest.read_text(encoding="utf-8"))] if manifest.exists()
               else sorted(p.stem for p in (root / "gold").glob("*.json")))
    if not ids:
        raise ConfigError(f"No gold documents in {root}")
    return [
        (i, (root / "texts" / f"{i}.txt").read_text(encoding="utf-8"),
         Extraction.model_validate_json((root / "gold" / f"{i}.json").read_text(encoding="utf-8")))
        for i in ids
    ]


def evaluate(config: str | Path | dict[str, Any], **overrides: Any) -> EvaluationReport:
    """Run the pipeline in ``config`` on each gold document and score it.

    Keyword arguments override the ``evaluation`` section. Each document gets a
    fresh pipeline, so linker state never carries over; its sink is swapped for
    ``memory``.
    """
    cfg = load_config(config)
    try:
        s = EvaluationConfig(**{**(cfg.get("evaluation") or {}), **{k: v for k, v in overrides.items() if v is not None}})
    except (TypeError, ValidationError) as e:
        raise ConfigError(f"Invalid evaluation config: {e}") from None

    docs = []
    for doc_id, text, gold in _documents(s.gold_dir, s.documents):
        log.info("Evaluating %s", doc_id)
        with Pipeline.from_config({**cfg, "sink": "memory"}) as p:
            pred = p.run(text)
        docs.append(DocumentReport(id=doc_id, prediction=pred, **dict(score(gold, pred, s))))

    ents, rels = (
        Alignment(**{f: [x for d in docs for x in getattr(getattr(d, part), f)] for f in Alignment.model_fields})
        for part in ("entities", "relations")
    )
    report = EvaluationReport(
        settings=s.model_copy(update={"documents": [d.id for d in docs]}),
        exact=metrics(ents, rels),
        fuzzy=metrics(ents, rels, fuzzy=True) if s.match == "fuzzy" else None,
        documents=docs,
    )
    if s.output:
        s.output.parent.mkdir(parents=True, exist_ok=True)
        s.output.write_text(report.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    return report
