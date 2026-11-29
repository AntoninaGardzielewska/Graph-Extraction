"""Evaluate a pipeline config on a gold set: texts/<id>.txt, gold/<id>.json, optional manifest.json."""

import json
import logging
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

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
    split: str | None = None  # manifest split (e.g. test); default: all
    documents: list[str] | None = None  # ids; default: all (of the split)
    limit: int | None = Field(None, gt=0)  # score a random sample of this many documents
    seed: int = 0  # of the sample
    output: Path | None = None  # JSON report; the CLI defaults to default_output()

    def default_output(self, config_name: str) -> Path:
        """out/eval/<config name>-<gold set>[-<split>].json"""
        parts = [config_name, self.gold_dir.resolve().name, *([self.split] if self.split else [])]
        return Path("out", "eval", "-".join(parts) + ".json")


class DocumentReport(Score):
    id: str
    prediction: Extraction


class EvaluationReport(BaseModel):
    settings: EvaluationConfig
    exact: Metrics  # micro-averaged over documents
    fuzzy: Metrics | None = None
    documents: list[DocumentReport]

    def summary(self) -> str:
        s = self.settings
        modes = [("", self.exact)] + ([(" (fuzzy)", self.fuzzy)] if self.fuzzy else [])
        rows = [("entities", "entities"), ("entities + type", "entities_typed"), ("relations", "relations"),
                ("relations, unlabeled", "relations_unlabeled"),
                ("entity types, macro", "entity_types"), ("predicates, macro", "predicates")]
        lines = [f"{len(self.documents)} documents from {s.gold_dir} ({f'split {s.split}' if s.split else 'all splits'}),"
                 f" match: {s.match}", f"{'':28}{'P':>7}{'R':>7}{'F1':>7}"]
        for name, field in rows:
            for suffix, m in modes:
                v = getattr(m, field)
                v = getattr(v, "macro", v)
                lines.append(f"{name + suffix:28}{v.precision:7.3f}{v.recall:7.3f}{v.f1:7.3f}")
        lines += [f"typing accuracy{suffix}: {m.typing.accuracy:.3f}" for suffix, m in modes]
        return "\n".join(lines)

    def write(self) -> None:
        """Write the report as JSON to ``settings.output``."""
        path = self.settings.output
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")


def _select(s: EvaluationConfig) -> list[str]:
    """Document ids to score: ``documents`` or all (manifest order), in ``split``, sampled down to ``limit``."""
    root, path = s.gold_dir, s.gold_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if s.documents is not None:
        ids = list(s.documents)
    elif manifest is not None:
        ids = [d["id"] for d in manifest]
    else:
        ids = sorted(p.stem for p in (root / "gold").glob("*.json"))

    splits = {d["id"]: d.get("split") for d in manifest or []}
    names = sorted({x for x in splits.values() if x})
    if s.split:
        if manifest is None:
            raise ConfigError(f"split {s.split!r} needs {path}")
        ids = [i for i in ids if splits.get(i) == s.split]
        if not ids:
            raise ConfigError(f"No documents in split {s.split!r} of {root}; its splits are {names}")
    elif len(names) > 1 and s.documents is None:
        log.warning("%s has splits %s and none was chosen; scoring all of them", root, names)

    if s.limit is not None and s.limit < len(ids):
        keep = set(random.Random(s.seed).sample(ids, s.limit))
        ids = [i for i in ids if i in keep]
    if not ids:
        raise ConfigError(f"No gold documents in {root}")
    return ids


def _documents(s: EvaluationConfig) -> list[tuple[str, str, Extraction]]:
    root = s.gold_dir
    return [
        (i, (root / "texts" / f"{i}.txt").read_text(encoding="utf-8"),
         Extraction.model_validate_json((root / "gold" / f"{i}.json").read_text(encoding="utf-8")))
        for i in _select(s)
    ]


def evaluate(config: str | Path | dict[str, Any], **overrides: Any) -> EvaluationReport:
    """Run the pipeline in ``config`` on each gold document and score it.

    Keyword arguments override the ``evaluation`` section (``None`` values are
    ignored). Each document gets a fresh pipeline, so linker state never
    carries over; its sink is swapped for ``memory``. The report is written to
    ``output`` if one is set.
    """
    cfg = load_config(config)
    try:
        s = EvaluationConfig(**{**(cfg.get("evaluation") or {}), **{k: v for k, v in overrides.items() if v is not None}})
    except (TypeError, ValidationError) as e:
        raise ConfigError(f"Invalid evaluation config: {e}") from None

    docs = []
    for doc_id, text, gold in _documents(s):
        log.info("Evaluating %s", doc_id)
        with Pipeline.from_config({**cfg, "sink": "memory"}) as p:
            pred = p.run(text)
        docs.append(DocumentReport(id=doc_id, prediction=pred, **dict(score(gold, pred, s))))

    parts = ("entities", "relations", "relations_unlabeled")
    alignments = [
        Alignment(**{f: [x for d in docs for x in getattr(getattr(d, part), f)] for f in Alignment.model_fields})
        for part in parts
    ]
    report = EvaluationReport(
        settings=s.model_copy(update={"documents": [d.id for d in docs]}),
        exact=metrics(*alignments),
        fuzzy=metrics(*alignments, fuzzy=True) if s.match == "fuzzy" else None,
        documents=docs,
    )
    if report.settings.output:
        report.write()
    return report
