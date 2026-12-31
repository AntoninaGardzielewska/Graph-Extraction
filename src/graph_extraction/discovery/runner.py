"""Run the pipeline over several sources and report cross-source paths and
what the merged graph says about the state of knowledge (insights)."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core.config import load_config
from ..core.pipeline import Pipeline
from ..core.registry import ConfigError
from ..stages.sink import memory as _memory  # noqa: F401  (registers the "memory" sink)
from .graph import SourceGraph
from .insights import InsightOptions, Insights, analyze_graph
from .paths import DiscoveredPath, PathOptions, find_paths

log = logging.getLogger(__name__)


class DiscoveryConfig(PathOptions):
    """The ``discovery`` config section."""

    model_config = ConfigDict(extra="forbid")

    output: Path | None = None  # JSON report path
    insights: InsightOptions = Field(default_factory=InsightOptions)


class DiscoveryReport(BaseModel):
    settings: DiscoveryConfig
    graph: SourceGraph
    paths: list[DiscoveredPath]
    insights: Insights | None = None

    def summary(self, max_paths: int = 20) -> str:
        g = self.graph
        disputed = sum(1 for e in g.edges.values() if e.disputed)
        lines = [
            f"{len(g.sources)} sources, {len(g.nodes)} entities, {len(g.edges)} relations"
            + (f", {disputed} disputed" if disputed else ""),
            *(f"  {p.name}: {p.summary()}" for p in g.profiles.values()),
            f"{len(self.paths)} cross-source paths (max {self.settings.max_hops} hops"
            f"{', arrows only' if not self.settings.undirected else ''})",
        ]
        shapes = {"chain": "", "shared_target": " [shared target]", "common_cause": " [common cause]", "mixed": " [mixed]"}
        for p in self.paths[:max_paths]:
            flags = shapes[p.shape] + " ⚠ contradicted by stronger evidence" if p.contradicted else " ⚠ disputed" if p.disputed else ""
            strength = f"  (strength {p.strength:g})" if p.strength is not None else ""
            lines.append(f"\n  {p.describe()}{strength}{flags}")
            for hop in p.hops:
                lines.append(f"      {hop.subject} -{hop.label()}-> {hop.object}   [{', '.join(hop.sources)}]")
        if len(self.paths) > max_paths:
            lines.append(f"\n  ... {len(self.paths) - max_paths} more in the JSON report")
        if self.insights:
            lines.append("\n" + self.insights.summary())
        return "\n".join(lines)

    def write(self, path: str | Path | None = None) -> Path:
        out = Path(path or self.settings.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out


def settings(config: Mapping[str, Any], **overrides: Any) -> DiscoveryConfig:
    """The ``discovery`` section with keyword overrides (``None`` ignored)."""
    section = dict(config.get("discovery") or {})
    section.update({k: v for k, v in overrides.items() if v is not None})
    try:
        return DiscoveryConfig(**section)
    except (TypeError, ValidationError) as e:
        raise ConfigError(f"Invalid discovery config: {e}") from None


def build_graph(pipeline: Pipeline, sources: Mapping[str, str]) -> SourceGraph:
    """Extract every source with one pipeline, so its linker matches entities
    across sources, and merge the results with provenance."""
    graph = SourceGraph()
    for name, text in sources.items():
        log.info("Profiling and extracting source %s", name)
        graph.add_source(pipeline.profile(name, text))
        for chunk, ex in pipeline.extract(text, source=name):
            graph.add(name, chunk, ex)
    return graph


def discover(
    config: str | Path | dict[str, Any],
    sources: Mapping[str, str] | list[str | Path],
    **overrides: Any,
) -> DiscoveryReport:
    """Extract ``sources`` with the pipeline in ``config`` and find the paths
    that only exist when they are combined.

    ``sources`` maps a name to its text, or is a list of text files (named
    after the file). Keyword arguments override the ``discovery`` section
    (``max_hops=3``, ``undirected=False``...). The report is written to
    ``output`` if one is set.
    """
    cfg = load_config(config)
    s = settings(cfg, **overrides)
    texts = _read(sources)
    if len(texts) < 2:
        raise ValueError("Discovery needs at least two sources")
    with Pipeline.from_config({**cfg, "sink": "memory"}) as pipeline:
        graph = build_graph(pipeline, texts)
    graph.analyze(s.min_source_score)
    report = DiscoveryReport(
        settings=s, graph=graph, paths=find_paths(graph, s), insights=analyze_graph(graph, s.insights)
    )
    if s.output:
        report.write()
    return report


def _read(sources: Mapping[str, str] | list[str | Path]) -> dict[str, str]:
    if isinstance(sources, Mapping):
        return dict(sources)
    paths = [Path(p) for p in sources]
    # Name sources by file stem; fall back to the full path when stems clash.
    stems = [p.stem for p in paths]
    names = [p.stem if stems.count(p.stem) == 1 else str(p) for p in paths]
    return {name: p.read_text(encoding="utf-8") for name, p in zip(names, paths)}
