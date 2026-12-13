import inspect
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ..stages.chunker.base import Chunker
from ..stages.extractor.base import Extractor
from ..stages.linker.base import Linker
from ..stages.profiler.base import Profiler
from ..stages.sink.base import Sink
from .config import load_config
from .registry import ConfigError, Spec, build_spec, get
from .sources import Source
from .types import Extraction


class Pipeline:
    """text -> profiler -> chunker -> extractor -> linker -> sink.

    Every text is a source. The profiler reads it once for its study
    parameters (they go to the sink's source table, never into the graph);
    the rest extracts the graph, and every entity and relation records the
    sources that state it.

    Usage::

        with Pipeline.from_config("config.yaml") as p:
            graph = p.run(text)

    ``run`` can be called repeatedly; results accumulate in the sink. The sink
    is closed (e.g. its file written) when the ``with`` block exits or
    ``close()`` is called.
    """

    def __init__(
        self,
        extractor: Extractor,
        sink: Sink,
        chunker: Chunker | None = None,
        linker: Linker | None = None,
        profiler: Profiler | None = None,
    ):
        self.extractor = extractor
        self.sink = sink
        self.chunker = chunker
        self.linker = linker
        self.profiler = profiler

    @classmethod
    def from_config(cls, config: str | Path | dict[str, Any]) -> "Pipeline":
        cfg = load_config(config)
        extractor, linker = cfg.get("extractor"), cfg.get("linker")
        if cfg.get("ontologies"):
            ontologies = [build_spec("ontology", spec) for spec in cfg["ontologies"]]
            types = list(dict.fromkeys(o.type for o in ontologies))
            extractor = _with_default(extractor, "extractor", None, "entity_types", types)
            linker = _with_default(linker, "linker", "embedding", "ontologies", ontologies, required=True)
        return cls(
            profiler=build_spec("profiler", _profiler_spec(cfg.get("profiler"), extractor)),
            chunker=build_spec("chunker", cfg.get("chunker"), default="none"),
            extractor=build_spec("extractor", extractor),
            linker=build_spec("linker", linker, default="none"),
            sink=build_spec("sink", cfg.get("sink")),
        )

    def _chunks(self, text: str) -> list[str]:
        return self.chunker(text) if self.chunker else [text]

    def profile(self, name: str, text: str) -> Source:
        """The source ``name`` with its study parameters and score."""
        if self.profiler is None:
            return Source(name=name, breakdown=["not profiled: 1"])
        return self.profiler(name, text)

    def extract(self, text: str, source: str | None = None) -> Iterator[tuple[str, Extraction]]:
        """Chunk, extract and link one text, yielding ``(chunk, extraction)``
        without writing to the sink. Entities and relations are tagged with
        ``source``. Linker state carries over between calls, so names from
        different texts are linked to the same entities."""
        for chunk in self._chunks(text):
            if chunk.strip():
                ex = self.extractor(chunk)
                if self.linker:
                    ex = self.linker(ex, chunk)
                if source is not None:
                    for item in (*ex.entities, *ex.relations):
                        if source not in item.sources:
                            item.sources.append(source)
                yield chunk, ex

    def run(self, texts: str | Iterable[str] | Mapping[str, str]):
        """Extract from one text or many; returns ``sink.result()``.

        Each text is a source: give ``{name: text}`` to name them, otherwise
        they are "text" (one) or "text 1", "text 2"... Each is profiled once,
        and the sink gets the source before its extractions."""
        for name, text in _named(texts).items():
            self.sink.add_source(self.profile(name, text))
            for _, ex in self.extract(text, source=name):
                self.sink.write(ex)
        return self.sink.result()

    def close(self) -> None:
        self.sink.close()

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _with_default(spec: Spec | None, stage: str, default: str | None, param: str, value, required: bool = False):
    """Add ``param=value`` to a stage spec unless it already sets it.

    Stages that don't take ``param`` are left alone, or rejected when
    ``required`` (e.g. ontologies with ``linker: none``).
    """
    if spec is None:
        spec = default
    if spec is None:
        return None  # build_spec reports the missing stage
    params = {"name": spec} if isinstance(spec, str) else dict(spec)
    name = params.get("name") or default
    if param in params:
        if required:
            raise ConfigError(f"Set {param} at the top level of the config, not inside {stage}")
        return params
    if param not in inspect.signature(get(stage, name)).parameters:
        if required:
            raise ConfigError(f"{stage} {name!r} does not support {param}; use e.g. {stage}: {default}")
        return params
    return {**params, "name": name, param: value}


def _named(texts: str | Iterable[str] | Mapping[str, str]) -> dict[str, str]:
    if isinstance(texts, str):
        return {"text": texts}
    if isinstance(texts, Mapping):
        return dict(texts)
    texts = list(texts)
    if len(texts) == 1:
        return {"text": texts[0]}
    return {f"text {i}": t for i, t in enumerate(texts, 1)}


def _profiler_spec(spec: Spec | None, extractor: Spec | None) -> Spec:
    """The profiler is on by default and uses the extractor's language model.

    Without a ``profiler`` section, a pipeline whose extractor has an ``llm``
    profiles its sources with that model; one without (a custom extractor)
    gets no profiler. ``profiler: none`` switches it off.
    """
    llm = extractor.get("llm") if isinstance(extractor, Mapping) else None
    if spec is None:
        if llm is None and not (extractor == "llm" or (isinstance(extractor, Mapping) and extractor.get("name") == "llm")):
            return "none"
        spec = "llm"
    params = {"name": spec} if isinstance(spec, str) else dict(spec)
    if params.get("name") == "llm" and "llm" not in params and llm is not None:
        params["llm"] = llm
    return params
