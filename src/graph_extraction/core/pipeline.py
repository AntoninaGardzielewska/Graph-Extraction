import inspect
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ..stages.chunker.base import Chunker
from ..stages.extractor.base import Extractor
from ..stages.linker.base import Linker
from ..stages.sink.base import Sink
from .config import load_config
from .registry import ConfigError, Spec, build_spec, get
from .types import Extraction


class Pipeline:
    """text -> chunker -> extractor -> linker -> sink.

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
    ):
        self.extractor = extractor
        self.sink = sink
        self.chunker = chunker
        self.linker = linker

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
            chunker=build_spec("chunker", cfg.get("chunker"), default="none"),
            extractor=build_spec("extractor", extractor),
            linker=build_spec("linker", linker, default="none"),
            sink=build_spec("sink", cfg.get("sink")),
        )

    def _chunks(self, text: str) -> list[str]:
        return self.chunker(text) if self.chunker else [text]

    def extract(self, text: str) -> Iterator[tuple[str, Extraction]]:
        """Chunk, extract and link one text, yielding ``(chunk, extraction)``
        without writing to the sink. Linker state carries over between calls,
        so names from different texts are linked to the same entities."""
        for chunk in self._chunks(text):
            if chunk.strip():
                ex = self.extractor(chunk)
                if self.linker:
                    ex = self.linker(ex, chunk)
                yield chunk, ex

    def run(self, texts: str | Iterable[str]):
        """Extract from one text or many; returns ``sink.result()``."""
        if isinstance(texts, str):
            texts = [texts]
        for text in texts:
            for _, ex in self.extract(text):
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
