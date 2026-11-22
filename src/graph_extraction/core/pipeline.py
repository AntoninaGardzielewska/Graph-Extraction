from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..stages.chunker.base import Chunker
from ..stages.extractor.base import Extractor
from ..stages.linker.base import Linker
from ..stages.sink.base import Sink
from .config import load_config
from .registry import build_spec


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
        return cls(
            chunker=build_spec("chunker", cfg.get("chunker"), default="none"),
            extractor=build_spec("extractor", cfg.get("extractor")),
            linker=build_spec("linker", cfg.get("linker"), default="none"),
            sink=build_spec("sink", cfg.get("sink")),
        )

    def _chunks(self, text: str) -> list[str]:
        return self.chunker(text) if self.chunker else [text]

    def run(self, texts: str | Iterable[str]):
        """Extract from one text or many; returns ``sink.result()``."""
        if isinstance(texts, str):
            texts = [texts]
        for text in texts:
            for chunk in self._chunks(text):
                if chunk.strip():
                    ex = self.extractor(chunk)
                    if self.linker:
                        ex = self.linker(ex, chunk)
                    self.sink.write(ex)
        return self.sink.result()

    def close(self) -> None:
        self.sink.close()

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
