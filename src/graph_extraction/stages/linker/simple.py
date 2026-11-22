from ...core.registry import register
from ...core.types import Extraction
from .base import Linker


@register("linker", "none")
class NoLinker(Linker):
    """Pass extractions through unchanged."""

    def __call__(self, ex: Extraction, text: str) -> Extraction:
        return ex
