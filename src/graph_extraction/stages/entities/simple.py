from ...core.registry import register
from ...core.types import Mention
from .base import EntityRecognizer


@register("entities", "none")
class NoEntities(EntityRecognizer):
    """Let the extractor find the entities itself."""

    def __call__(self, text: str) -> list[Mention] | None:
        return None
