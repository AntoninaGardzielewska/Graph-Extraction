from abc import ABC, abstractmethod
from typing import ClassVar

from ...core.types import Entity, Extraction, Mention


class Extractor(ABC):
    """Finds entities and relations in a chunk.

    When the pipeline has an entities stage, the extractor gets its
    ``mentions`` and only relates them; otherwise it is called with the text
    alone and finds the entities itself. Extractors that can't find entities
    set ``needs_mentions``; the pipeline then adds GLiNER by default.
    """

    needs_mentions: ClassVar[bool] = False

    @abstractmethod
    def __call__(self, text: str, mentions: list[Mention] | None = None) -> Extraction: ...


def mention_entities(mentions: list[Mention]) -> list[Entity]:
    """One entity per name (case ignored), typed by its most confident label
    overall; other spellings become aliases."""
    names: dict[str, list[Mention]] = {}
    for m in mentions:
        names.setdefault(m.text.strip().lower(), []).append(m)
    entities = []
    for group in names.values():
        scores: dict[str, float] = {}
        for m in group:
            scores[m.type] = scores.get(m.type, 0.0) + m.score
        spellings = list(dict.fromkeys(m.text.strip() for m in group))
        entities.append(Entity(name=spellings[0], type=max(scores, key=scores.get), aliases=spellings[1:]))
    return entities
