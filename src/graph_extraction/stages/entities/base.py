from abc import ABC, abstractmethod

from ...core.types import Mention


class EntityRecognizer(ABC):
    """Finds entity mentions in a chunk, for an extractor to relate.

    Returns ``None`` to leave entities to the extractor (the LLM extractor
    then finds them itself), otherwise the mentions with their character
    offsets in ``text`` and their type.
    """

    @abstractmethod
    def __call__(self, text: str) -> list[Mention] | None: ...
