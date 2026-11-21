from abc import ABC, abstractmethod


class Chunker(ABC):
    """Splits a document into pieces small enough for one extraction call."""

    @abstractmethod
    def __call__(self, text: str) -> list[str]: ...
