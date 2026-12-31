from abc import ABC, abstractmethod

from ...core.sources import Source


class Profiler(ABC):
    """Reads a whole source once and returns it with its study parameters
    (design, sample size, blinding...) and the score they give it."""

    @abstractmethod
    def __call__(self, name: str, text: str) -> Source: ...
