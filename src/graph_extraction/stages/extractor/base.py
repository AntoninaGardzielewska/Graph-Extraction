from abc import ABC, abstractmethod
from ...core.types import Extraction


class Extractor(ABC):
    @abstractmethod
    def __call__(self, text: str) -> Extraction: ...
