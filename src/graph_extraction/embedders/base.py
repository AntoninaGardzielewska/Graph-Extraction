from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class Embedder(ABC):
    """Turns texts into vectors.

    ``embed`` returns a float array of shape ``(len(texts), dim)`` whose rows
    are L2-normalised, so a dot product is the cosine similarity.
    """

    @abstractmethod
    def embed(self, texts: list[str]) -> "np.ndarray": ...
