from abc import ABC, abstractmethod

from ...core.types import Extraction


class Linker(ABC):
    """Maps extracted entities onto canonical entities.

    Called once per chunk with the extraction and the chunk text it came
    from (the context). Linkers may keep state across chunks and ``run()``
    calls. The returned extraction uses canonical names everywhere,
    including relation endpoints.
    """

    @abstractmethod
    def __call__(self, ex: Extraction, text: str) -> Extraction: ...
