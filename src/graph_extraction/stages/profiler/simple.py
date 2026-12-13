from ...core.registry import register
from ...core.sources import Source
from .base import Profiler


@register("profiler", "none")
class NoProfiler(Profiler):
    """Don't read study parameters: every source weighs the same (score 1)."""

    def __call__(self, name: str, text: str) -> Source:
        return Source(name=name, breakdown=["not profiled: 1"])
