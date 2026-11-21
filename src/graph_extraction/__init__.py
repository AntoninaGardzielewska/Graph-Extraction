"""Knowledge-graph extraction pipelines: text -> chunker -> extractor -> sink."""

# Import built-in stages so they register themselves. Optional dependencies
# (anthropic, networkx) are only imported when a stage is instantiated, so
# this is safe without the extras installed.
from .llm_clients import anthropic as _anthropic  # noqa: F401
from .stages.chunker import simple as _chunkers  # noqa: F401
from .stages.extractor import llm as _llm_extractor  # noqa: F401
from .stages.sink import jsonl as _jsonl  # noqa: F401
from .stages.sink import networkx as _networkx  # noqa: F401

from .cli import main
from .core.config import load_config
from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError, available, build, build_spec, register
from .core.types import Entity, Extraction, Relation

__all__ = [
    "ConfigError",
    "Entity",
    "Extraction",
    "Pipeline",
    "Relation",
    "RegistryError",
    "available",
    "build",
    "build_spec",
    "load_config",
    "main",
    "register",
]
