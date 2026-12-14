"""Knowledge-graph extraction pipelines: text -> chunker -> entities -> extractor -> linker -> sink."""

# Import built-in stages so they register themselves. Optional dependencies
# (networkx, sentence-transformers, numpy, pronto, gliner, glirel) are only imported when a
# stage is instantiated, so this is safe without the extras installed.
from .embedders import sentence_transformers as _st  # noqa: F401
from .llm_clients import anthropic as _anthropic  # noqa: F401
from .llm_clients import ollama as _ollama  # noqa: F401
from .ontologies import obo as _obo  # noqa: F401
from .stages.chunker import simple as _chunkers  # noqa: F401
from .stages.chunker import semantic as _semantic_chunker  # noqa: F401
from .stages.extractor import llm as _llm_extractor  # noqa: F401
from .stages.extractor import glirel as _glirel_extractor  # noqa: F401
from .stages.entities import gliner as _gliner_entities  # noqa: F401
from .stages.entities import simple as _entities  # noqa: F401
from .stages.linker import embedding as _embedding_linker  # noqa: F401
from .stages.linker import simple as _linkers  # noqa: F401
from .stages.profiler import llm as _llm_profiler  # noqa: F401
from .stages.profiler import simple as _profilers  # noqa: F401
from .stages.sink import jsonl as _jsonl  # noqa: F401
from .stages.sink import memory as _memory  # noqa: F401
from .stages.sink import networkx as _networkx  # noqa: F401

from .cli import main
from .core.config import load_config
from .core.pipeline import Pipeline
from .core.registry import (
    ConfigError,
    RegistryError,
    available,
    build,
    build_spec,
    register,
)
from .core.types import Entity, Extraction, Relation
from .embedders.base import Embedder
from .discovery import DiscoveryReport, discover
from .evaluation import EvaluationReport, MatchOptions, evaluate, score
from .ontologies.base import Concept, Ontology
from .stages.linker.base import Linker

__all__ = [
    "Concept",
    "ConfigError",
    "DiscoveryReport",
    "Embedder",
    "Entity",
    "EvaluationReport",
    "Extraction",
    "Linker",
    "MatchOptions",
    "Ontology",
    "Pipeline",
    "Relation",
    "RegistryError",
    "available",
    "build",
    "build_spec",
    "discover",
    "evaluate",
    "load_config",
    "main",
    "register",
    "score",
]
