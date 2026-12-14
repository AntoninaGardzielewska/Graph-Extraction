"""The pipeline editor: which blocks the GUI offers, and turning a pipeline
built in the browser into a config the package can run.

The browser sends a pipeline config in the same shape as the YAML configs
(``{"chunker": {...}, "extractor": {...}, "linker": {...}, "ontologies":
[...]}``). Before it runs, it is checked against the catalog. Options that
only make sense on the server (file locations, client objects, the Ollama
address) can't be set from the browser; the server fills them in.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from graph_extraction.core.catalog import STAGE_INFO, Block, catalog, check

# Stages the editor shows. The sink is fixed: the GUI draws the graph itself.
PIPELINE_STAGES = ("profiler", "chunker", "entities", "extractor", "linker")
NESTED_STAGES = ("llm", "embedder", "ontology")
TOP_LEVEL = {*PIPELINE_STAGES, "ontologies"}

# Options the browser may not set: objects, server paths and addresses.
SERVER_ONLY = {"client", "client_kwargs", "model_kwargs", "index", "cache_dir", "base_url"}

IDEAS = json.loads(Path(__file__).with_name("ideas.json").read_text(encoding="utf-8"))


class GuiBlock(Block):
    ontologies: bool = False  # takes the top-level ontologies list


def gui_catalog() -> list[GuiBlock]:
    out = []
    for block in catalog((*PIPELINE_STAGES, *NESTED_STAGES)):
        params = [p for p in block.params if p.name not in SERVER_ONLY and p.kind != "other" and p.name != "ontologies"]
        out.append(
            GuiBlock(
                **block.model_dump(exclude={"params"}),
                params=params,
                ontologies=any(p.name == "ontologies" for p in block.params),
            )
        )
    return out


def default_pipeline(provider: str, model: str) -> dict[str, Any]:
    return {
        # Uses the extractor's language model unless it gets its own.
        "profiler": {"name": "llm"},
        "chunker": {"name": "paragraphs"},
        # GLiNER here makes the extractor only relate the entities it finds.
        "entities": {"name": "none"},
        "extractor": {"name": "llm", "llm": {"name": provider, "model": model}},
        "linker": {"name": "none"},
    }


def stages() -> list[dict[str, str]]:
    return [{"stage": s, "description": STAGE_INFO[s]} for s in (*PIPELINE_STAGES, *NESTED_STAGES)]


def _specs(config: Mapping[str, Any]):
    """(path, stage, spec) for every block spec in a config, nested included."""
    def walk(path: str, stage: str, spec):
        if isinstance(spec, str):
            spec = {"name": spec}
        if not isinstance(spec, Mapping):
            return
        yield path, stage, spec
        for nested_stage, key in (("llm", "llm"), ("embedder", "embedder")):
            if key in spec:
                yield from walk(f"{path}.{key}", nested_stage, spec[key])

    for stage in PIPELINE_STAGES:
        if stage in config:
            yield from walk(stage, stage, config[stage])
    for i, spec in enumerate(config.get("ontologies") or []):
        yield from walk(f"ontologies[{i}]", "ontology", spec)


def problems(config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Everything wrong with a pipeline from the browser, as {path, message}."""
    errors = [(k, f"Not a pipeline setting: {k!r}") for k in config if k not in TOP_LEVEL]
    for path, _, spec in _specs(config):
        errors += [(f"{path}.{k}", f"{k!r} is set by the server, not the pipeline editor") for k in spec if k in SERVER_ONLY]
    errors += check(config)
    return [{"path": p, "message": m} for p, m in errors]


def to_yaml(config: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True)


def expand(config: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy with every bare block name ("anthropic") written as a
    spec ({"name": "anthropic"}), nested blocks included."""
    config = json.loads(json.dumps(dict(config)))  # deep copy, JSON-safe

    def spec(value):
        value = {"name": value} if isinstance(value, str) else value
        if isinstance(value, dict):
            for key in ("llm", "embedder"):
                if key in value:
                    value[key] = spec(value[key])
        return value

    for stage in PIPELINE_STAGES:
        if stage in config:
            config[stage] = spec(config[stage])
    if config.get("ontologies"):
        config["ontologies"] = [spec(o) for o in config["ontologies"]]
    return config


def runnable(config: Mapping[str, Any], provider_options: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``config`` expanded, with server-only values filled in: the model
    catalogue's options per LLM provider (e.g. Ollama's base_url), and
    OLLAMA_BASE_URL over that."""
    config = expand(config)
    for _, stage, spec in _specs(config):
        if stage == "llm":
            for key, value in provider_options.get(spec.get("name"), {}).items():
                spec.setdefault(key, value)
            if spec.get("name") == "ollama" and os.environ.get("OLLAMA_BASE_URL"):
                spec["base_url"] = os.environ["OLLAMA_BASE_URL"]
    return config
