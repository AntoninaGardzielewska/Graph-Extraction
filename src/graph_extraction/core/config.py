"""Load pipeline configs from YAML files or plain dicts.

Example::

    chunker:
      name: paragraphs
      max_chars: 4000
    extractor:
      name: llm
      llm:
        name: anthropic
        model: claude-haiku-5-5
      entity_types: [PERSON, ORGANIZATION, PLACE]
    linker:
      name: embedding
      threshold: 0.85
    sink:
      name: networkx
      path: graph.graphml

Every stage can be shortened to just its name (``sink: networkx``).

An optional ``evaluation`` section configures ``graph-extraction eval``; the
pipeline itself ignores it.

An optional top-level ``ontologies`` list turns on ontology linking: the
linker (``embedding`` unless set) maps mentions to concept IDs, and the
extractor's ``entity_types`` default to the ontologies' types::

    ontologies:
      - {name: obo, path: data/mondo.obo, type: DISEASE, prefix: MONDO}
"""

from pathlib import Path
from typing import Any

import yaml

from .registry import ConfigError

STAGES = ("profiler", "chunker", "entities", "extractor", "linker", "sink")
# Optional settings sections, read by the runners rather than the pipeline.
# "evaluation" is validated by the evaluation runner itself.
PIPELINE_OPTIONS = ("tracking", "optimization")
# "ontologies" is a list of ontology specs shared by several stages.
# "expand_abbreviations" (default true) is read by the pipeline.
SECTIONS = (*STAGES, "ontologies", "expand_abbreviations", "evaluation", "discovery", *PIPELINE_OPTIONS)


def load_config(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Return a validated config dict from a YAML path or an existing dict."""
    if isinstance(source, dict):
        config = source
    else:
        path = Path(source)
        try:
            config = yaml.safe_load(path.read_text())
        except OSError as e:
            raise ConfigError(f"Cannot read config {path}: {e}") from e
        except yaml.YAMLError as e:
            raise ConfigError(f"Invalid YAML in {path}: {e}") from e
    if not isinstance(config, dict):
        raise ConfigError("Config must be a mapping of stage name -> spec")
    unknown = set(config) - set(SECTIONS)
    if unknown:
        raise ConfigError(
            f"Unknown config keys {sorted(unknown)}; expected stages "
            f"{list(STAGES)} and optional settings {list(SECTIONS[len(STAGES):])}"
        )
    for key in PIPELINE_OPTIONS:
        if key in config and not isinstance(config[key], dict):
            raise ConfigError(f"Config section {key!r} must be a mapping")
    ontologies = config.get("ontologies")
    if ontologies is not None and not isinstance(ontologies, list):
        raise ConfigError("ontologies must be a list of ontology specs")
    return config
