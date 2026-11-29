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

STAGES = ("chunker", "extractor", "linker", "sink")
# Non-stage keys: shared settings that configure several stages.
KEYS = (*STAGES, "ontologies")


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
    unknown = set(config) - set(KEYS)
    if unknown:
        raise ConfigError(f"Unknown config keys {sorted(unknown)}; expected {list(KEYS)}")
    ontologies = config.get("ontologies")
    if ontologies is not None and not isinstance(ontologies, list):
        raise ConfigError("ontologies must be a list of ontology specs")
    return config
