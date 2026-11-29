"""Name -> class registry for pipeline stages.

Stages register themselves with ``@register(stage, name)``. Built-in stages are
imported by ``graph_extraction/__init__.py``, so they are always available;
third-party stages just need to be imported before ``build`` is called.
"""

import inspect
from typing import Any, Mapping

REGISTER: dict[str, dict[str, type]] = {}

# A stage spec is either a bare name ("llm") or a mapping with a "name" key
# plus constructor parameters ({"name": "llm", "entity_types": [...]}).
Spec = str | Mapping[str, Any]


class RegistryError(LookupError):
    pass


class ConfigError(ValueError):
    pass


def register(stage: str, name: str):
    def deco(cls):
        REGISTER.setdefault(stage, {})[name] = cls
        return cls

    return deco


def available(stage: str) -> list[str]:
    return sorted(REGISTER.get(stage, {}))


def get(stage: str, name: str) -> type:
    if stage not in REGISTER:
        raise RegistryError(
            f"Unknown stage {stage!r}. Known stages: {sorted(REGISTER) or 'none'}"
        )
    try:
        return REGISTER[stage][name]
    except KeyError:
        raise RegistryError(
            f"Unknown {stage} {name!r}. Available: {available(stage) or 'none'}"
        ) from None


def build(stage: str, name: str, **params):
    cls = get(stage, name)
    try:
        inspect.signature(cls).bind(**params)
    except TypeError as e:
        raise ConfigError(f"Invalid parameters for {stage} {name!r}: {e}") from None
    return cls(**params)


def build_spec(stage: str, spec: Spec | None, default: str | None = None):
    """Build a stage from a config spec (bare name or mapping with ``name``)."""
    if spec is None:
        if default is None:
            raise ConfigError(f"Missing required stage {stage!r}")
        spec = default
    if isinstance(spec, str):
        return build(stage, spec)
    if isinstance(spec, Mapping):
        params = dict(spec)
        name = params.pop("name", default)
        if not name:
            raise ConfigError(f"{stage} config needs a 'name' key, got {dict(spec)!r}")
        return build(stage, name, **params)
    raise ConfigError(
        f"{stage} must be a name or a mapping with 'name', got {type(spec).__name__}"
    )
