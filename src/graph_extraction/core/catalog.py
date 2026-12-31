"""Describe the registered blocks (stage implementations) and their options,
for tools that build pipeline configs, such as the GUI's pipeline editor.

Everything is read from the code: the constructor signature gives each
option's type and default, the ``Args:`` section of the class docstring its
description. A block may declare what it needs to run::

    class SemanticChunker(Chunker):
        requires = ("numpy",)        # modules that must be importable
        extra = "embeddings"         # the package extra that installs them
"""

import importlib.util
import inspect
import re
import types
import typing
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel

from .registry import REGISTER

# Stages in pipeline order, with what the GUI should call them.
STAGE_INFO = {
    "profiler": "Reads each source once for its study parameters (design, sample size...)",
    "chunker": "Splits the text into pieces for the extractor",
    "entities": "Finds the entity mentions first, so the extractor only relates them",
    "extractor": "Finds entities and relations in each piece",
    "linker": "Decides which mentions are the same entity",
    "sink": "Collects the graph",
    "llm": "Language model used by an extractor",
    "embedder": "Turns text into vectors, for linkers and chunkers",
    "ontology": "Concepts a linker can map mentions to",
}

Kind = Literal["bool", "int", "float", "str", "choice", "list", "block", "blocks", "other"]


class Param(BaseModel):
    name: str
    kind: Kind
    required: bool = False
    default: Any = None
    nullable: bool = False  # None is allowed
    choices: list[Any] | None = None  # for kind "choice"
    stage: str | None = None  # for kind "block" / "blocks": the stage of the nested block
    description: str = ""


class Block(BaseModel):
    stage: str
    name: str
    summary: str  # first paragraph of the docstring
    params: list[Param]
    requires: list[str] = []
    extra: str | None = None
    available: bool = True  # every module in ``requires`` is importable


# Base classes of nested blocks, by stage.
_NESTED = {"LLMClient": "llm", "Embedder": "embedder", "Ontology": "ontology"}


def _args_section(doc: str | None) -> dict[str, str]:
    """``name: description`` entries of a Google-style ``Args:`` section."""
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    out: dict[str, str] = {}
    current = None
    inside = False
    for line in lines:
        if line.strip() == "Args:":
            inside = True
            continue
        if not inside:
            continue
        if line and not line.startswith(" "):  # the next section
            break
        if m := re.match(r"^ {4}(\w+)(?: \(.*?\))?:\s*(.*)$", line):
            current = m.group(1)
            out[current] = m.group(2).strip()
        elif current and line.strip():
            out[current] += " " + line.strip()
    return {k: re.sub(r"``(.*?)``", r"\1", v) for k, v in out.items()}


def _summary(doc: str | None) -> str:
    if not doc:
        return ""
    first = inspect.cleandoc(doc).split("\n\n")[0]
    return re.sub(r"``(.*?)``", r"\1", " ".join(first.split()))


def _kind(annotation: Any) -> tuple[str, bool, list | None, str | None]:
    """(kind, nullable, choices, nested stage) for a parameter annotation."""
    if annotation is inspect.Parameter.empty:
        return "other", False, None, None
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        nullable = type(None) in args
        rest = [a for a in args if a is not type(None)]
        names = {getattr(a, "__name__", "") for a in rest}
        for base, stage in _NESTED.items():
            if base in names:
                return "block", nullable, None, stage
        if len(rest) == 1:
            kind, _, choices, stage = _kind(rest[0])
            return kind, nullable, choices, stage
        if str in rest:  # str | Path
            return "str", nullable, None, None
        return "other", nullable, None, None
    if origin is Literal:
        return "choice", False, list(args), None
    if origin in (list, Sequence, typing.Sequence) or annotation in (list, Sequence):
        inner = args[0] if args else Any
        kind, _, _, stage = _kind(inner)
        if kind == "block":
            return "blocks", False, None, stage
        return ("list", False, None, None) if inner in (str, Any) else ("other", False, None, None)
    if annotation in (bool, int, float, str):
        return annotation.__name__, False, None, None
    return "other", False, None, None


def _json_default(value: Any) -> Any:
    if value is inspect.Parameter.empty:
        return None
    if isinstance(value, tuple):
        return list(value)
    if value is None or isinstance(value, (bool, int, float, str, list, dict)):
        return value
    return str(value)


def describe(stage: str, name: str) -> Block:
    cls = REGISTER[stage][name]
    docs = _args_section(cls.__doc__)
    hints = typing.get_type_hints(cls.__init__) if cls.__init__ is not object.__init__ else {}
    params = []
    for p in inspect.signature(cls).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        kind, nullable, choices, nested = _kind(hints.get(p.name, p.annotation))
        params.append(
            Param(
                name=p.name,
                kind=kind,
                required=p.default is inspect.Parameter.empty,
                default=_json_default(p.default),
                nullable=nullable or p.default is None,
                choices=choices,
                stage=nested,
                description=docs.get(p.name, ""),
            )
        )
    requires = list(getattr(cls, "requires", ()))
    return Block(
        stage=stage,
        name=name,
        summary=_summary(cls.__doc__),
        params=params,
        requires=requires,
        extra=getattr(cls, "extra", None),
        available=all(importlib.util.find_spec(m) is not None for m in requires),
    )


def catalog(stages: Sequence[str] | None = None) -> list[Block]:
    """Every registered block of ``stages`` (default: all), in stage order."""
    order = list(STAGE_INFO) + sorted(set(REGISTER) - set(STAGE_INFO))
    wanted = [s for s in order if s in REGISTER and (stages is None or s in stages)]
    return [describe(s, n) for s in wanted for n in sorted(REGISTER[s])]


def _bind_check(stage: str, spec: Mapping[str, Any], path: str, errors: list[tuple[str, str]]) -> None:
    name = spec.get("name")
    if name not in REGISTER.get(stage, {}):
        errors.append((path, f"Unknown {stage} {name!r}"))
        return
    block = describe(stage, name)
    if not block.available:
        errors.append((path, f"{stage} {name!r} needs the {block.extra or ', '.join(block.requires)} extra"))
    known = {p.name: p for p in block.params}
    for key, value in spec.items():
        if key == "name":
            continue
        param = known.get(key)
        if param is None:
            errors.append((f"{path}.{key}", f"{stage} {name!r} has no option {key!r}"))
        elif param.kind == "block" and isinstance(value, Mapping):
            _bind_check(param.stage, {"name": None, **value}, f"{path}.{key}", errors)
        elif param.kind == "block" and isinstance(value, str):
            _bind_check(param.stage, {"name": value}, f"{path}.{key}", errors)
    for p in block.params:
        if p.required and p.name not in spec:
            errors.append((f"{path}.{p.name}", f"{stage} {name!r} needs {p.name!r}"))


def _needs_mentions(config: Mapping[str, Any]) -> list[tuple[str, str]]:
    """An extractor that only relates entities (glirel) with ``entities: none``."""
    name = lambda spec: spec.get("name") if isinstance(spec, Mapping) else spec  # noqa: E731
    extractor, entities = name(config.get("extractor")), name(config.get("entities"))
    cls = REGISTER.get("extractor", {}).get(extractor)
    if cls is not None and getattr(cls, "needs_mentions", False) and entities == "none":
        return [("entities", f"extractor {extractor!r} needs an entity finder, e.g. gliner")]
    return []


def check(config: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Problems with the stage specs of a pipeline config, as (path, message),
    without building anything (no models are loaded)."""
    errors: list[tuple[str, str]] = []
    for stage in ("profiler", "chunker", "entities", "extractor", "linker", "sink"):
        spec = config.get(stage)
        if spec is None:
            continue
        spec = {"name": spec} if isinstance(spec, str) else dict(spec)
        _bind_check(stage, spec, stage, errors)
    errors += _needs_mentions(config)
    for i, spec in enumerate(config.get("ontologies") or []):
        spec = {"name": spec} if isinstance(spec, str) else dict(spec)
        _bind_check("ontology", spec, f"ontologies[{i}]", errors)
    if config.get("ontologies"):
        linker = config.get("linker")
        name = linker if isinstance(linker, str) else (linker or {}).get("name", "embedding")
        if name == "none":
            errors.append(("linker", "Ontologies need a linker that supports them, e.g. embedding"))
    if "extractor" not in config:
        errors.append(("extractor", "A pipeline needs an extractor"))
    return errors
