"""Optuna search over graph-extraction pipeline configuration."""

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Any, Literal, Mapping

import optuna
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .core.config import STAGES, load_config
from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError
from .core.types import Extraction
from .evaluation import METRICS, BenchmarkExample, MatchOptions, graph_metrics, load_benchmark
from .stages.linker.embedding import EmbeddingLinker
from .stages.linker.index import InMemoryIndex
from .stages.sink.memory import MemorySink
from .tracking import ExperimentTracker, pipeline_tracking_params

_logger = logging.getLogger(__name__)


class OptimizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_trials: int = Field(default=20, gt=0)
    objective: str = "graph_f1"
    direction: Literal["maximize", "minimize"] = "maximize"
    sampler: Literal["tpe", "random"] = "tpe"
    seed: int = 42
    study_name: str = Field(default="graph-extraction", min_length=1)
    storage: str | None = None
    dataset: str | None = None
    output_config: str = "best_config.yaml"
    search_space: dict[str, dict[str, Any]] = Field(default_factory=dict)


# Config sections every trial (and the saved best config) keeps: the stages,
# the ontologies they link to, and the evaluation match options.
TRIAL_SECTIONS = (*STAGES, "ontologies", "evaluation")


def match_options(config: Mapping[str, Any]) -> MatchOptions:
    """Match options from the config's ``evaluation`` section, so the
    optimizer scores exactly like ``graph-extraction eval``."""
    section = config.get("evaluation") or {}
    try:
        return MatchOptions(**{k: v for k, v in section.items() if k in MatchOptions.model_fields})
    except ValueError as e:
        raise ConfigError(f"Invalid evaluation config: {e}") from None


def _validate_search_space(search_space: Mapping[str, Mapping[str, Any]]) -> None:
    for path, spec in search_space.items():
        if not isinstance(path, str) or not path:
            raise ValueError("Search-space keys must be non-empty dotted paths")
        parts = path.split(".")
        if len(parts) < 2 or parts[0] not in STAGES:
            raise ValueError(
                f"Search path {path!r} must be a dotted path into one of {list(STAGES)}"
            )
        if parts[0] == "sink":
            raise ValueError("The output sink cannot be part of the search space")
        if not isinstance(spec, Mapping):
            raise ValueError(f"Search-space entry {path!r} must be a mapping")
        kind = spec.get("type")
        if kind in {"int", "float"}:
            if "low" not in spec or "high" not in spec:
                raise ValueError(
                    f"{kind} search-space entry {path!r} needs low and high"
                )
        elif kind == "categorical":
            if not isinstance(spec.get("choices"), list) or not spec["choices"]:
                raise ValueError(
                    f"Categorical search-space entry {path!r} needs non-empty choices"
                )
            if any(
                not isinstance(choice, (str, int, float, bool, type(None)))
                for choice in spec["choices"]
            ):
                raise ValueError(
                    f"Categorical choices for {path!r} must be scalar values"
                )
        else:
            raise ValueError(
                f"Unsupported search-space type {kind!r} for {path!r}; "
                "use int, float, or categorical"
            )


def _suggest_params(
    trial: optuna.Trial, search_space: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    params = {}
    for path, spec in search_space.items():
        kind = spec["type"]
        if kind == "int":
            params[path] = trial.suggest_int(
                path, spec["low"], spec["high"], step=spec.get("step", 1)
            )
        elif kind == "float":
            params[path] = trial.suggest_float(
                path, spec["low"], spec["high"], log=spec.get("log", False)
            )
        else:
            params[path] = trial.suggest_categorical(path, spec["choices"])
    return params


def apply_search_params(config: dict[str, Any], params: Mapping[str, Any]) -> None:
    """Apply dotted stage paths, expanding shorthand stage specs as needed."""
    for path, value in params.items():
        parts = path.split(".")
        if (
            len(parts) < 2
            or parts[0] not in STAGES
            or parts[0] == "sink"
            or any(not part for part in parts)
        ):
            raise ValueError(f"Invalid stage search path {path!r}")

        current: dict[str, Any] = config
        for index, key in enumerate(parts[:-1]):
            child = current.get(key)
            if index == 0 and isinstance(child, str):
                child = {"name": child}
                current[key] = child
            elif isinstance(child, str) and key in {"llm", "embedder"}:
                child = {"name": child}
                current[key] = child
            elif child is None and key in {"llm", "embedder"}:
                default_name = "anthropic" if key == "llm" else "sentence_transformers"
                child = {"name": default_name}
                current[key] = child
            elif not isinstance(child, dict):
                raise ValueError(f"Cannot apply search path {path!r} through {key!r}")
            current = child
        current[parts[-1]] = value


def evaluate_pipeline(
    config: Mapping[str, Any], benchmark: list[BenchmarkExample]
) -> tuple[dict[str, float], list[Extraction]]:
    """Run each record with isolated linker state and score it like ``eval``.

    One pipeline is built for all records (so models and ontology indexes
    load once); the linker's seen-entities index and the sink are reset per
    record. Predictions keep their aliases, so linked mentions still match.
    """
    pipeline_config = copy.deepcopy(dict(config))
    pipeline_config["sink"] = "memory"
    predictions = []
    with Pipeline.from_config(pipeline_config) as pipeline:
        for example in benchmark:
            if isinstance(pipeline.linker, EmbeddingLinker):
                pipeline.linker.index = InMemoryIndex()
            pipeline.sink = MemorySink()
            predictions.append(pipeline.run(example.text))
    return graph_metrics(predictions, benchmark, match_options(config)), predictions


def create_study(config: OptimizationConfig) -> optuna.Study:
    if config.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(seed=config.seed)
    else:
        sampler = optuna.samplers.RandomSampler(seed=config.seed)

    if config.storage and config.storage.startswith("sqlite:///"):
        database = config.storage[len("sqlite:///") :].split("?", 1)[0]
        if database and database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)

    return optuna.create_study(
        study_name=config.study_name,
        direction=config.direction,
        sampler=sampler,
        storage=config.storage,
        load_if_exists=config.storage is not None,
    )


def optimize(
    config: dict[str, Any],
    benchmark: list[BenchmarkExample],
    tracking_config: Mapping[str, Any] | None = None,
) -> tuple[optuna.Study, dict[str, Any], dict[str, float]]:
    if "optimization" not in config:
        raise ValueError("Config must include an 'optimization' section")
    optimization_config = OptimizationConfig.model_validate(
        config.get("optimization", {})
    )
    _validate_search_space(optimization_config.search_space)
    if not optimization_config.search_space:
        raise ValueError(
            "Optimization search_space must contain at least one parameter"
        )
    if optimization_config.objective not in METRICS:
        raise ValueError(
            f"Unknown objective {optimization_config.objective!r}; "
            f"choose one of {sorted(METRICS)}"
        )

    stage_config = {key: copy.deepcopy(config[key]) for key in TRIAL_SECTIONS if key in config}
    match_options(stage_config)  # fail before the first trial, not during it
    tracker = ExperimentTracker(tracking_config)
    study = create_study(optimization_config)
    best_config: dict[str, Any] = {}
    best_metrics: dict[str, float] = {}

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, optimization_config.search_space)
        trial_config = copy.deepcopy(stage_config)
        apply_search_params(trial_config, params)
        with tracker.run(f"{optimization_config.study_name}-trial-{trial.number}"):
            tracker.log_tags(
                {
                    "stage": "optuna_trial",
                    "optuna_trial": str(trial.number),
                    "optuna_study": optimization_config.study_name,
                }
            )
            tracker.log_params(
                {
                    **pipeline_tracking_params(trial_config),
                    "objective": optimization_config.objective,
                    "sampler": optimization_config.sampler,
                    **params,
                }
            )
            metrics, _ = evaluate_pipeline(trial_config, benchmark)
            trial.set_user_attr("metrics", metrics)
            tracker.log_metrics(metrics)
        _logger.info("Trial %d metrics: %s", trial.number, metrics)
        return metrics[optimization_config.objective]

    study.optimize(objective, n_trials=optimization_config.n_trials)
    best_params = dict(study.best_trial.params)
    best_config = copy.deepcopy(stage_config)
    apply_search_params(best_config, best_params)
    if tracking_config:
        best_config["tracking"] = copy.deepcopy(dict(tracking_config))
    best_metrics = dict(study.best_trial.user_attrs["metrics"])

    with tracker.run(f"{optimization_config.study_name}-best"):
        tracker.log_tags({"stage": "best_configuration"})
        tracker.log_params(
            {
                **pipeline_tracking_params(best_config),
                "objective": optimization_config.objective,
                "best_value": study.best_value,
                **{f"best.{key}": value for key, value in best_params.items()},
            }
        )
        tracker.log_metrics(best_metrics)
    return study, best_config, best_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="graph-extraction-optimize",
        description="Optimize a graph-extraction experiment defined in YAML.",
    )
    parser.add_argument("config", help="Experiment YAML with optimization settings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        config_path = Path(args.config).resolve()
        config = load_config(config_path)
        optimization = dict(config.get("optimization", {}))
        optimization.setdefault("study_name", config_path.stem)
        config["optimization"] = optimization
        optimization_config = OptimizationConfig.model_validate(optimization)
        if not optimization_config.dataset:
            raise ValueError("Set optimization.dataset to a benchmark YAML path")
        base_dir = config_path.parent
        benchmark_path = Path(optimization_config.dataset)
        if not benchmark_path.is_absolute():
            benchmark_path = base_dir / benchmark_path
        benchmark_path = benchmark_path.resolve()
        output = Path(optimization_config.output_config)
        if not output.is_absolute():
            output = base_dir / output
        output = output.resolve()
        if output in {config_path, benchmark_path}:
            raise ValueError(
                "optimization.output_config must not overwrite an input file"
            )
        benchmark = load_benchmark(benchmark_path)
        study, best_config, metrics = optimize(
            config, benchmark, config.get("tracking")
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            yaml.safe_dump(best_config, sort_keys=False), encoding="utf-8"
        )
    except (ConfigError, ImportError, OSError, RegistryError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(
        yaml.safe_dump(
            {
                "study": study.study_name,
                "best_value": study.best_value,
                "best_params": study.best_params,
                "metrics": metrics,
                "best_config": str(output),
            },
            sort_keys=False,
        )
    )
    return 0
