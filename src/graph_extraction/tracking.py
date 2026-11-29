"""MLflow tracking shared by the CLI, optimizer, and GUI."""

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

import mlflow

_logger = logging.getLogger(__name__)
_FALSE_VALUES = {"0", "false", "no", "off"}
_STAGE_PARAMS = {
    "chunker": ("max_chars",),
    "extractor": ("max_tokens", "entity_types", "relation_types"),
    "linker": (
        "threshold",
        "name_weight",
        "same_type",
        "context_window",
        "max_context_chars",
    ),
    "sink": (),
}


def pipeline_tracking_params(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return safe stage identifiers and selected settings, excluding secrets."""
    params: dict[str, Any] = {}
    for stage, fields in _STAGE_PARAMS.items():
        spec = config.get(stage)
        if isinstance(spec, str):
            params[f"stage.{stage}"] = spec
            continue
        if not isinstance(spec, Mapping):
            continue
        if spec.get("name") is not None:
            params[f"stage.{stage}"] = spec["name"]
        for field in fields:
            if field in spec:
                params[f"{stage}.{field}"] = spec[field]

    extractor = config.get("extractor")
    llm = extractor.get("llm") if isinstance(extractor, Mapping) else None
    if llm is None and extractor is not None:
        params["llm.provider"] = "anthropic"
    if isinstance(llm, str):
        params["llm.provider"] = llm
    elif isinstance(llm, Mapping):
        for field in ("name", "model", "effort"):
            if llm.get(field) is not None:
                params[f"llm.{field}"] = llm[field]

    linker = config.get("linker")
    embedder = linker.get("embedder") if isinstance(linker, Mapping) else None
    if isinstance(embedder, str):
        params["embedder.provider"] = embedder
    elif isinstance(embedder, Mapping):
        for field in ("name", "model"):
            if embedder.get(field) is not None:
                params[f"embedder.{field}"] = embedder[field]
    return params


class ExperimentTracker:
    """Track run metadata and metrics without logging source text or graphs."""

    def __init__(self, config: Mapping[str, Any] | None = None):
        config = dict(config or {})
        unknown = set(config) - {"enabled", "tracking_uri", "experiment_name"}
        if unknown:
            raise ValueError(f"Unknown tracking settings: {sorted(unknown)}")
        enabled = config.get("enabled", os.environ.get("MLFLOW_ENABLED", "true"))
        self.enabled = (
            enabled.strip().lower() not in _FALSE_VALUES
            if isinstance(enabled, str)
            else bool(enabled)
        )
        self.experiment_name = str(
            config.get("experiment_name")
            or os.environ.get("MLFLOW_EXPERIMENT_NAME")
            or "graph-extraction"
        )
        if not self.enabled:
            self.experiment_id = None
            return

        tracking_uri = str(
            config.get("tracking_uri")
            or os.environ.get("MLFLOW_TRACKING_URI")
            or "sqlite:///artifacts/mlflow.db"
        )
        self._prepare_sqlite_path(tracking_uri)
        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.set_experiment(self.experiment_name)
        self.experiment_id = experiment.experiment_id
        _logger.info(
            "Tracking runs in MLflow experiment %r (id=%s)",
            self.experiment_name,
            self.experiment_id,
        )

    @staticmethod
    def _prepare_sqlite_path(tracking_uri: str) -> None:
        if not tracking_uri.startswith("sqlite:///"):
            return
        database = tracking_uri[len("sqlite:///") :].split("?", 1)[0]
        if database and database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def run(self, run_name: str) -> Iterator["ExperimentTracker"]:
        """Create an MLflow run and mark it failed if the operation raises."""
        if not self.enabled:
            yield self
            return

        mlflow.start_run(run_name=run_name, experiment_id=self.experiment_id)
        try:
            yield self
        except BaseException:
            mlflow.end_run(status="FAILED")
            raise
        else:
            mlflow.end_run(status="FINISHED")

    def log_params(self, params: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        self._require_active_run()
        mlflow.log_params(
            {
                str(key)[:250]: str(value)[:500]
                for key, value in params.items()
                if value is not None
            }
        )

    def log_metrics(self, metrics: Mapping[str, int | float]) -> None:
        if not self.enabled:
            return
        self._require_active_run()
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})

    def log_tags(self, tags: Mapping[str, str]) -> None:
        if not self.enabled:
            return
        self._require_active_run()
        mlflow.set_tags({str(key): str(value) for key, value in tags.items()})

    @staticmethod
    def _require_active_run() -> None:
        if mlflow.active_run() is None:
            raise RuntimeError("No active MLflow run; use `with tracker.run(...)`.")
