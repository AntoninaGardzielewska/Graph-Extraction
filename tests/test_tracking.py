from types import SimpleNamespace
from unittest.mock import patch

from graph_extraction.tracking import ExperimentTracker, pipeline_tracking_params


def test_tracker_logs_run_params_and_metrics():
    with (
        patch("graph_extraction.tracking.mlflow.set_tracking_uri"),
        patch(
            "graph_extraction.tracking.mlflow.set_experiment",
            return_value=SimpleNamespace(experiment_id="experiment-id"),
        ),
        patch("graph_extraction.tracking.mlflow.start_run"),
        patch("graph_extraction.tracking.mlflow.active_run", return_value=object()),
        patch("graph_extraction.tracking.mlflow.log_params") as log_params,
        patch("graph_extraction.tracking.mlflow.log_metrics") as log_metrics,
        patch("graph_extraction.tracking.mlflow.end_run") as end_run,
    ):
        tracker = ExperimentTracker(
            {"tracking_uri": "sqlite:///:memory:", "experiment_name": "tests"}
        )
        with tracker.run("sample"):
            tracker.log_params({"provider": "ollama"})
            tracker.log_metrics({"graph_f1": 1})

    log_params.assert_called_once_with({"provider": "ollama"})
    log_metrics.assert_called_once_with({"graph_f1": 1.0})
    end_run.assert_called_once_with(status="FINISHED")


def test_disabled_tracker_does_not_initialize_mlflow():
    with patch("graph_extraction.tracking.mlflow.set_tracking_uri") as set_uri:
        tracker = ExperimentTracker({"enabled": False})
        with tracker.run("sample"):
            tracker.log_params({"model": "private"})
            tracker.log_metrics({"count": 1})
    set_uri.assert_not_called()


def test_pipeline_tracking_params_exclude_provider_secrets():
    params = pipeline_tracking_params(
        {
            "extractor": {
                "name": "llm",
                "llm": {
                    "name": "anthropic",
                    "model": "model-id",
                    "client_kwargs": {"api_key": "do-not-log"},
                },
                "max_tokens": 1024,
            }
        }
    )

    assert params == {
        "stage.extractor": "llm",
        "extractor.max_tokens": 1024,
        "llm.name": "anthropic",
        "llm.model": "model-id",
    }
