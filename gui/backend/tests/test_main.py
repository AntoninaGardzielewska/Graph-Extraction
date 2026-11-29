import asyncio
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from fastapi import HTTPException

from app import main


class ModelCatalogTests(unittest.TestCase):
    def test_config_exposes_models_and_default_from_catalog(self):
        response = main.config()

        self.assertEqual(response["default_model"], main.MODEL_CATALOG.default_model)
        self.assertEqual(
            {model["id"] for model in response["models"]},
            {model.id for model in main.MODEL_CATALOG.models},
        )
        self.assertIn(
            "ollama/qwen2.5:7b-instruct",
            {model["id"] for model in response["models"]},
        )

    def test_run_builds_selected_provider_with_catalog_options(self):
        model = main.MODELS_BY_ID["ollama/qwen2.5:7b-instruct"]
        extraction = main.Extraction(entities=[], relations=[])
        sink = SimpleNamespace(write=lambda _: {"nodes": [], "links": []})
        llm = object()
        tracker = Mock()
        tracker.run.return_value = nullcontext(tracker)
        with patch.object(main, "ExperimentTracker", return_value=tracker):
            with patch.object(
                main,
                "build",
                side_effect=[llm, lambda _: extraction, sink],
            ) as build:
                main._run(main.ExtractRequest(text="example"), model)

        build.assert_has_calls(
            [
                call(
                    "llm",
                    "ollama",
                    base_url="http://localhost:11434",
                    model="qwen2.5:7b-instruct",
                ),
                call("extractor", "llm", llm=llm),
                call("sink", "json"),
            ]
        )
        tracker.run.assert_called_once_with("gui-extraction")
        tracker.log_params.assert_called_once_with(
            {
                "model_id": model.id,
                "provider": model.provider,
                "model": model.model,
                "effort": None,
                "input_characters": 7,
            }
        )
        tracker.log_metrics.assert_called_once()
        self.assertNotIn("example", repr(tracker.mock_calls))

    def test_run_uses_ollama_base_url_environment_override(self):
        model = main.MODELS_BY_ID["ollama/qwen2.5:7b-instruct"]
        extraction = main.Extraction(entities=[], relations=[])
        sink = SimpleNamespace(write=lambda _: {"nodes": [], "links": []})
        llm = object()
        tracker = Mock()
        tracker.run.return_value = nullcontext(tracker)
        with patch.object(main, "ExperimentTracker", return_value=tracker):
            with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://ollama:11434"}):
                with patch.object(
                    main,
                    "build",
                    side_effect=[llm, lambda _: extraction, sink],
                ) as build:
                    main._run(main.ExtractRequest(text="example"), model)

        self.assertEqual(
            build.call_args_list[0],
            call(
                "llm",
                "ollama",
                base_url="http://ollama:11434",
                model="qwen2.5:7b-instruct",
            ),
        )

    def test_extract_rejects_effort_not_supported_by_selected_model(self):
        request = main.ExtractRequest(
            text="example",
            model="ollama/qwen2.5:7b-instruct",
            effort="low",
        )

        with self.assertRaises(HTTPException) as error:
            asyncio.run(main.extract(request))

        self.assertEqual(error.exception.status_code, 400)

    def test_extract_dispatches_selected_catalog_model(self):
        request = main.ExtractRequest(
            text="example",
            model="ollama/qwen2.5:7b-instruct",
        )
        with patch.object(main, "run_in_threadpool", new_callable=AsyncMock) as run:
            asyncio.run(main.extract(request))

        run.assert_awaited_once_with(
            main._run,
            request,
            main.MODELS_BY_ID["ollama/qwen2.5:7b-instruct"],
        )
