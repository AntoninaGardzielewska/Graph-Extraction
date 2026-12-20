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


class DiscoverTests(unittest.TestCase):
    MODEL = "ollama/qwen2.5:7b-instruct"

    def request(self, **kw):
        sources = kw.pop("sources", [{"name": "A", "text": "a"}, {"name": "B", "text": "b"}])
        return main.DiscoverRequest(sources=sources, model=self.MODEL, **kw)

    def test_request_needs_two_unique_sources(self):
        with self.assertRaises(ValueError):
            self.request(sources=[{"name": "A", "text": "a"}])
        with self.assertRaises(ValueError):
            self.request(sources=[{"name": "A", "text": "a"}, {"name": " A ", "text": "b"}])
        with self.assertRaises(ValueError):
            self.request(max_hops=5)

    def test_discover_builds_pipeline_and_converts_graph(self):
        from graph_extraction.core.types import Entity, Relation
        from graph_extraction.discovery import DiscoveryConfig, DiscoveryReport, SourceGraph, analyze_graph, find_paths

        graph = SourceGraph()
        graph.add("A", "Fish oil reduces viscosity.", main.Extraction(
            entities=[Entity(name="fish oil", type="CHEMICAL"), Entity(name="viscosity", type="PHENOTYPE")],
            relations=[Relation(subject="fish oil", predicate="REDUCES", object="viscosity")]))
        graph.add("B", "Viscosity worsens Raynaud's.", main.Extraction(
            entities=[Entity(name="Viscosity", type="PHENOTYPE"), Entity(name="Raynaud's", type="DISEASE")],
            relations=[Relation(subject="Viscosity", predicate="WORSENS", object="Raynaud's")]))
        report = DiscoveryReport(
            settings=DiscoveryConfig(), graph=graph, paths=find_paths(graph), insights=analyze_graph(graph)
        )
        tracker = Mock()
        tracker.run.return_value = nullcontext(tracker)

        with patch.object(main, "ExperimentTracker", return_value=tracker):
            with patch.object(main, "discover", return_value=report) as discover:
                config = main._model_pipeline(main.MODELS_BY_ID[self.MODEL], None)
                response = main._discover(self.request(max_hops=3, undirected=True), config)

        config, sources = discover.call_args.args
        self.assertEqual(config["extractor"]["llm"]["name"], "ollama")
        self.assertEqual(config["extractor"]["llm"]["model"], "qwen2.5:7b-instruct")
        self.assertEqual(sources, {"A": "a", "B": "b"})
        self.assertEqual(discover.call_args.kwargs["max_hops"], 3)
        self.assertTrue(discover.call_args.kwargs["undirected"])
        self.assertEqual(response.sources, ["A", "B"])
        self.assertEqual(
            response.graph["links"],
            [
                {"source": "fish oil", "target": "viscosity", "predicate": "REDUCES", "sources": ["A"]},
                {"source": "viscosity", "target": "Raynaud's", "predicate": "WORSENS", "sources": ["B"]},
            ],
        )
        self.assertEqual(len(response.paths), 1)
        self.assertEqual(response.insights.single_source, 2)
        self.assertEqual(response.insights.connectors[0].node, "viscosity")
        tracker.run.assert_called_once_with("gui-discovery")
        self.assertNotIn("Fish oil", repr(tracker.mock_calls))  # no text logged

    def test_discover_endpoint_rejects_unknown_model(self):
        request = main.DiscoverRequest(sources=[{"name": "A", "text": "a"}, {"name": "B", "text": "b"}], model="nope")
        with self.assertRaises(HTTPException) as error:
            asyncio.run(main.discover_paths(request))
        self.assertEqual(error.exception.status_code, 400)


class JSONSinkQualifierTests(unittest.TestCase):
    def test_qualified_statements_are_separate_links(self):
        from graph_extraction.core.types import Entity, Relation

        from app.json_sink import JSONGraphSink

        sink = JSONGraphSink()
        graph = sink.write(main.Extraction(
            entities=[Entity(name="blood viscosity", type="PHENOTYPE"), Entity(name="Raynaud's", type="DISEASE")],
            relations=[
                Relation(subject="blood viscosity", predicate="WORSENS", object="Raynaud's", subject_qualifier="INCREASED"),
                Relation(subject="blood viscosity", predicate="WORSENS", object="Raynaud's"),
            ],
        ))
        self.assertEqual(
            graph["links"],
            [
                {"source": "blood viscosity", "target": "Raynaud's", "predicate": "WORSENS", "subject_qualifier": "INCREASED"},
                {"source": "blood viscosity", "target": "Raynaud's", "predicate": "WORSENS"},
            ],
        )


class PipelineEditorTests(unittest.TestCase):
    GOOD = {
        "chunker": {"name": "paragraphs", "max_chars": 2000},
        "extractor": {"name": "llm", "llm": {"name": "ollama", "model": "qwen2.5:7b-instruct"}},
        "linker": "none",
    }

    def test_catalog_lists_editor_stages_ideas_and_default(self):
        data = main.pipeline_catalog()
        stages = {b["stage"] for b in data["blocks"]}
        self.assertEqual(stages, {"profiler", "chunker", "entities", "extractor", "linker", "llm", "embedder", "ontology"})
        self.assertEqual(data["default_pipeline"]["profiler"], {"name": "llm"})  # on by default
        names = {p["name"] for b in data["blocks"] for p in b["params"]}
        self.assertFalse(names & main.P.SERVER_ONLY)  # never offered to the browser
        linker = next(b for b in data["blocks"] if (b["stage"], b["name"]) == ("linker", "embedding"))
        self.assertTrue(linker["ontologies"])
        self.assertTrue(any(i["name"] == "scispacy" for i in data["ideas"]))
        self.assertFalse(any(i["name"] == "gliner" for i in data["ideas"]))  # a real block now
        self.assertEqual(main.P.problems(data["default_pipeline"]), [])

    def test_glirel_needs_an_entity_finder(self):
        bad = {"entities": "none", "extractor": "glirel"}
        self.assertIn("entities", [e["path"] for e in main.P.problems(bad)])
        self.assertEqual(main.P.problems({"entities": "gliner", "extractor": "glirel"}), [])

    def test_check_returns_problems_and_yaml(self):
        result = main.pipeline_check(main.CheckRequest(pipeline=self.GOOD))
        self.assertEqual(result["errors"], [])
        self.assertIn("max_chars: 2000", result["yaml"])
        self.assertIn("name: none", result["yaml"])  # bare names expanded

    def test_browser_may_not_set_server_options_or_other_sections(self):
        bad = {
            "extractor": {"name": "llm", "llm": {"name": "ollama", "base_url": "http://elsewhere"}},
            "sink": {"name": "networkx", "path": "/tmp/x.graphml"},
        }
        paths = [e["path"] for e in main.P.problems(bad)]
        self.assertIn("sink", paths)
        self.assertIn("extractor.llm.base_url", paths)
        with self.assertRaises(HTTPException) as error:
            asyncio.run(main.extract(main.ExtractRequest(text="x", pipeline=bad)))
        self.assertEqual(error.exception.status_code, 400)

    def test_runnable_fills_in_server_options(self):
        config = main.P.runnable({"extractor": {"name": "llm", "llm": "ollama"}}, main.PROVIDER_OPTIONS)
        self.assertEqual(config["extractor"]["llm"]["base_url"], "http://localhost:11434")
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://ollama:11434"}):
            config = main.P.runnable({"extractor": {"name": "llm", "llm": {"name": "ollama"}}}, main.PROVIDER_OPTIONS)
        self.assertEqual(config["extractor"]["llm"]["base_url"], "http://ollama:11434")

    def test_extract_with_pipeline_runs_it(self):
        request = main.ExtractRequest(text="example", pipeline=self.GOOD)
        with patch.object(main, "run_in_threadpool", new_callable=AsyncMock) as run:
            asyncio.run(main.extract(request))
        func, text, config, source_name = run.await_args.args
        self.assertIs(func, main._run_pipeline)
        self.assertEqual((text, source_name), ("example", "Text"))
        self.assertEqual(config["chunker"], {"name": "paragraphs", "max_chars": 2000})
        self.assertEqual(config["extractor"]["llm"]["base_url"], "http://localhost:11434")

    def test_run_pipeline_builds_the_whole_pipeline(self):
        from graph_extraction.core.registry import register
        from graph_extraction.core.types import Entity, Extraction
        from graph_extraction.stages.extractor.base import Extractor

        @register("extractor", "gui_test")
        class Canned(Extractor):
            def __call__(self, text):
                return Extraction(entities=[Entity(name=text.split()[0], type="GENE")], relations=[])

        tracker = Mock()
        tracker.run.return_value = nullcontext(tracker)
        with patch.object(main, "ExperimentTracker", return_value=tracker):
            response = main._run_pipeline("INS one.\n\nCFTR two.", {"chunker": {"name": "paragraphs", "max_chars": 9}, "extractor": "gui_test"})
        self.assertEqual({n["id"] for n in response.graph["nodes"]}, {"INS", "CFTR"})  # chunked in two
        self.assertNotIn("INS one", repr(tracker.mock_calls))  # no text logged


class SourceEvidenceTests(unittest.TestCase):
    def test_discover_response_carries_profiles_and_evidence(self):
        # Builds the real DiscoverResponse, so a clash between the package's
        # Source and the request's Source model would fail here.
        from graph_extraction.core.sources import Source as SourceRecord
        from graph_extraction.core.types import Entity, Relation
        from graph_extraction.discovery import DiscoveryConfig, DiscoveryReport, SourceGraph, analyze_graph, find_paths

        g = SourceGraph()
        g.add_source(SourceRecord(name="A", score=12.0))
        g.add_source(SourceRecord(name="B", score=1.0))
        ents = [Entity(name="fish oil", type="CHEMICAL"), Entity(name="viscosity", type="PHENOTYPE")]
        g.add("A", "", main.Extraction(entities=ents, relations=[Relation(subject="fish oil", predicate="REDUCES", object="viscosity")]))
        g.add("B", "", main.Extraction(entities=ents, relations=[Relation(subject="fish oil", predicate="INCREASES", object="viscosity")]))
        g.analyze()
        report = DiscoveryReport(settings=DiscoveryConfig(), graph=g, paths=find_paths(g))
        tracker = Mock()
        tracker.run.return_value = nullcontext(tracker)
        with patch.object(main, "ExperimentTracker", return_value=tracker), patch.object(main, "discover", return_value=report):
            response = main._discover(
                main.DiscoverRequest(sources=[{"name": "A", "text": "a"}, {"name": "B", "text": "b"}]), {"extractor": "llm"}
            )
        self.assertEqual([p.name for p in response.profiles], ["A", "B"])
        links = {l["predicate"]: l for l in response.graph["links"]}
        self.assertEqual((links["REDUCES"]["strength"], links["REDUCES"]["disputed"], links["REDUCES"]["prevails"]), (12.0, True, True))
        self.assertEqual((links["INCREASES"]["disputed"], links["INCREASES"]["prevails"]), (True, False))  # kept

    def test_json_sink_passes_provenance_through(self):
        from graph_extraction.core.types import Entity, Relation

        from app.json_sink import JSONGraphSink

        graph = JSONGraphSink().write(main.Extraction(
            entities=[Entity(name="a", type="X", sources=["S1"]), Entity(name="b", type="X", sources=["S1", "S2"])],
            relations=[Relation(subject="a", predicate="R", object="b", sources=["S1", "S2"], strength=3.5, disputed=True, prevails=False)],
        ))
        self.assertEqual(graph["nodes"][1]["sources"], ["S1", "S2"])
        self.assertEqual(
            graph["links"][0],
            {"source": "a", "target": "b", "predicate": "R", "strength": 3.5, "prevails": False, "disputed": True, "sources": ["S1", "S2"]},
        )
