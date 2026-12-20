import os
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

# Importing these modules runs their @register decorators.
import graph_extraction.llm_clients.anthropic  # noqa: F401
import graph_extraction.llm_clients.ollama  # noqa: F401
import graph_extraction.stages.extractor.llm  # noqa: F401
from graph_extraction.core.pipeline import Pipeline
from graph_extraction.core.registry import REGISTER, build
# A source's study parameters and score; main.Source below is a Discover input.
from graph_extraction.core.sources import Source as SourceRecord
from graph_extraction.core.types import Extraction
from graph_extraction.discovery import DiscoveredPath, Insights, discover
from graph_extraction.tracking import ExperimentTracker, pipeline_tracking_params

from . import json_sink  # noqa: F401  (registers the "json" sink)
from . import pipeline as P
from .json_sink import JSONGraphSink

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ModelOption(BaseModel):
    id: str
    label: str
    provider: str
    model: str
    efforts: list[Effort] = Field(default_factory=list)
    provider_options: dict[str, object] = Field(default_factory=dict)


class ModelCatalog(BaseModel):
    default_model: str
    models: list[ModelOption] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_catalog(self):
        ids = [model.id for model in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("Model IDs must be unique")
        if self.default_model not in ids:
            raise ValueError("default_model must match a configured model ID")
        providers = set(REGISTER.get("llm", {}))
        unknown = sorted({model.provider for model in self.models} - providers)
        if unknown:
            raise ValueError(f"Unknown LLM providers in model catalog: {unknown}")
        return self


MODEL_CATALOG = ModelCatalog.model_validate_json(
    Path(__file__).with_name("models.json").read_text(encoding="utf-8")
)
MODELS_BY_ID = {model.id: model for model in MODEL_CATALOG.models}
# Server-side LLM options per provider (e.g. Ollama's base_url), for pipelines
# built in the browser, which may not set them.
PROVIDER_OPTIONS: dict[str, dict] = {}
for _m in MODEL_CATALOG.models:
    PROVIDER_OPTIONS.setdefault(_m.provider, dict(_m.provider_options))


app = FastAPI(title="Graph-Extraction GUI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    source_name: str = Field("Text", min_length=1, max_length=200)  # the text's name as a source
    model: str | None = None
    effort: Effort | None = None
    # A pipeline from the editor; when set, model and effort are ignored.
    pipeline: dict[str, Any] | None = None


class ExtractResponse(BaseModel):
    extraction: Extraction
    graph: dict
    sources: list[SourceRecord] = Field(default_factory=list)  # with study parameters and scores


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def config():
    return {
        "default_model": MODEL_CATALOG.default_model,
        "models": [
            model.model_dump(include={"id", "label", "provider", "model", "efforts"})
            for model in MODEL_CATALOG.models
        ],
        "efforts": sorted(
            {effort for model in MODEL_CATALOG.models for effort in model.efforts}
        ),
        "extractors": sorted(REGISTER.get("extractor", {})),
        "sinks": sorted(REGISTER.get("sink", {})),
    }


def _run(req: ExtractRequest, model_option: ModelOption) -> ExtractResponse:
    tracker = ExperimentTracker()
    started = time.perf_counter()
    with tracker.run("gui-extraction"):
        tracker.log_tags({"source": "gui"})
        tracker.log_params(
            {
                "model_id": model_option.id,
                "provider": model_option.provider,
                "model": model_option.model,
                "effort": req.effort,
                "input_characters": len(req.text),
            }
        )
        llm = build("llm", model_option.provider, **_llm_options(model_option, req.effort))
        extractor = build("extractor", "llm", llm=llm)
        sink = build("sink", "json")
        extraction = extractor(req.text)
        response = ExtractResponse(extraction=extraction, graph=sink.write(extraction))
        tracker.log_metrics(
            {
                "duration_seconds": time.perf_counter() - started,
                "entity_count": len(extraction.entities),
                "relation_count": len(extraction.relations),
            }
        )
        return response


def _model_option(model: str | None, effort: str | None) -> ModelOption:
    model_id = model or MODEL_CATALOG.default_model
    model_option = MODELS_BY_ID.get(model_id)
    if model_option is None:
        raise HTTPException(400, f"Unknown model {model_id!r}")
    if effort is not None and effort not in model_option.efforts:
        raise HTTPException(
            400, f"Effort {effort!r} is not available for model {model_id!r}"
        )
    return model_option


def _llm_options(model_option: ModelOption, effort: str | None) -> dict:
    llm_options = {**model_option.provider_options, "model": model_option.model}
    ollama_base_url = os.environ.get("OLLAMA_BASE_URL")
    if model_option.provider == "ollama" and ollama_base_url:
        llm_options["base_url"] = ollama_base_url
    if effort is not None:
        llm_options["effort"] = effort
    return llm_options


# -- pipeline editor ------------------------------------------------------


class CheckRequest(BaseModel):
    pipeline: dict[str, Any]


@app.get("/api/pipeline/catalog")
def pipeline_catalog():
    default = MODELS_BY_ID[MODEL_CATALOG.default_model]
    return {
        "stages": P.stages(),
        "blocks": [b.model_dump() for b in P.gui_catalog()],
        "ideas": P.IDEAS,
        "default_pipeline": P.default_pipeline(default.provider, default.model),
        "models": config()["models"],
    }


@app.post("/api/pipeline/check")
def pipeline_check(req: CheckRequest):
    """Problems with a pipeline (without building it) and its YAML config."""
    return {"errors": P.problems(req.pipeline), "yaml": P.to_yaml(P.expand(req.pipeline))}


def _checked(pipeline: dict[str, Any]) -> dict[str, Any]:
    """A pipeline from the browser, checked and ready to run."""
    errors = P.problems(pipeline)
    if errors:
        raise HTTPException(400, "Invalid pipeline: " + "; ".join(f"{e['path']}: {e['message']}" for e in errors))
    return P.runnable(pipeline, PROVIDER_OPTIONS)


def _run_pipeline(text: str, config: dict[str, Any], source_name: str = "Text") -> ExtractResponse:
    tracker = ExperimentTracker()
    started = time.perf_counter()
    with tracker.run("gui-extraction"):
        tracker.log_tags({"source": "gui"})
        tracker.log_params({**pipeline_tracking_params(config), "input_characters": len(text)})
        with Pipeline.from_config({**config, "sink": "memory"}) as pipeline:
            extraction = pipeline.run({source_name: text})
        response = ExtractResponse(
            extraction=extraction, graph=JSONGraphSink().write(extraction), sources=extraction.sources
        )
        tracker.log_metrics(
            {
                "duration_seconds": time.perf_counter() - started,
                "entity_count": len(extraction.entities),
                "relation_count": len(extraction.relations),
            }
        )
        return response


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    try:
        if req.pipeline is not None:
            config = _checked(req.pipeline)
            return await run_in_threadpool(_run_pipeline, req.text, config, req.source_name.strip())
        model_option = _model_option(req.model, req.effort)
        return await run_in_threadpool(_run, req, model_option)
    except HTTPException:
        raise
    except Exception as e:  # surface API/auth/validation errors to the UI
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e


class Source(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000)


class DiscoverRequest(BaseModel):
    sources: list[Source] = Field(min_length=2, max_length=10)
    model: str | None = None
    effort: Effort | None = None
    max_hops: int = Field(2, ge=2, le=4)
    undirected: bool = True  # every path shape; False follows arrows only
    # A pipeline from the editor; when set, model and effort are ignored.
    pipeline: dict[str, Any] | None = None

    @model_validator(mode="after")
    def unique_names(self):
        names = [s.name.strip() for s in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("Source names must be unique")
        return self


class DiscoverResponse(BaseModel):
    graph: dict  # {"nodes": [{id, type, sources}], "links": [{source, target, predicate, sources, strength...}]}
    sources: list[str]
    profiles: list[SourceRecord] = Field(default_factory=list)  # each source's study parameters and score
    paths: list[DiscoveredPath]
    insights: Insights | None = None  # clusters, bottlenecks, connectors, consensus, disputes


def _model_pipeline(model_option: ModelOption, effort: str | None) -> dict[str, Any]:
    """The pipeline used when a request names a model instead of a pipeline."""
    return {
        "chunker": {"name": "paragraphs"},
        "extractor": {
            "name": "llm",
            "llm": {"name": model_option.provider, **_llm_options(model_option, effort)},
        },
    }


def _discover(req: DiscoverRequest, config: dict[str, Any]) -> DiscoverResponse:
    tracker = ExperimentTracker()
    started = time.perf_counter()
    with tracker.run("gui-discovery"):
        tracker.log_tags({"source": "gui"})
        tracker.log_params(
            {
                **pipeline_tracking_params(config),
                "source_count": len(req.sources),
                "input_characters": sum(len(s.text) for s in req.sources),
                "max_hops": req.max_hops,
                "undirected": req.undirected,
            }
        )
        report = discover(
            config,
            {s.name.strip(): s.text for s in req.sources},
            max_hops=req.max_hops,
            undirected=req.undirected,
            limit=500,
        )
        g = report.graph
        graph = {
            "nodes": [{"id": n.name, "type": n.type, "sources": n.sources} for n in g.nodes.values()],
            "links": [
                {
                    "source": g.nodes[e.subject].name,
                    "target": g.nodes[e.object].name,
                    "predicate": e.predicate,
                    "sources": e.sources,
                    **({"subject_qualifier": e.subject_qualifier} if e.subject_qualifier else {}),
                    **({"object_qualifier": e.object_qualifier} if e.object_qualifier else {}),
                    **({"strength": e.strength} if e.strength is not None else {}),
                    **({"disputed": True} if e.disputed else {}),
                    **({"prevails": e.prevails} if e.prevails is not None else {}),
                }
                for e in g.edges.values()
            ],
        }
        tracker.log_metrics(
            {
                "duration_seconds": time.perf_counter() - started,
                "entity_count": len(g.nodes),
                "relation_count": len(g.edges),
                "path_count": len(report.paths),
            }
        )
        return DiscoverResponse(
            graph=graph, sources=g.sources, profiles=list(g.profiles.values()), paths=report.paths, insights=report.insights
        )


@app.post("/api/discover", response_model=DiscoverResponse)
async def discover_paths(req: DiscoverRequest):
    if req.pipeline is not None:
        config = _checked(req.pipeline)
    else:
        config = _model_pipeline(_model_option(req.model, req.effort), req.effort)
    try:
        return await run_in_threadpool(_discover, req, {**config, "sink": "memory"})
    except Exception as e:  # surface API/auth/validation errors to the UI
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e
