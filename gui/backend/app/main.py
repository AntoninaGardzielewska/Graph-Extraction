import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Importing these modules runs their @register decorators.
import graph_extraction.llm_clients.anthropic  # noqa: F401
import graph_extraction.stages.extractor.llm  # noqa: F401
from graph_extraction.core.registry import REGISTER, build
from graph_extraction.core.types import Extraction
from graph_extraction.llm_clients.anthropic import AnthropicClient

from . import json_sink  # noqa: F401  (registers the "json" sink)

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]

app = FastAPI(title="Graph-Extraction GUI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    model: str = MODELS[0]
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None


class ExtractResponse(BaseModel):
    extraction: Extraction
    graph: dict


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def config():
    return {
        "models": MODELS,
        "efforts": EFFORTS,
        "extractors": sorted(REGISTER.get("extractor", {})),
        "sinks": sorted(REGISTER.get("sink", {})),
    }


def _run(req: ExtractRequest) -> ExtractResponse:
    llm = AnthropicClient(model=req.model, effort=req.effort)
    extractor = build("extractor", "llm", llm=llm)
    sink = build("sink", "json")
    extraction = extractor(req.text)
    return ExtractResponse(extraction=extraction, graph=sink.write(extraction))


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"Unknown model {req.model!r}")
    try:
        return await run_in_threadpool(_run, req)
    except Exception as e:  # surface API/auth/validation errors to the UI
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e
