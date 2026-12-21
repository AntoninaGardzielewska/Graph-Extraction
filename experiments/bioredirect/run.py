"""Tune and test three pipelines on BioREDirect with the project's Optuna search.

    uv run python experiments/bioredirect/run.py local      # GLiNER + GLiREL, free
    uv run python experiments/bioredirect/run.py plain      # Haiku finds entities and relations
    uv run python experiments/bioredirect/run.py hybrid     # GLiNER entities, Haiku relations
    uv run python experiments/bioredirect/run.py test       # best of each on the held-out test docs
    uv run python experiments/bioredirect/run.py baseline   # gold entities, every pair in a sentence

Needs data/bioredirect (scripts/convert_bioredirect.py on the feat/EDA branch). Tuning
uses dev-split abstracts, the final numbers test-split ones. Haiku answers are cached in
out/llm-cache, keyed by model, effort and prompt, so a repeated combination costs nothing;
every paid call's token usage goes to results/usage.jsonl.
"""

import copy
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import optuna

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "bioredirect"
RESULTS = HERE / "results"
log = logging.getLogger("bioredirect")
CACHE = ROOT / "out" / "llm-cache"

from graph_extraction.core.pipeline import Pipeline
from graph_extraction.core.text import sentence_spans
from graph_extraction.core.types import Extraction, Relation
from graph_extraction.evaluation import BenchmarkExample, MatchOptions
from graph_extraction.evaluation.scoring import combine, normalize, score
from graph_extraction.llm_clients.anthropic import AnthropicClient
from graph_extraction.optimization import apply_search_params, optimize
from graph_extraction.stages.sink.memory import MemorySink

TYPES = [
    "GENE_OR_GENE_PRODUCT", "DISEASE_OR_PHENOTYPIC_FEATURE", "CHEMICAL_ENTITY",
    "SEQUENCE_VARIANT", "ORGANISM_TAXON", "CELL_LINE",
]
PREDICATES = [
    "ASSOCIATION", "POSITIVE_CORRELATION", "NEGATIVE_CORRELATION", "BIND",
    "COTREATMENT", "DRUG_INTERACTION", "COMPARISON", "CONVERSION",
]
HAIKU = {"name": "anthropic", "model": "claude-haiku-5-5"}
TUNE_DOCS, TEST_DOCS = 30, 50
TRACKING = {"enabled": True, "tracking_uri": f"sqlite:///{ROOT}/artifacts/mlflow.db",
            "experiment_name": "bioredirect-tuning"}

BASE = {"profiler": "none", "chunker": {"name": "paragraphs"}, "linker": "none", "sink": "memory"}
# Cleanup after extraction (free to vary: the LLM prompt doesn't change).
CLEANUP = {
    "extractor.drop_study_details": {"type": "categorical", "choices": [True, False]},
    "extractor.split_qualifiers": {"type": "categorical", "choices": [True, False]},
}
GLINER = {"name": "gliner", "labels": TYPES, "threshold": 0.5}
STUDIES = {
    "local": {
        "config": {**BASE, "entities": GLINER,
                   "extractor": {"name": "glirel", "relation_types": PREDICATES, "threshold": 0.1}},
        "n_trials": 40,
        "search_space": {
            "entities.threshold": {"type": "float", "low": 0.2, "high": 0.8},
            "extractor.threshold": {"type": "float", "low": 0.02, "high": 0.6, "log": True},
            "extractor.neighbours_only": {"type": "categorical", "choices": [True, False]},
            "extractor.skip_negated": {"type": "categorical", "choices": [True, False]},
            **CLEANUP,
        },
    },
    "plain": {
        "config": {**BASE, "entities": "none",
                   "extractor": {"name": "llm", "llm": HAIKU, "entity_types": TYPES,
                                 "relation_types": PREDICATES}},
        "n_trials": 12,
        "search_space": {
            "extractor.llm.effort": {"type": "categorical", "choices": ["low", "medium", "high"]},
            **CLEANUP,
        },
    },
    "hybrid": {
        "config": {**BASE, "entities": GLINER,
                   "extractor": {"name": "llm", "llm": HAIKU, "entity_types": TYPES,
                                 "relation_types": PREDICATES}},
        "n_trials": 24,
        "search_space": {
            "extractor.llm.effort": {"type": "categorical", "choices": ["low", "medium", "high"]},
            "entities.threshold": {"type": "categorical", "choices": [0.3, 0.5, 0.7]},
            **CLEANUP,
        },
    },
}


# --- data ---------------------------------------------------------------------------

def documents(split: str, n: int, seed: int = 0) -> list[dict]:
    """``n`` abstracts of a split, with at least one relation and none undirected
    (the EDA policy: an undirected gold relation can't be scored by direction)."""
    manifest = json.loads((DATA / "manifest.json").read_text())
    docs = [d for d in manifest if d["split"] == split and d["relations"] and not d["undirected"]]
    return sorted(random.Random(seed).sample(docs, min(n, len(docs))), key=lambda d: d["id"])


def example(doc: dict) -> BenchmarkExample:
    gold = Extraction.model_validate_json((DATA / "gold" / f"{doc['id']}.json").read_text())
    text = (DATA / "texts" / f"{doc['id']}.txt").read_text()
    return BenchmarkExample(text=text, entities=gold.entities, relations=gold.relations)


# --- Haiku: disk cache and usage log -----------------------------------------------

def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def cached_structured(self, prompt, schema, system="", max_tokens=16000):
    key = hashlib.sha256(json.dumps(
        [self.model, self.effort, system, prompt, schema.__name__, max_tokens]).encode()).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        return schema.model_validate_json(path.read_text())
    started = time.perf_counter()
    msg = self.client.messages.parse(
        model=self.model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": prompt}], output_format=schema, **self._kwargs())
    if msg.parsed_output is None:
        raise RuntimeError(f"No structured output (stop_reason={msg.stop_reason})")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(msg.parsed_output.model_dump_json())
    with (RESULTS / "usage.jsonl").open("a") as f:
        f.write(json.dumps({"model": self.model, "effort": self.effort or "medium",
                            "input": msg.usage.input_tokens, "output": msg.usage.output_tokens,
                            "seconds": round(time.perf_counter() - started, 2)}) + "\n")
    return msg.parsed_output


AnthropicClient.complete_structured = cached_structured


# --- tuning -------------------------------------------------------------------------

def tune(name: str) -> None:
    study_spec = STUDIES[name]
    bench = [example(d) for d in documents("dev", TUNE_DOCS)]
    config = copy.deepcopy(study_spec["config"])
    config["optimization"] = {
        "n_trials": study_spec["n_trials"], "objective": "graph_f1", "sampler": "tpe", "seed": 42,
        "study_name": f"bioredirect-{name}", "search_space": study_spec["search_space"],
    }
    times: dict[int, float] = {}
    started = [0.0]
    callback_time = lambda study, trial: times.__setitem__(trial.number, time.perf_counter() - started[0])

    original = optuna.Study.optimize

    def timed(self, func, n_trials=None, **kw):
        def wrapped(trial):
            started[0] = time.perf_counter()
            return func(trial)
        return original(self, wrapped, n_trials=n_trials, callbacks=[callback_time], **kw)

    optuna.Study.optimize = timed
    try:
        study, best_config, best_metrics = optimize(config, bench, TRACKING)
    finally:
        optuna.Study.optimize = original
    rows = [{"trial": t.number, **t.params, **t.user_attrs.get("metrics", {}),
             "seconds": round(times.get(t.number, 0.0), 1)}
            for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    out = {"study": name, "documents": [d["id"] for d in documents("dev", TUNE_DOCS)],
           "best_params": study.best_params, "best_metrics": best_metrics,
           "best_config": best_config, "trials": rows}
    (RESULTS / f"tune-{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"best": study.best_params, "graph_f1": study.best_value}, indent=1))


# --- test ---------------------------------------------------------------------------

def run_config(config: dict, docs: list[dict]) -> tuple[list, list[float]]:
    config = copy.deepcopy(config)
    config["sink"] = "memory"
    preds, seconds = [], []
    with Pipeline.from_config(config) as pipeline:
        for doc in docs:
            pipeline.sink = MemorySink()
            started = time.perf_counter()
            preds.append(pipeline.run((DATA / "texts" / f"{doc['id']}.txt").read_text()))
            seconds.append(time.perf_counter() - started)
    return preds, seconds


def evaluate_test(name: str, config: dict, docs: list[dict]) -> dict:
    preds, seconds = run_config(config, docs)
    golds = [example(d).extraction() for d in docs]
    scores = [score(g, p, MatchOptions()) for g, p in zip(golds, preds)]
    fuzzy = [score(g, p, MatchOptions(match="fuzzy")) for g, p in zip(golds, preds)]
    per_doc = [{"id": d["id"], "entities_typed_f1": s.exact.entities_typed.f1,
                "relations_f1": s.exact.relations.f1,
                "relations_unlabeled_f1": s.exact.relations_unlabeled.f1,
                "gold_relations": len(g.relations), "predicted_relations": len(p.relations),
                "seconds": round(t, 2)}
               for d, s, g, p, t in zip(docs, scores, golds, preds, seconds)]
    return {"name": name, "config": config,
            "exact": combine(scores).model_dump(), "fuzzy": combine(fuzzy, fuzzy=True).model_dump(),
            "documents": per_doc, "seconds_per_doc": sum(seconds) / len(seconds)}


def test() -> None:
    docs = documents("test", TEST_DOCS)
    report = {"documents": [d["id"] for d in docs], "runs": []}
    picks = [(name, name, None) for name in STUDIES]
    # graph F1 is dominated by entities: also test the local trial best at relations.
    picks.append(("local-relations", "local", "relation_f1"))
    for label, name, metric in picks:
        tuned = json.loads((RESULTS / f"tune-{name}.json").read_text())
        params = tuned["best_params"]
        if metric:
            best = max(tuned["trials"], key=lambda r: r[metric])
            params = {k: best[k] for k in STUDIES[name]["search_space"]}
        config = copy.deepcopy(STUDIES[name]["config"])
        apply_search_params(config, params)
        log.info("test %s %s", label, params)
        report["runs"].append({**evaluate_test(label, config, docs), "params": params})
    (RESULTS / "test.json").write_text(json.dumps(report, indent=1))


# --- baseline: gold entities, every pair within a sentence --------------------------

def baseline() -> None:
    """A floor for the relation scores: the gold entities, and every two of them
    that share a sentence related in text order with the commonest predicate."""
    out = {}
    for split, n in (("dev", TUNE_DOCS), ("test", TEST_DOCS)):
        scores = []
        for doc in documents(split, n):
            ex = example(doc)
            text = ex.text
            forms = {e.name: {normalize(f) for f in [e.name, *e.aliases]} for e in ex.entities}
            rels = []
            for start, end in sentence_spans(text):
                sent = normalize(text[start:end])
                padded = f" {sent} "
                found = [name for name, fs in forms.items() if any(f" {f} " in padded for f in fs if f)]
                found.sort(key=lambda name: min(padded.find(f" {f} ") for f in forms[name] if f" {f} " in padded))
                rels += [Relation(subject=a, predicate="ASSOCIATION", object=b)
                         for i, a in enumerate(found) for b in found[i + 1:]]
            pred = Extraction(entities=ex.entities, relations=rels)
            scores.append(score(ex.extraction(), pred, MatchOptions()))
        out[split] = combine(scores).model_dump()
    (RESULTS / "baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_env()
    RESULTS.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for step in (list(STUDIES) + ["baseline", "test"]) if what == "all" else [what]:
        {"test": test, "baseline": baseline}.get(step, lambda s=step: tune(s))()
