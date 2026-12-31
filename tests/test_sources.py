import json

import networkx as nx
import pytest

from graph_extraction import Entity, Extraction, Pipeline, Relation, build, discover, main, register
from graph_extraction.core.evidence import annotate
from graph_extraction.core.sources import DEFAULT_WEIGHTS, Source, StudyProfile, make_source, score, verify
from graph_extraction.core.study_details import route
from graph_extraction.discovery import PathOptions, SourceGraph, find_paths
from graph_extraction.llm_clients.base import LLMClient
from graph_extraction.stages.profiler.llm import LLMProfiler

TRIAL = (
    "In this randomized, double-blind, placebo-controlled trial, 1,240 adults with Raynaud's disease "
    "took fish oil (2 g/day) for 12 weeks. Fish oil reduced blood viscosity (p < 0.01). Published 2019."
)


def trial_profile(**overrides):
    values = dict(
        design="rct", design_quote="randomized, double-blind, placebo-controlled trial",
        sample_size=1240, sample_size_quote="1,240 adults",
        randomized=True, randomized_quote="randomized",
        blinding="double", blinding_quote="double-blind",
        controlled=True, controlled_quote="placebo-controlled",
        duration="12 weeks", duration_quote="for 12 weeks",
        dose="2 g/day", dose_quote="(2 g/day)",
    )
    return StudyProfile(**{**values, **overrides})


# -- verifying values against the text ---------------------------------------

def test_verify_keeps_quoted_values():
    clean, rejected = verify(trial_profile(), TRIAL)
    assert rejected == []
    assert (clean.design, clean.sample_size, clean.blinding, clean.dose) == ("rct", 1240, "double", "2 g/day")


@pytest.mark.parametrize(
    "overrides, field, reason",
    [
        ({"control_size": 300, "control_size_quote": "300 controls"}, "control_size", "quote not in the text"),
        ({"year": 2020, "year_quote": "Published 2019"}, "year", "2020 is not in its quote"),
        ({"sample_size": 1240, "sample_size_quote": None}, "sample_size", "no quote"),
        ({"design": "rct", "design_quote": "a large cohort"}, "design", "quote not in the text"),
    ],
)
def test_verify_rejects_unbacked_values(overrides, field, reason):
    clean, rejected = verify(trial_profile(**overrides), TRIAL)
    assert [(r.field, r.reason) for r in rejected] == [(field, reason)]
    assert getattr(clean, field) == ("other" if field == "design" else None)


def test_verify_extras_and_designs_without_quotes():
    profile = StudyProfile(design="textbook", extras=[
        {"name": "p-value", "value": "p < 0.01", "quote": "(p < 0.01)"},
        {"name": "dropout", "value": "12%", "quote": "12% dropped out"},
    ])
    clean, rejected = verify(profile, TRIAL)
    assert clean.design == "textbook"  # needs no quote
    assert [x.name for x in clean.extras] == ["p-value"]
    assert [r.field for r in rejected] == ["extras.dropout"]


def test_score_and_breakdown():
    value, steps = score(trial_profile())
    # rct 4 x size(1240) 2.55 x randomised 1.2 x double-blind 1.2 x controlled 1.1
    assert value == pytest.approx(4 * (1 + 3.0934 / 2) * 1.2 * 1.2 * 1.1, rel=1e-3)
    assert steps[0] == "rct 4" and steps[1].startswith("n=1240 ×2.55")
    assert score(StudyProfile(design="case_report"))[0] == 1
    assert score(StudyProfile(design="rct", sample_size=10**9))[0] == 4 * DEFAULT_WEIGHTS["size_cap"]  # capped
    assert score(None) == (1.0, ["not profiled: 1"])
    assert score(StudyProfile(design="rct"), {"design": {"rct": 10}})[0] == 10  # configurable


def test_source_summary():
    assert make_source("A", trial_profile(), TRIAL).summary() == "rct, n=1240, randomised, double-blind (score 16.1)"


# -- study details stay out of the graph -------------------------------------

@pytest.mark.parametrize("name", ["200", "1,240", "45%", "p < 0.05", "95% CI", "OR 1.3 (1.1-1.6)", "200 patients",
                                  "12 weeks", "2 g/day", "patients", "the control group", "placebo", "double-blind",
                                  "Randomized controlled trial"])
def test_study_details_are_dropped(name):
    assert route(name) is None


@pytest.mark.parametrize("name", ["fish oil", "TP53", "IL-6", "5-HT", "COVID-19", "vitamin B12", "CD4+ T cells",
                                  "1,25-dihydroxyvitamin D", "3T3 cells", "H2O2", "type 2 diabetes"])
def test_biomedical_names_are_kept(name):
    assert route(name) == name


def test_population_keeps_the_condition():
    assert route("patients with Raynaud's disease") == "Raynaud's disease"
    assert route("adult patients with type 2 diabetes") == "type 2 diabetes"
    assert route("mice with obesity") == "obesity"


def extractor(**kw):
    return build("extractor", "llm", llm=build("llm", "anthropic", client=object()), **kw)


def test_extractor_routes_study_details_out():
    raw = Extraction(
        entities=[Entity(name=n, type="OTHER") for n in ["fish oil", "blood viscosity", "240 patients", "placebo",
                                                         "patients with Raynaud's disease", "p < 0.01"]],
        relations=[Relation(subject="fish oil", predicate="REDUCES", object="blood viscosity"),
                   Relation(subject="fish oil", predicate="GIVEN_TO", object="240 patients"),
                   Relation(subject="fish oil", predicate="COMPARED_WITH", object="placebo"),
                   Relation(subject="fish oil", predicate="STUDIED_IN", object="patients with Raynaud's disease")],
    )
    out = extractor().clean(raw)
    assert [e.name for e in out.entities] == ["fish oil", "blood viscosity", "Raynaud's disease"]
    assert [r.key()[:3] for r in out.relations] == [("fish oil", "REDUCES", "blood viscosity"),
                                                    ("fish oil", "STUDIED_IN", "Raynaud's disease")]
    assert len(extractor(drop_study_details=False).clean(raw).entities) == 6


# -- the profiler --------------------------------------------------------------

@register("llm", "study")
class StudyLLM(LLMClient):
    """Returns ``profile`` for StudyProfile requests, fixed extractions otherwise."""

    profile: StudyProfile | Exception = StudyProfile()
    extractions: dict[str, Extraction] = {}

    def complete(self, prompt, system="", max_tokens=0):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system="", max_tokens=0):
        if schema is StudyProfile:
            if isinstance(StudyLLM.profile, Exception):
                raise StudyLLM.profile
            return StudyLLM.profile
        return next((e for k, e in StudyLLM.extractions.items() if k in prompt), Extraction(entities=[], relations=[]))


def test_profiler_checks_and_scores():
    StudyLLM.profile = trial_profile(control_size=300, control_size_quote="300 controls")
    source = LLMProfiler(llm="study")("A", TRIAL)
    assert source.profile.sample_size == 1240 and source.score > 10
    assert [r.field for r in source.rejected] == ["control_size"]


def test_profiler_failure_gives_an_empty_profile(caplog):
    StudyLLM.profile = RuntimeError("API down")
    source = LLMProfiler(llm="study")("A", TRIAL)
    assert (source.profile, source.score) == (None, 1.0)
    assert "profiling failed: RuntimeError" in source.breakdown
    assert "Could not profile source 'A'" in caplog.text


# -- provenance through the pipeline -------------------------------------------

def ex(*relations, entities=()):
    names = list(dict.fromkeys([*entities, *(n for r in relations for n in (r[0], r[2]))]))
    return Extraction(entities=[Entity(name=n, type="OTHER") for n in names],
                      relations=[Relation(subject=s, predicate=p, object=o) for s, p, o in relations])


def config(sink="memory", **extra):
    return {"extractor": {"name": "llm", "llm": "study"}, "sink": sink, **extra}


@pytest.fixture
def study_llm():
    StudyLLM.profile = StudyProfile(design="textbook")
    StudyLLM.extractions = {
        "randomized": ex(("fish oil", "REDUCES", "blood viscosity")),
        "Case report": Extraction(
            entities=[Entity(name="fish oil", type="OTHER"), Entity(name="blood viscosity", type="OTHER")],
            relations=[Relation(subject="fish oil", predicate="CAUSES", object="blood viscosity", object_qualifier="INCREASED")]),
        "worsens": ex(("blood viscosity", "WORSENS", "Raynaud's disease")),
    }
    yield StudyLLM
    StudyLLM.extractions = {}


TEXTS = {"trial": TRIAL, "case": "Case report: fish oil raised blood viscosity.", "cardio": "Viscosity worsens Raynaud's disease."}


def test_profiler_is_on_by_default_with_the_extractors_model(study_llm):
    p = Pipeline.from_config(config())
    assert isinstance(p.profiler, LLMProfiler) and type(p.profiler.llm).__name__ == "StudyLLM"
    assert type(Pipeline.from_config(config(profiler="none")).profiler).__name__ == "NoProfiler"
    assert type(Pipeline.from_config({"extractor": "llm", "sink": "memory"}).profiler).__name__ == "LLMProfiler"


def test_memory_sink_carries_sources_and_disputes(study_llm):
    study_llm.profile = trial_profile()
    result = Pipeline.from_config(config()).run(TEXTS)
    assert [s.name for s in result.sources] == ["trial", "case", "cardio"]
    rels = {(r.predicate, tuple(r.sources)): r for r in result.relations}
    reduces, causes = rels[("REDUCES", ("trial",))], rels[("CAUSES", ("case",))]
    # The scripted model gives every source the trial's profile, but its quotes
    # are only in the trial's text: the others are rejected and score 1.
    assert (reduces.disputed, reduces.prevails) == (True, True)
    assert (causes.disputed, causes.prevails) == (True, False)  # kept, as the weaker side
    assert reduces.strength > 10 and causes.strength == 1
    assert {e.name: e.sources for e in result.entities}["fish oil"] == ["trial", "case"]


def test_networkx_sink_writes_provenance(tmp_path, study_llm):
    path = tmp_path / "g.graphml"
    with Pipeline.from_config(config({"name": "networkx", "path": str(path)}, profiler="none")) as p:
        p.run(TEXTS)
    g = nx.read_graphml(path, force_multigraph=True)
    edges = {d["predicate"]: d for _, _, d in g.edges(data=True)}
    assert edges["REDUCES"]["sources"] == "trial" and edges["REDUCES"]["disputed"] is True
    assert "prevails" not in edges["REDUCES"]  # unprofiled sources weigh the same: a draw
    assert "disputed" not in edges["WORSENS"]
    assert [s["name"] for s in json.loads(g.graph["sources"])] == ["trial", "case", "cardio"]
    assert all(not n.isdigit() for n in g.nodes)


def test_cli_names_sources_after_files(tmp_path, capsys, study_llm):
    cfg = tmp_path / "c.yaml"
    out = tmp_path / "g.json"
    cfg.write_text(f"extractor: {{name: llm, llm: study}}\nsink: {{name: networkx, path: {out}}}\n")
    for name, text in TEXTS.items():
        (tmp_path / f"{name}.txt").write_text(text)
    assert main([str(cfg), *(str(tmp_path / f"{n}.txt") for n in TEXTS)]) == 0
    err = capsys.readouterr().err
    assert "2 disputed" in err and "source trial: textbook (score 1)" in err
    data = json.loads(out.read_text())
    assert [s["name"] for s in data["graph"]["sources"]] == ["trial", "case", "cardio"]


# -- strength and disputes -------------------------------------------------------

def rel(s, p, o, sources, oq=None):
    return Relation(subject=s, predicate=p, object=o, sources=sources, object_qualifier=oq)


def test_annotate_strength_disputes_and_draws():
    sources = {"rct": Source(name="rct", score=12.0), "case": Source(name="case", score=1.0), "c2": Source(name="c2", score=11.0)}
    rels = annotate([rel("a", "REDUCES", "b", ["rct"]), rel("a", "CAUSES", "b", ["case"], oq="INCREASED"),
                     rel("b", "WORSENS", "c", ["case", "rct"])], sources)
    assert [r.strength for r in rels] == [12.0, 1.0, 13.0]  # independent confirmation adds up
    assert [(r.disputed, r.prevails) for r in rels] == [(True, True), (True, False), (False, None)]
    draw = annotate([rel("a", "REDUCES", "b", ["rct"]), rel("a", "INCREASES", "b", ["c2"])], sources)
    assert [(r.disputed, r.prevails) for r in draw] == [(True, None), (True, None)]  # within 20%: a draw
    weak = annotate([rel("a", "REDUCES", "b", ["case"])], sources, min_source_score=2)
    assert weak[0].strength == 0


def test_discovery_keeps_contradicted_paths_last():
    g = SourceGraph()
    g.add_source(Source(name="trial", score=12.0))
    g.add_source(Source(name="case", score=1.0))
    g.add_source(Source(name="cardio", score=1.0))
    g.add("trial", "", ex(("fish oil", "REDUCES", "viscosity")))
    g.add("case", "", Extraction(entities=[Entity(name="fish oil", type="X"), Entity(name="viscosity", type="X")],
                                  relations=[rel("fish oil", "CAUSES", "viscosity", [], oq="INCREASED")]))
    g.add("cardio", "", ex(("viscosity", "WORSENS", "Raynaud's")))
    g.analyze()
    paths = find_paths(g)
    assert [(p.contradicted, p.disputed) for p in paths] == [(False, True), (True, False)]  # both kept
    assert paths[0].hops[0].predicate == "REDUCES" and paths[0].strength == 1.0  # its weakest hop
    g.analyze(min_source_score=2)
    assert find_paths(g, PathOptions(min_source_score=2)) == []  # cardio alone states the second hop


def test_discover_profiles_every_source(study_llm):
    study_llm.profile = trial_profile()
    report = discover(config(), TEXTS)
    assert set(report.graph.profiles) == set(TEXTS)
    trial, case = report.graph.profiles["trial"], report.graph.profiles["case"]
    assert trial.score > 10 and case.score == 1  # the trial's quotes aren't in the case report
    assert {r.field for r in case.rejected} >= {"design", "sample_size"}
    assert any(e.disputed for e in report.graph.edges.values())
    assert [p.contradicted for p in report.paths] == [False, True]
