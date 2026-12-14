"""The entities stage (GLiNER), the hybrid LLM extractor, the GLiREL
extractor and the rules around them. The models are replaced by fakes, so
nothing is downloaded; ``RUN_MODEL_TESTS=1`` also runs the real ones."""

import os
import re

import pytest

from graph_extraction import ConfigError, Pipeline, build
from graph_extraction.core.abbreviations import expand, find_abbreviations
from graph_extraction.core.catalog import check
from graph_extraction.core.negation import negated
from graph_extraction.core.text import sentence_spans, split_sentences
from graph_extraction.core.types import Entity, Extraction, Mention, Relation
from graph_extraction.llm_clients.base import LLMClient
from graph_extraction.stages.entities import gliner as gliner_mod
from graph_extraction.stages.extractor import glirel as glirel_mod
from graph_extraction.stages.extractor.base import mention_entities
from graph_extraction.stages.extractor.llm import LLMExtractor, Relations

# -- fakes -----------------------------------------------------------------

# Words the fake GLiNER tags, with their label.
LEXICON = {
    "fish oil": "drug",
    "aspirin": "drug",
    "clopidogrel": "drug",
    "statins": "drug",
    "blood viscosity": "physiological process",
    "platelet aggregation": "physiological process",
    "raynaud's disease": "disease",
    "vasospasm": "symptom",
    "ldl cholesterol": "biomarker",
    "myocardial infarction": "disease",
    "eicosapentaenoic acid": "chemical",
    "epa": "chemical",
    "serum cholesterol": "biomarker",
}


class FakeGLiNER:
    def __init__(self):
        self.calls: list[str] = []

    def predict_entities(self, text, labels, threshold=0.5):
        self.calls.append(text)
        out = []
        for name, label in LEXICON.items():
            for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
                if label in labels:
                    out.append({"start": m.start(), "end": m.end(), "text": m.group(), "label": label, "score": 0.9})
        return sorted(out, key=lambda m: m["start"])


class FakeGLiREL:
    """Scores every ordered pair the same, with the verb found in the
    sentence as the label: like GLiREL, it can't tell directions apart."""

    VERBS = {"reduc": "reduces", "lower": "reduces", "worsen": "worsens", "caus": "causes",
             "inhibit": "inhibits", "prevent": "prevents"}

    def predict_relations(self, tokens, labels, threshold=0.5, ner=None, top_k=-1):
        sentence = " ".join(tokens).lower()
        label = next((v for k, v in self.VERBS.items() if k in sentence and v in labels), labels[0])
        out = []
        for a in ner:
            for b in ner:
                if a is not b:
                    out.append({"head_pos": [a[0], a[1] + 1], "tail_pos": [b[0], b[1] + 1],
                                "head_text": a[3].split(), "tail_text": b[3].split(),
                                "label": label, "score": 0.5})
        return out


@pytest.fixture
def fake_models(monkeypatch):
    gliner, glirel = FakeGLiNER(), FakeGLiREL()
    monkeypatch.setattr(gliner_mod, "load_gliner", lambda model, device: gliner)
    monkeypatch.setattr(glirel_mod, "load_glirel", lambda model, device: glirel)
    return gliner, glirel


def relations(ex):
    return {(r.subject, r.predicate, r.object, r.subject_qualifier, r.object_qualifier) for r in ex.relations}


# -- text helpers ------------------------------------------------------------

def test_sentence_spans_match_split_sentences():
    text = "  Fish oil works. It is good!\n\n  Second para? yes.  "
    assert [text[a:b] for a, b in sentence_spans(text)] == split_sentences(text)


# -- abbreviations -------------------------------------------------------------

def test_find_abbreviations():
    text = (
        "Eicosapentaenoic acid (EPA) lowers triglycerides. Patients (n = 40) with Raynaud "
        "phenomenon (RP) improved (p < 0.05). Brain-derived neurotrophic factor (BDNF) helps."
    )
    assert find_abbreviations(text) == {
        "EPA": "Eicosapentaenoic acid",
        "RP": "Raynaud phenomenon",
        "BDNF": "Brain-derived neurotrophic factor",
    }


def test_expand_merges_short_form_into_long_form():
    ex = Extraction(
        entities=[Entity(name="EPA", type="CHEMICAL"), Entity(name="eicosapentaenoic acid", type="OTHER"),
                  Entity(name="triglycerides", type="BIOMARKER")],
        relations=[Relation(subject="EPA", predicate="REDUCES", object="triglycerides")],
    )
    out = expand(ex, {"EPA": "Eicosapentaenoic acid"})
    (epa,) = [e for e in out.entities if e.name == "eicosapentaenoic acid"]
    assert epa.aliases == ["EPA"] and epa.type == "CHEMICAL"
    assert [e.name for e in out.entities] == ["eicosapentaenoic acid", "triglycerides"]
    assert out.relations[0].subject == "eicosapentaenoic acid"


# -- negation ---------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence, a, b, expected",
    [
        ("Fish oil reduced blood viscosity.", "Fish oil", "blood viscosity", False),
        ("Fish oil did not reduce blood viscosity.", "Fish oil", "blood viscosity", True),
        ("Fish oil had no effect on blood viscosity.", "Fish oil", "blood viscosity", True),
        ("Fish oil failed to lower blood viscosity.", "Fish oil", "blood viscosity", True),
        ("There was no association between smoking and EPA.", "smoking", "EPA", True),
        ("Although nothing else changed, fish oil reduced viscosity.", "fish oil", "viscosity", False),
    ],
)
def test_negated(sentence, a, b, expected):
    span = lambda s: (sentence.index(s), sentence.index(s) + len(s))  # noqa: E731
    assert negated(sentence, span(a), span(b)) is expected
    assert negated(sentence, span(b), span(a)) is expected


# -- GLiNER ---------------------------------------------------------------------

def test_gliner_mentions_have_offsets_and_types(fake_models):
    text = "Aspirin works. Fish oil reduces blood viscosity."
    mentions = build("entities", "gliner")(text)
    assert [(text[m.start:m.end], m.type) for m in mentions] == [
        ("Aspirin", "DRUG"), ("Fish oil", "DRUG"), ("blood viscosity", "PHYSIOLOGICAL_PROCESS"),
    ]


def test_gliner_reads_whole_sentences_a_few_at_a_time(fake_models):
    gliner, _ = fake_models
    text = "Aspirin works well here. " * 6 + "Fish oil reduces blood viscosity."
    mentions = build("entities", "gliner", max_words=10)(text)
    assert all(len(c.split()) <= 10 for c in gliner.calls)
    assert len(gliner.calls) > 1
    assert [text[m.start:m.end] for m in mentions][-2:] == ["Fish oil", "blood viscosity"]


def test_gliner_labels_from_type_codes(fake_models):
    block = build("entities", "gliner", labels=["DRUG", "cell type"])
    assert block.labels == ["drug", "cell type"]


def test_mention_entities_merge_spellings():
    ms = [Mention(text="Fish oil", start=0, end=8, type="DRUG", score=0.6),
          Mention(text="fish oil", start=20, end=28, type="CHEMICAL", score=0.5),
          Mention(text="fish oil", start=40, end=48, type="CHEMICAL", score=0.5)]
    (e,) = mention_entities(ms)
    assert (e.name, e.type, e.aliases) == ("Fish oil", "CHEMICAL", ["fish oil"])


# -- hybrid: GLiNER + LLM --------------------------------------------------------

class RelationsLLM(LLMClient):
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, prompt, system="", max_tokens=0):
        raise NotImplementedError

    def complete_structured(self, prompt, schema, system="", max_tokens=0):
        self.calls.append((prompt, schema, system))
        return self.reply


def test_llm_only_relates_given_entities():
    text = "High blood viscosity worsens Raynaud's disease in patients."
    mentions = [Mention(text="blood viscosity", start=5, end=20, type="PHYSIOLOGICAL_PROCESS"),
                Mention(text="Raynaud's disease", start=29, end=46, type="DISEASE")]
    llm = RelationsLLM(Relations(relations=[
        Relation(subject="Blood viscosity", predicate="worsens", object="Raynaud's disease", subject_qualifier="high"),
        Relation(subject="patients", predicate="HAVE", object="Raynaud's disease"),  # not a given entity
    ]))
    out = LLMExtractor(llm=llm)(text, mentions)
    prompt, schema, system = llm.calls[0]
    assert schema is Relations
    assert "<entities>\n- blood viscosity (PHYSIOLOGICAL_PROCESS)\n- Raynaud's disease (DISEASE)\n</entities>" in prompt
    assert "Entities are given" in system and "Skip statements the text denies" in system
    assert [e.name for e in out.entities] == ["blood viscosity", "Raynaud's disease"]
    assert relations(out) == {("blood viscosity", "WORSENS", "Raynaud's disease", "INCREASED", None)}


def test_llm_without_mentions_finds_entities_itself():
    llm = RelationsLLM(Extraction(entities=[Entity(name="a", type="x")], relations=[]))
    LLMExtractor(llm=llm)("text")
    assert llm.calls[0][1] is Extraction and "Entities are given" not in llm.calls[0][2]


def test_llm_skips_the_call_with_fewer_than_two_entities():
    llm = RelationsLLM(None)
    out = LLMExtractor(llm=llm)("Aspirin.", [Mention(text="Aspirin", start=0, end=7, type="DRUG")])
    assert llm.calls == [] and [e.name for e in out.entities] == ["Aspirin"]


# -- GLiREL -------------------------------------------------------------------------

def glirel_run(text, **kw):
    mentions = build("entities", "gliner")(text)
    return build("extractor", "glirel", **kw)(text, mentions)


def test_glirel_reads_subject_first_and_turns_passives(fake_models):
    out = glirel_run("Fish oil reduces blood viscosity. Raynaud's disease is caused by vasospasm.")
    assert relations(out) == {
        ("Fish oil", "REDUCES", "blood viscosity", None, None),
        ("vasospasm", "CAUSES", "Raynaud's disease", None, None),
    }


def test_glirel_skips_denied_statements(fake_models):
    assert glirel_run("Fish oil did not reduce blood viscosity.").relations == []
    assert relations(glirel_run("Fish oil did not reduce blood viscosity.", skip_negated=False))


def test_glirel_relates_neighbours_and_listed_entities_together(fake_models):
    out = glirel_run("Aspirin and clopidogrel inhibit platelet aggregation.")
    assert relations(out) == {
        ("Aspirin", "INHIBITS", "platelet aggregation", None, None),
        ("clopidogrel", "INHIBITS", "platelet aggregation", None, None),
    }
    # Without the rule, GLiREL relates every pair.
    assert len(glirel_run("Aspirin and clopidogrel inhibit platelet aggregation.", neighbours_only=False).relations) == 2
    out = glirel_run("In Raynaud's disease, fish oil reduced blood viscosity.")
    assert relations(out) == {("fish oil", "REDUCES", "blood viscosity", None, None)}


def test_glirel_qualifiers_from_states_not_verbs(fake_models):
    out = glirel_run("High blood viscosity worsens Raynaud's disease.")
    assert relations(out) == {("blood viscosity", "WORSENS", "Raynaud's disease", "INCREASED", None)}
    out = glirel_run("Statins lower LDL cholesterol.")
    assert relations(out) == {("Statins", "REDUCES", "LDL cholesterol", None, None)}


def test_glirel_only_within_a_sentence(fake_models):
    assert glirel_run("Fish oil is cheap. Blood viscosity matters.").relations == []


def test_glirel_needs_mentions(fake_models):
    with pytest.raises(ValueError, match="entities stage"):
        build("extractor", "glirel")("text")


# -- pipeline -------------------------------------------------------------------------

def test_glirel_pipeline_gets_gliner_by_default(fake_models):
    with Pipeline.from_config({"extractor": "glirel", "sink": "memory"}) as p:
        assert type(p.entities).__name__ == "GLiNEREntities"
        assert type(p.profiler).__name__ == "NoProfiler"  # no LLM to profile with
        graph = p.run({
            "a": "Eicosapentaenoic acid (EPA) reduces blood viscosity.",
            "b": "High blood viscosity worsens Raynaud's disease. EPA prevents vasospasm.",
        })
    assert relations(graph) >= {
        ("Eicosapentaenoic acid", "REDUCES", "blood viscosity", None, None),
        ("blood viscosity", "WORSENS", "Raynaud's disease", "INCREASED", None),
        # "EPA" in b is the abbreviation a defined.
        ("Eicosapentaenoic acid", "PREVENTS", "vasospasm", None, None),
    }
    assert "EPA" not in {e.name for e in graph.entities}


def test_glirel_without_entities_is_an_error(fake_models):
    with pytest.raises(ConfigError, match="entities stage"):
        Pipeline.from_config({"entities": "none", "extractor": "glirel", "sink": "memory"})
    assert check({"entities": "none", "extractor": "glirel"}) == [
        ("entities", "extractor 'glirel' needs an entity finder, e.g. gliner")
    ]
    assert check({"extractor": "glirel"}) == []


def test_ontology_types_become_gliner_labels(fake_models, tmp_path):
    from graph_extraction.core.pipeline import _with_default

    spec = _with_default("gliner", "entities", None, "labels", ["DISEASE"])
    assert spec == {"name": "gliner", "labels": ["DISEASE"]}


def test_abbreviations_can_be_switched_off(fake_models):
    with Pipeline.from_config({"extractor": "glirel", "sink": "memory", "expand_abbreviations": False}) as p:
        graph = p.run("Eicosapentaenoic acid (EPA) reduces blood viscosity. EPA prevents vasospasm.")
    assert "EPA" in {e.name for e in graph.entities}


# -- the real models (slow, downloads ~2 GB) -----------------------------------------

@pytest.mark.skipif(not os.environ.get("RUN_MODEL_TESTS"), reason="set RUN_MODEL_TESTS=1 to run the real models")
def test_real_gliner_and_glirel():
    text = "Fish oil reduces blood viscosity. High blood viscosity worsens Raynaud's disease."
    with Pipeline.from_config({"extractor": "glirel", "sink": "memory"}) as p:
        graph = p.run(text)
    assert ("fish oil", "REDUCES", "blood viscosity") in {
        (r.subject.lower(), r.predicate, r.object) for r in graph.relations
    }
