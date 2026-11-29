from graph_extraction import build
from graph_extraction.llm_clients.base import LLMClient
from graph_extraction.core.types import Extraction


def test_cleaning(fake_llm):
    ex = build("extractor", "llm", llm=fake_llm)("text")
    assert [(e.name, e.type) for e in ex.entities] == [
        ("INS", "GENE"),
        ("insulin", "PROTEIN"),
        ("pancreas", "ORGAN"),
    ]
    assert [(r.subject, r.predicate, r.object) for r in ex.relations] == [
        ("INS", "ENCODES", "insulin"),
        ("insulin", "PRODUCED_IN", "pancreas"),
    ]  # duplicate merged, dangling "blood sugar" dropped


def test_text_is_wrapped_and_rules_in_system(fake_llm):
    build("extractor", "llm", llm=fake_llm)("Hello")
    call = fake_llm.calls[0]
    assert call["prompt"] == "<text>\nHello\n</text>"
    assert "UPPER_SNAKE_CASE" in call["system"]


def test_allowed_types(fake_llm):
    ex = build(
        "extractor",
        "llm",
        llm=fake_llm,
        entity_types=["gene", "protein"],
        relation_types=["encodes"],
    )("t")
    assert {e.name: e.type for e in ex.entities}["pancreas"] == "OTHER"
    assert [r.predicate for r in ex.relations] == ["ENCODES"]
    assert "GENE, PROTEIN" in fake_llm.calls[0]["system"]


def test_llm_from_spec():
    ext = build("extractor", "llm", llm={"name": "fake"})
    assert type(ext.llm).__name__ == "FakeLLM"


class JSONLLM(LLMClient):
    def complete(self, prompt, system="", max_tokens=16000):
        return (
            '```json\n{"entities": [{"name": "A", "type": "X"}], "relations": []}\n```'
        )


def test_base_structured_fallback_strips_fences():
    out = JSONLLM().complete_structured("p", Extraction)
    assert out.entities[0].name == "A"
