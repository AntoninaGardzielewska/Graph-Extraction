import pytest

from graph_extraction import Entity, Extraction, Relation, register
from graph_extraction.llm_clients.base import LLMClient


@register("llm", "fake")
class FakeLLM(LLMClient):
    """Returns a canned extraction and records what it was asked."""

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.calls: list[dict] = []

    def complete(self, prompt, system="", max_tokens=16000):
        self.calls.append({"prompt": prompt, "system": system})
        return self.reply or ""

    def complete_structured(self, prompt, schema, system="", max_tokens=16000):
        if self.reply is not None:  # exercise the base-class JSON fallback
            return super().complete_structured(prompt, schema, system, max_tokens)
        self.calls.append({"prompt": prompt, "system": system})
        return Extraction(
            entities=[
                Entity(name="INS", type="Gene"),
                Entity(name="insulin", type="protein"),
                Entity(name="insulin", type="PROTEIN"),  # duplicate
                Entity(name="pancreas", type="organ"),
            ],
            relations=[
                Relation(subject="INS", predicate="encodes", object="insulin"),
                Relation(subject="INS", predicate="ENCODES", object="insulin"),  # duplicate
                Relation(subject="insulin", predicate="produced in", object="pancreas"),
                Relation(subject="insulin", predicate="LOWERS", object="blood sugar"),  # dangling
            ],
        )


@pytest.fixture
def fake_llm():
    return FakeLLM()
