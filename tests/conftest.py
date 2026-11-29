import zlib

import numpy as np
import pytest

from graph_extraction import Embedder, Entity, Extraction, Relation, register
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
                Relation(
                    subject="INS", predicate="ENCODES", object="insulin"
                ),  # duplicate
                Relation(subject="insulin", predicate="produced in", object="pancreas"),
                Relation(
                    subject="insulin", predicate="LOWERS", object="blood sugar"
                ),  # dangling
            ],
        )


@pytest.fixture
def fake_llm():
    return FakeLLM()


@register("embedder", "fake")
class FakeEmbedder(Embedder):
    """Deterministic vectors keyed by entity name (the text before ':').

    Names in ``table`` get the given vector; others a pseudo-random one, so
    unrelated names are nearly orthogonal.
    """

    DIM = 32

    def __init__(self, table: dict[str, list[float]] | None = None):
        self.table = table or {}

    def _vec(self, text: str):
        key = text.split(":", 1)[0]
        if key in self.table:
            v = np.zeros(self.DIM)
            v[: len(self.table[key])] = self.table[key]
        else:
            v = np.random.default_rng(zlib.crc32(key.encode())).standard_normal(
                self.DIM
            )
        return v / np.linalg.norm(v)

    def embed(self, texts):
        return np.stack([self._vec(t) for t in texts])
