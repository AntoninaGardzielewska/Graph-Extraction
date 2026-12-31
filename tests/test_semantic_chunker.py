import numpy as np
import pytest

from graph_extraction import Embedder, Pipeline
from graph_extraction.stages.chunker.semantic import SemanticChunker

TOPICS = {"gene": [1, 0, 0], "weather": [0, 1, 0], "football": [0, 0, 1]}


class TopicEmbedder(Embedder):
    """Adds a topic's vector for every occurrence of its word, so topics are
    easy to tell apart and a sentence can lean towards one topic."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            v = np.array([0.01, 0.01, 0.01]) + sum(t.lower().count(k) * np.array(vec, float) for k, vec in TOPICS.items())
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


GENES = "The gene TP53 is a tumour suppressor. Each gene has two copies. A mutated gene can cause cancer."
WEATHER = "The weather was cold today. Tomorrow the weather turns warm. Weather changes quickly in spring."


def chunker(**kw):
    kw.setdefault("window", 0)
    kw.setdefault("min_chars", 0)
    return SemanticChunker(embedder=TopicEmbedder(), **kw)


def words(texts):
    return " ".join(texts).split()


def test_splits_at_topic_change_with_default_std_rule():
    assert chunker()(f"{GENES} {WEATHER}") == [GENES, WEATHER]


def test_std_rule_finds_every_boundary_in_a_short_text():
    football = "Football is played by two teams. A football match lasts ninety minutes."
    chunks = chunker()(f"{GENES} {WEATHER} {football}")
    assert chunks == [GENES, WEATHER, football]
    # The top 10% of 7 gaps can't hold both breaks; the std rule finds both.
    assert len(chunker(breakpoint_percentile=90)(f"{GENES} {WEATHER} {football}")) < 3


def test_splits_with_percentile():
    assert chunker(breakpoint_percentile=90)(f"{GENES} {WEATHER}") == [GENES, WEATHER]


def test_splits_with_absolute_threshold():
    text = f"{GENES} {WEATHER}"
    assert chunker(threshold=0.5)(text) == [GENES, WEATHER]
    assert chunker(threshold=0.0)(text) == [text]  # never below 0 similarity here


def test_window_smooths_but_keeps_the_break():
    chunks = chunker(window=1, breakpoint_percentile=80)(f"{GENES} {WEATHER}")
    assert len(chunks) == 2 and words(chunks) == words([GENES, WEATHER])


def test_max_chars_cuts_at_largest_internal_distance():
    text = f"{GENES} {WEATHER}"
    # Percentile 100 means no breakpoints, so only max_chars forces a cut.
    chunks = chunker(breakpoint_percentile=100, max_chars=len(GENES) + 5)(text)
    assert chunks == [GENES, WEATHER]
    small = chunker(breakpoint_percentile=100, max_chars=60)(text)
    assert all(len(c) <= 60 for c in small)
    assert words(small) == words([text])


def test_small_chunks_merge_into_more_similar_neighbour():
    # The short middle sentence is mostly about weather (2 x weather, 1 x gene),
    # so after splitting on both sides it joins the weather chunk, not genes.
    short = "Weather, weather and a gene."
    chunks = chunker(threshold=0.95, min_chars=40)(f"{GENES} {short} {WEATHER}")
    assert chunks == [GENES, f"{short} {WEATHER}"]


def test_merge_respects_max_chars():
    text = f"{GENES} Football."
    chunks = chunker(threshold=0.5, min_chars=50, max_chars=len(GENES) + 2)(text)
    assert chunks == [GENES, "Football."]  # too long to merge, so it stays small


def test_long_sentence_is_cut():
    long = "gene " * 50
    chunks = chunker(max_chars=40)(long.strip() + ".")
    assert all(len(c) <= 40 for c in chunks)
    assert "".join(chunks).replace(" ", "") == (long.strip() + ".").replace(" ", "")


def test_paragraphs_are_kept():
    chunks = chunker(threshold=0.0)(f"{GENES}\n\n{GENES}")
    assert chunks == [f"{GENES}\n\n{GENES}"]


def test_short_input_skips_embedding():
    c = chunker()
    assert c("") == [] and c("   \n\n ") == []
    assert c("One sentence only.") == ["One sentence only."]
    assert c.embedder.calls == 0


@pytest.mark.parametrize("kw", [{"breakpoint_percentile": 101}, {"window": -1}, {"max_chars": 0}, {"min_chars": 10, "max_chars": 5}])
def test_bad_params(kw):
    with pytest.raises(ValueError):
        SemanticChunker(embedder=TopicEmbedder(), **kw)


def test_from_config():
    p = Pipeline.from_config({
        "chunker": {"name": "semantic", "embedder": "fake", "max_chars": 500, "min_chars": 0},
        "extractor": {"name": "llm", "llm": "fake"},
        "sink": "networkx",
    })
    assert isinstance(p.chunker, SemanticChunker) and p.chunker.max_chars == 500
    assert set(p.run(f"{GENES} {WEATHER}").nodes) == {"INS", "insulin", "pancreas"}
