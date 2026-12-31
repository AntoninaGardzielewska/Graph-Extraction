import logging

from ...core.registry import Spec, build_spec, register
from ...core.text import PARAGRAPH_BREAK, SENTENCE_BREAK
from ...embedders.base import Embedder
from .base import Chunker

log = logging.getLogger(__name__)


@register("chunker", "semantic")
class SemanticChunker(Chunker):
    """Split where the topic changes, judged by sentence embeddings.

    Every sentence is embedded once. At each gap between two sentences, the
    mean embedding of the block before it (the sentence plus ``window``
    earlier ones) is compared with the block after it, as in TextTiling;
    blocks smooth out short sentences without blurring the boundary itself.
    A chunk ends at a gap whose cosine distance is a breakpoint:

    - by default: the distance is more than ``breakpoint_std`` standard
      deviations above this document's mean distance (adapts to each text
      and to how many topics it has);
    - with ``breakpoint_percentile``: the distance is in the top
      ``100 - breakpoint_percentile`` percent of this document's distances
      (a fixed share of gaps, which suits long texts better than short ones);
    - with ``threshold``: the similarity is below it, the same cut-off for
      every text (values depend on the embedding model).

    Size limits are applied afterwards: a chunk longer than ``max_chars`` is
    cut at its largest internal distance (recursively), and a chunk shorter
    than ``min_chars`` is merged into a neighbour when the result fits.
    Sentences longer than ``max_chars`` are cut at ``max_chars``.

    Args:
        embedder: an ``Embedder`` or an embedder spec. Defaults to
            ``sentence_transformers`` (a general-purpose model suits topic
            shifts better than a name model like SapBERT).
        breakpoint_std: split where the distance exceeds mean + this many
            standard deviations (the default rule).
        breakpoint_percentile: split above this percentile of distances
            instead.
        threshold: split where the similarity is below this instead; overrides
            both rules above.
        window: extra sentences in the block on each side of a gap (0 compares
            just the two adjacent sentences).
        max_chars: hard upper bound on chunk length.
        min_chars: chunks shorter than this are merged into a neighbour.
    """

    requires = ("numpy", "sentence_transformers")  # the default embedder
    extra = "embeddings"

    def __init__(
        self,
        embedder: Embedder | Spec | None = None,
        breakpoint_std: float = 1.0,
        breakpoint_percentile: float | None = None,
        threshold: float | None = None,
        window: int = 1,
        max_chars: int = 4000,
        min_chars: int = 100,
    ):
        if breakpoint_percentile is not None and not 0 <= breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be between 0 and 100")
        if window < 0:
            raise ValueError("window must be >= 0")
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        if not 0 <= min_chars <= max_chars:
            raise ValueError("min_chars must be between 0 and max_chars")
        self.embedder = (
            embedder
            if isinstance(embedder, Embedder)
            else build_spec("embedder", embedder, default="sentence_transformers")
        )
        self.breakpoint_std = breakpoint_std
        self.breakpoint_percentile = breakpoint_percentile
        self.threshold = threshold
        self.window = window
        self.max_chars = max_chars
        self.min_chars = min_chars

    def _sentences(self, text: str) -> list[tuple[str, int]]:
        """Sentences with their paragraph number; over-long ones are cut."""
        out = []
        for p, para in enumerate(PARAGRAPH_BREAK.split(text)):
            for sent in SENTENCE_BREAK.split(para.strip()):
                sent = sent.strip()
                while len(sent) > self.max_chars:
                    out.append((sent[: self.max_chars], p))
                    sent = sent[self.max_chars :].strip()
                if sent:
                    out.append((sent, p))
        return out

    def distances(self, sentences: list[str]) -> list[float]:
        """Cosine distance at each gap between the blocks before and after it."""
        import numpy as np

        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

        vecs = unit(np.asarray(self.embedder.embed(sentences), dtype=float))
        w, n = self.window, len(sentences)
        out = []
        for i in range(n - 1):  # gap i: between sentence i and i + 1
            before = unit(vecs[max(0, i - w) : i + 1].mean(axis=0))
            after = unit(vecs[i + 1 : min(n, i + 2 + w)].mean(axis=0))
            out.append(float(1 - before @ after))
        return out

    def _breaks(self, dist: list[float]) -> set[int]:
        """Gap indices to split at (gap i lies between sentence i and i+1)."""
        import numpy as np

        if self.threshold is not None:
            cut = 1 - self.threshold
        elif self.breakpoint_percentile is not None:
            cut = float(np.percentile(dist, self.breakpoint_percentile))
        else:
            cut = float(np.mean(dist) + self.breakpoint_std * np.std(dist))
        return {i for i, d in enumerate(dist) if d > cut}

    def __call__(self, text: str) -> list[str]:
        sents = self._sentences(text)
        if not sents:
            return []
        if len(sents) == 1:
            return [sents[0][0]]
        dist = self.distances([s for s, _ in sents])

        # Segments as [start, end) sentence ranges.
        cuts = sorted(self._breaks(dist))
        bounds = [0, *(i + 1 for i in cuts), len(sents)]
        segments = [(a, b) for a, b in zip(bounds, bounds[1:]) if a < b]
        segments = [s for seg in segments for s in self._fit(seg, sents, dist)]
        segments = self._merge_small(segments, sents, dist)
        log.info("Semantic chunker: %d sentences -> %d chunks", len(sents), len(segments))
        return [self._join(sents[a:b]) for a, b in segments]

    def _length(self, seg: tuple[int, int], sents) -> int:
        return len(self._join(sents[seg[0] : seg[1]]))

    def _fit(self, seg: tuple[int, int], sents, dist) -> list[tuple[int, int]]:
        """Cut a segment over ``max_chars`` at its largest internal distance."""
        a, b = seg
        if b - a <= 1 or self._length(seg, sents) <= self.max_chars:
            return [seg]
        gap = max(range(a, b - 1), key=lambda i: dist[i])
        return self._fit((a, gap + 1), sents, dist) + self._fit((gap + 1, b), sents, dist)

    def _merge_small(self, segments, sents, dist) -> list[tuple[int, int]]:
        """Merge chunks under ``min_chars`` into the more similar neighbour."""
        segments = list(segments)
        i = 0
        while i < len(segments) and len(segments) > 1:
            seg = segments[i]
            if self._length(seg, sents) >= self.min_chars:
                i += 1
                continue
            # Candidate neighbours, most similar (smallest boundary distance) first.
            options = []
            if i > 0:
                options.append((dist[seg[0] - 1], i - 1))
            if i < len(segments) - 1:
                options.append((dist[seg[1] - 1], i + 1))
            for _, j in sorted(options):
                lo, hi = sorted((i, j))
                merged = (segments[lo][0], segments[hi][1])
                if self._length(merged, sents) <= self.max_chars:
                    segments[lo : hi + 1] = [merged]
                    i = lo  # the merged chunk may still be small
                    break
            else:
                i += 1
        return segments

    @staticmethod
    def _join(sents: list[tuple[str, int]]) -> str:
        """Sentences of one paragraph joined by spaces, paragraphs by blank lines."""
        out = ""
        prev = None
        for sent, para in sents:
            if prev is None:
                out = sent
            else:
                out += (" " if para == prev else "\n\n") + sent
            prev = para
        return out
