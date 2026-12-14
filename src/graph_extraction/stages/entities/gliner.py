import functools
import logging
from collections.abc import Sequence

from ...core.registry import register
from ...core.text import sentence_spans, upper_snake
from ...core.types import Mention
from .base import EntityRecognizer

log = logging.getLogger(__name__)

# Natural-language labels work better with GLiNER than type codes.
BIOMEDICAL_LABELS = (
    "drug",
    "chemical",
    "disease",
    "symptom",
    "gene",
    "protein",
    "cell type",
    "anatomy",
    "physiological process",
    "biomarker",
    "organism",
)


@functools.lru_cache(maxsize=4)
def load_gliner(model: str, device: str | None):
    try:
        from gliner import GLiNER
    except ImportError as e:
        raise ImportError(
            "The gliner entities block requires the 'gliner' extra: pip install graph-extraction[gliner]"
        ) from e
    m = GLiNER.from_pretrained(model)
    if device:
        m = m.to(device)
    m.eval()
    return m


def label_text(label: str) -> str:
    """``"CELL_TYPE"`` -> ``"cell type"``; natural labels stay as they are."""
    return label.replace("_", " ").lower() if label.isupper() else label


@register("entities", "gliner")
class GLiNEREntities(EntityRecognizer):
    """Find entities with GLiNER, a small local model that tags spans with
    any labels you give it (no LLM, no API).

    The text is read a few sentences at a time (GLiNER sees at most a few
    hundred words at once). Each label becomes an entity type in
    UPPER_SNAKE_CASE: "cell type" -> CELL_TYPE. Mentions are passed to the
    extractor, which then only finds the relations between them.

    Args:
        model: a GLiNER model on Hugging Face. The default is trained on
            biomedical text; ``urchade/gliner_large-v2.1`` suits general text.
        labels: entity types to look for, in words ("drug", "gene"...) or
            as type codes (DRUG). Defaults to drugs, chemicals, diseases,
            symptoms, genes, proteins, cell types, anatomy, physiological
            processes, biomarkers and organisms; with ontologies, their types.
        threshold: lowest confidence a mention needs (0-1).
        max_words: longest piece of text given to the model at once, in
            words; sentences are never split.
        device: ``"cpu"``, ``"cuda"``, ``"mps"``... (auto-detected if omitted).
    """

    requires = ("gliner",)
    extra = "gliner"

    def __init__(
        self,
        model: str = "Ihor/gliner-biomed-base-v1.0",
        labels: Sequence[str] = BIOMEDICAL_LABELS,
        threshold: float = 0.5,
        max_words: int = 200,
        device: str | None = None,
    ):
        if not labels:
            raise ValueError("gliner needs at least one label")
        self.model = load_gliner(model, device)
        self.labels = list(dict.fromkeys(label_text(label) for label in labels))
        self.threshold = threshold
        self.max_words = max_words

    def _windows(self, text: str) -> list[tuple[int, int]]:
        """Runs of whole sentences of at most ``max_words`` words."""
        windows: list[tuple[int, int]] = []
        start = end = None
        words = 0
        for s, e in sentence_spans(text):
            n = len(text[s:e].split())
            if start is not None and words + n > self.max_words:
                windows.append((start, end))
                start = None
            if start is None:
                start, words = s, 0
            end, words = e, words + n
        if start is not None:
            windows.append((start, end))
        return windows

    def __call__(self, text: str) -> list[Mention]:
        mentions = []
        for start, end in self._windows(text):
            found = self.model.predict_entities(text[start:end], self.labels, threshold=self.threshold)
            for m in found:
                mentions.append(
                    Mention(
                        text=m["text"],
                        start=start + m["start"],
                        end=start + m["end"],
                        type=upper_snake(m["label"]),
                        score=float(m["score"]),
                    )
                )
        log.debug("GLiNER found %d mentions", len(mentions))
        return mentions
