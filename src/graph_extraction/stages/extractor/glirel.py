import functools
import logging
import re
from collections.abc import Sequence
from pathlib import Path

from ...core.cleanup import Cleanup
from ...core.negation import negated
from ...core.qualifiers import STATE_WORDS
from ...core.registry import register
from ...core.text import sentence_spans, upper_snake
from ...core.types import Extraction, Mention, Relation
from .base import Extractor, mention_entities

log = logging.getLogger(__name__)

BIOMEDICAL_RELATIONS = (
    "TREATS",
    "CAUSES",
    "PREVENTS",
    "INCREASES",
    "REDUCES",
    "INHIBITS",
    "ACTIVATES",
    "WORSENS",
    "ASSOCIATED_WITH",
)

# GLiREL's own tokenizer, so token positions line up with what it expects.
_TOKEN = re.compile(r"\w+(?:[-_]\w+)*|\S")
# "A is caused by B": the subject comes second.
_PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?\w+(?:ed|en)\s+by\b", re.IGNORECASE
)
# "A and B", "A, B": listed together, nothing said about how they relate.
_LISTED = re.compile(r"^\s*(?:,|;|/|and|or|,\s*and|,\s*or|as\s+well\s+as)?\s*$", re.IGNORECASE)
# "A and B inhibit C": A and B play the same part. (A comma alone may end a
# clause instead: "In patients with X, Y reduced Z".)
_JOINED = re.compile(r"^\s*(?:/|and|or|,\s*and|,\s*or|as\s+well\s+as)\s*$", re.IGNORECASE)


@functools.lru_cache(maxsize=2)
def load_glirel(model: str, device: str | None):
    try:
        from glirel import GLiREL
    except ImportError as e:
        raise ImportError(
            "The glirel extractor requires the 'gliner' extra: pip install graph-extraction[gliner]"
        ) from e
    path = Path(model)
    if not path.exists():
        # GLiREL's loader passes arguments newer huggingface_hub versions
        # reject, so fetch the files first and load from the folder.
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model, allow_patterns=["pytorch_model.bin", "glirel_config.json"]))
    m = GLiREL._from_pretrained(
        model_id=str(path),
        revision=None,
        cache_dir=None,
        force_download=False,
        proxies=None,
        resume_download=False,
        local_files_only=True,
        token=None,
        map_location=device or "cpu",
    )
    m.eval()
    return m


def _state_before(sentence: str, start: int, ends: set[int]) -> str | None:
    """INCREASED for "high <mention>", DECREASED for "low <mention>"...
    but not when the word is the verb after another mention ("statins
    lower LDL"): ``ends`` are where the sentence's mentions end."""
    m = re.search(r"(\S+)\s+$", sentence[:start])
    if not m:
        return None
    state = STATE_WORDS.get(m.group(1).lower().strip(",("))
    if state and sentence[: m.start()].rstrip() and len(sentence[: m.start()].rstrip()) in ends:
        return None
    return state


@register("extractor", "glirel")
class GLiRELExtractor(Extractor):
    """Find relations with GLiREL, a small local model, between the entities
    an entities stage (GLiNER) found. No LLM, no API.

    GLiREL reads one sentence at a time, so it only finds relations between
    entities in the same sentence. It scores how well each predicate fits a
    pair but hardly tells the two directions apart, so rules decide the
    rest:

    - direction: the entity named first is the subject, unless the sentence
      is passive between them ("A is caused by B");
    - denied statements are skipped ("A did not reduce B");
    - entities merely listed together ("A and B") are not related;
    - with ``neighbours_only``, only neighbouring entities are related
      (GLiREL's scores pick the wrong pair otherwise); entities listed
      together count as one, so "A and B inhibit C" relates both to C;
    - a state word before an entity becomes a qualifier ("high A").

    Each pair keeps its best predicate. Then the same cleanup as the LLM
    extractor's runs (study details, qualifiers, duplicates).

    Args:
        model: a GLiREL model on Hugging Face (or a local folder).
        relation_types: predicates to choose from, in UPPER_SNAKE_CASE. The
            model reads them as words ("ASSOCIATED_WITH" -> "associated
            with"), so plain verbs work best.
        threshold: lowest score a relation needs (0-1). GLiREL's scores run
            low; raise it for fewer, surer relations.
        skip_negated: skip statements the sentence denies.
        neighbours_only: only relate entities next to each other in the
            sentence. Misses "A lowers B and prevents C" (A to C) but keeps
            GLiREL from relating everything in a long sentence.
        split_qualifiers: move states in names into qualifiers, as in the
            LLM extractor.
        keep_names: names never split ("high-grade glioma").
        drop_study_details: drop entities that describe the study.
        device: ``"cpu"``, ``"cuda"``, ``"mps"``...
    """

    needs_mentions = True
    requires = ("glirel",)
    extra = "gliner"

    def __init__(
        self,
        model: str = "jackboyla/glirel-large-v0",
        relation_types: Sequence[str] = BIOMEDICAL_RELATIONS,
        threshold: float = 0.1,
        skip_negated: bool = True,
        neighbours_only: bool = True,
        split_qualifiers: bool = True,
        keep_names: Sequence[str] = (),
        drop_study_details: bool = True,
        device: str | None = None,
    ):
        if not relation_types:
            raise ValueError("glirel needs at least one relation type")
        self.model = load_glirel(model, device)
        self.relation_types = [upper_snake(t) for t in relation_types]
        self.labels = {t.replace("_", " ").lower(): t for t in self.relation_types}
        self.threshold = threshold
        self.skip_negated = skip_negated
        self.neighbours_only = neighbours_only
        self.cleanup = Cleanup(
            relation_types=self.relation_types,
            split_qualifiers=split_qualifiers,
            keep_names=frozenset(keep_names),
            drop_study_details=drop_study_details,
        )

    def __call__(self, text: str, mentions: list[Mention] | None = None) -> Extraction:
        if mentions is None:
            raise ValueError("The glirel extractor needs an entities stage (e.g. entities: gliner)")
        entities = mention_entities(mentions)
        relations = []
        for start, end in sentence_spans(text):
            inside = [m for m in mentions if m.start >= start and m.end <= end]
            if len(inside) >= 2:
                relations += self._sentence(text[start:end], start, inside)
        return self.cleanup(Extraction(entities=entities, relations=relations))

    def _sentence(self, sentence: str, offset: int, mentions: list[Mention]) -> list[Relation]:
        tokens = [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(sentence)]
        spans: list[tuple[Mention, int, int]] = []  # mention, first and last token
        for m in mentions:
            s, e = m.start - offset, m.end - offset
            inside = [i for i, (_, a, b) in enumerate(tokens) if a >= s and b <= e]
            if inside:
                spans.append((m, inside[0], inside[-1]))
        if len(spans) < 2:
            return []
        ner = [[first, last, m.type, m.text] for m, first, last in spans]
        found = self.model.predict_relations(
            [t for t, _, _ in tokens], list(self.labels), threshold=self.threshold, ner=ner, top_k=1
        )
        by_start = {first: (m, first) for m, first, _ in spans}
        # Entities listed together ("A and B") form one group; neighbours
        # are entities in consecutive groups.
        group: dict[int, int] = {}
        previous = None
        for m, first, _ in sorted(spans, key=lambda x: x[1]):
            listed = previous is not None and _JOINED.match(sentence[previous.end - offset : m.start - offset])
            group[first] = group[previous_first] + (0 if listed else 1) if previous is not None else 0
            previous, previous_first = m, first
        ends = {m.end - offset for m, _, _ in spans}

        # Best (score, predicate) for each pair, whichever way GLiREL put it.
        best: dict[tuple[int, int], tuple[float, str]] = {}
        for r in found:
            a, b = r["head_pos"][0], r["tail_pos"][0]
            if a not in by_start or b not in by_start or a == b:
                continue
            pair = (min(a, b), max(a, b))
            if self.neighbours_only and group[pair[1]] - group[pair[0]] != 1:
                continue
            if pair not in best or r["score"] > best[pair][0]:
                best[pair] = (r["score"], self.labels.get(r["label"], upper_snake(r["label"])))

        out = []
        for (a, b), (score, predicate) in best.items():
            first, second = by_start[a][0], by_start[b][0]
            first_span = (first.start - offset, first.end - offset)
            second_span = (second.start - offset, second.end - offset)
            between = sentence[first_span[1] : second_span[0]]
            if _LISTED.match(between):
                continue
            if self.skip_negated and negated(sentence, first_span, second_span):
                log.info("Skipping denied statement: %s ... %s in %r", first.text, second.text, sentence)
                continue
            subject, object_ = (second, first) if _PASSIVE.search(between) else (first, second)
            out.append(
                Relation(
                    subject=subject.text.strip(),
                    predicate=predicate,
                    object=object_.text.strip(),
                    subject_qualifier=_state_before(sentence, subject.start - offset, ends),
                    object_qualifier=_state_before(sentence, object_.start - offset, ends),
                )
            )
        return out
