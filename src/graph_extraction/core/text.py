"""Small text helpers shared by stages."""

import re

PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split on paragraph breaks and sentence-final punctuation."""
    out = []
    for para in PARAGRAPH_BREAK.split(text):
        out.extend(s.strip() for s in SENTENCE_BREAK.split(para.strip()) if s.strip())
    return out


def upper_snake(s: str) -> str:
    """``"produced in"`` -> ``"PRODUCED_IN"``."""
    return re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_").upper()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each sentence in ``text``, split as
    ``split_sentences`` does, so ``text[start:end]`` is the sentence."""
    spans = []
    pos = 0
    for para in PARAGRAPH_BREAK.split(text):
        base = text.index(para, pos)
        pos = base + len(para)
        start = 0
        for m in [*SENTENCE_BREAK.finditer(para), None]:
            end = m.start() if m else len(para)
            piece = para[start:end]
            if piece.strip():
                lead = len(piece) - len(piece.lstrip())
                spans.append((base + start + lead, base + start + len(piece.rstrip())))
            if m:
                start = m.end()
    return spans
