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
