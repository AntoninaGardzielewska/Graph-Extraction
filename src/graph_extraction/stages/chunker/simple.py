from ...core.registry import register
from ...core.text import PARAGRAPH_BREAK, SENTENCE_BREAK
from .base import Chunker


@register("chunker", "none")
class NoChunker(Chunker):
    """Send the whole text in one call."""

    def __call__(self, text: str) -> list[str]:
        return [text]


@register("chunker", "paragraphs")
class ParagraphChunker(Chunker):
    """Pack whole paragraphs into chunks of at most ``max_chars``.

    Paragraphs longer than ``max_chars`` are split at sentence boundaries,
    and as a last resort at ``max_chars``.

    Args:
        max_chars: longest chunk, in characters.
    """

    def __init__(self, max_chars: int = 4000):
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars

    def _pieces(self, text: str) -> list[str]:
        out = []
        for para in PARAGRAPH_BREAK.split(text):
            para = para.strip()
            if not para:
                continue
            if len(para) <= self.max_chars:
                out.append(para)
                continue
            for sent in SENTENCE_BREAK.split(para):
                while len(sent) > self.max_chars:
                    out.append(sent[: self.max_chars])
                    sent = sent[self.max_chars :]
                if sent:
                    out.append(sent)
        return out

    def __call__(self, text: str) -> list[str]:
        chunks: list[str] = []
        current = ""
        for piece in self._pieces(text):
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) <= self.max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = piece
        if current:
            chunks.append(current)
        return chunks
