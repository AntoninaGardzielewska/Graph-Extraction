"""Abbreviations defined in a text: "eicosapentaenoic acid (EPA)".

``find_abbreviations`` is the Schwartz & Hearst (2003) algorithm: a short
form in parentheses, and the shortest run of words before it whose letters
contain the short form's characters in order, the first one starting a
word. ``expand`` renames entities named by a short form to their long form,
keeping the short form as an alias, so "EPA" later in the text (or in
another chunk) is the same node as "eicosapentaenoic acid".
"""

import re

from .text import split_sentences
from .types import Entity, Extraction

_PAREN = re.compile(r"\(([^()]+)\)")


def _short_form(candidate: str) -> bool:
    words = candidate.split()
    return (
        2 <= len(candidate) <= 10
        and len(words) <= 2
        and candidate[0].isalnum()
        and any(c.isalpha() for c in candidate)
    )


def _long_form(short: str, before: str) -> str | None:
    """The shortest end of ``before`` that ``short`` abbreviates, or None."""
    words = before.split()
    limit = min(len(short) + 5, len(short) * 2)
    words = words[-limit:]
    text = " ".join(words)
    s, t = len(short) - 1, len(text) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        # The first character of the short form must start a word.
        while t >= 0 and (
            text[t].lower() != c or (s == 0 and t > 0 and text[t - 1].isalnum())
        ):
            t -= 1
        if t < 0:
            return None
        s -= 1
        t -= 1
    start = text.rfind(" ", 0, t + 1) + 1
    long = text[start:].strip(" ,;:")
    if len(long) <= len(short) or short.lower() in long.lower().split():
        return None
    return long


def find_abbreviations(text: str) -> dict[str, str]:
    """``{short form: long form}`` for every definition in ``text``; the
    first definition of a short form wins."""
    out: dict[str, str] = {}
    for sentence in split_sentences(text):
        for m in _PAREN.finditer(sentence):
            short = m.group(1).strip()
            if not _short_form(short) or short in out:
                continue
            long = _long_form(short, sentence[: m.start()])
            if long:
                out[short] = long
    return out


def expand(ex: Extraction, abbreviations: dict[str, str]) -> Extraction:
    """Rename entities named by a short form to its long form (the short
    form becomes an alias), merging with an entity already named so."""
    if not abbreviations:
        return ex
    by_lower = {e.name.lower(): e for e in ex.entities}
    renamed: dict[str, str] = {}
    entities: dict[str, Entity] = {}
    for e in ex.entities:
        long = abbreviations.get(e.name)
        if long is None:
            entities.setdefault(e.name, e)
            continue
        target = by_lower.get(long.lower())
        name = target.name if target is not None else long
        renamed[e.name] = name
        kept = entities.get(name) or target or Entity(name=name, type=e.type, sources=list(e.sources))
        entities[name] = kept
        for alias in (e.name, *e.aliases):
            if alias != name and alias not in kept.aliases:
                kept.aliases.append(alias)
        if kept.type == "OTHER":
            kept.type = e.type
        kept.id = kept.id or e.id
    relations = []
    for r in ex.relations:
        subject, object_ = renamed.get(r.subject, r.subject), renamed.get(r.object, r.object)
        if subject != object_:
            relations.append(r.model_copy(update={"subject": subject, "object": object_}))
    return Extraction(entities=list(entities.values()), relations=relations, sources=ex.sources)
