"""Is a statement denied? "Fish oil did not reduce blood viscosity".

A relation model that only looks at two mentions and a sentence reads that
as fish oil REDUCES blood viscosity, which would put a claim the source
rejects into the graph and from there into discovered paths. Like NegEx,
this looks for negation cues, here in the words between the two mentions
(where the verb is in "A ... B" statements) and just before the first one
("No association between A and B").
"""

import re

_CUES = re.compile(
    r"""\b(?:
        not | no | nor | neither | never | without | cannot
      | (?:did|does|do|was|were|is|are|has|have|had|could|would|will)n['’]t
      | fail(?:s|ed)?\s+to | unable\s+to
      | no\s+(?:significant\s+)?(?:effect|change|difference|association|correlation|relationship|benefit)
      | unchanged | unaffected | did\s+not\s+differ
      | absence\s+of | lack\s+of
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)

# Words before the first mention that negate the whole statement.
_LEADING = re.compile(
    r"\b(?:no|nor|neither|without|absence\s+of|lack\s+of|not)\b[^.;,]{0,40}$",
    re.IGNORECASE,
)


def negated(sentence: str, first: tuple[int, int], second: tuple[int, int]) -> bool:
    """True if the statement linking the mentions at ``first`` and
    ``second`` (character spans in ``sentence``, in either order) is
    negated."""
    (a_start, a_end), (b_start, b_end) = sorted([first, second])
    between = sentence[a_end:b_start]
    if _CUES.search(between):
        return True
    return bool(_LEADING.search(sentence[:a_start]))
