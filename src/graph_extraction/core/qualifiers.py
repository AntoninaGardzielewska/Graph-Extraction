"""Qualifiers: the state of a thing a statement depends on ("*high* blood
viscosity worsens Raynaud's"), kept apart from entity names and predicates
so the same concept is one node whatever state each source mentions.

Also the sign of a relation (does more of the subject mean more or less of
the object?), which discovery uses to say whether a path suggests an
increase or a decrease.
"""

import re

from .text import upper_snake

# Canonical qualifiers and their sign (None: no direction).
QUALIFIERS: dict[str, int | None] = {"INCREASED": 1, "DECREASED": -1, "ABNORMAL": None}

# Words that state a quantity or state, in names ("high X") or predicates
# ("ASSOCIATED_WITH_INCREASED"), mapped to a canonical qualifier.
STATE_WORDS = {
    **dict.fromkeys(
        ["high", "higher", "elevated", "increased", "raised", "excessive", "excess", "enhanced", "greater", "upregulated", "overexpressed"],
        "INCREASED",
    ),
    **dict.fromkeys(
        ["low", "lower", "reduced", "decreased", "diminished", "deficient", "depleted", "downregulated", "underexpressed"],
        "DECREASED",
    ),
    **dict.fromkeys(["abnormal", "altered", "impaired"], "ABNORMAL"),
}

# A state word followed by one of these is part of the name, not a state:
# "high density lipoprotein", "low grade glioma", "high dose therapy".
_PART_OF_NAME = {
    "density", "grade", "dose", "affinity", "risk", "molecular", "frequency",
    "resolution", "throughput", "fidelity", "output", "level", "flow",
}
# Whole names that start with a state word but are concepts of their own.
KEEP_NAMES = {"low back pain", "high blood pressure", "low blood pressure", "low birth weight", "high altitude"}
# Leftovers after the state word: "elevated levels of X" -> X.
_MEASURE = re.compile(r"^(?:levels?|concentrations?|amounts?|expression|activity)\s+of\s+", re.IGNORECASE)


def normalize_qualifier(q: str | None) -> str | None:
    """Map a free-text qualifier ("high", "Elevated") to INCREASED,
    DECREASED or ABNORMAL; unknown ones are kept in UPPER_SNAKE_CASE."""
    if not q or not q.strip():
        return None
    snake = upper_snake(q)
    if snake in QUALIFIERS:
        return snake
    return STATE_WORDS.get(q.strip().lower(), snake)


def split_name(name: str, keep: set[str] | frozenset[str] = frozenset()) -> tuple[str, str | None]:
    """``"High blood viscosity"`` -> ``("blood viscosity", "INCREASED")``.

    Names that are concepts of their own stay whole: ``keep`` and
    ``KEEP_NAMES`` (compared case-insensitively), and names where the state
    word belongs to the next one ("high density lipoprotein").
    """
    words = name.split()
    if len(words) < 2:
        return name, None
    lowered = " ".join(w.lower() for w in words)
    if lowered in KEEP_NAMES or lowered in {k.lower() for k in keep}:
        return name, None
    first = words[0].lower().strip(",")
    if first not in STATE_WORDS or words[1].lower() in _PART_OF_NAME:
        return name, None
    rest = _MEASURE.sub("", " ".join(words[1:])).strip()
    return (rest, STATE_WORDS[first]) if rest else (name, None)


# Leading adjectives that describe the subject: HIGH_WORSENS.
_SUBJECT_STATES = {"HIGH", "LOW", "ELEVATED", "EXCESSIVE"}


def split_predicate(predicate: str) -> tuple[str, str | None, str | None]:
    """``ASSOCIATED_WITH_INCREASED`` -> ``(ASSOCIATED_WITH, None, INCREASED)``;
    ``HIGH_WORSENS`` -> ``(WORSENS, INCREASED, None)``. Verbs such as
    INCREASES or REDUCES are left alone: they are the relation."""
    tokens = predicate.split("_")
    subject = object_ = None
    if len(tokens) > 1 and tokens[-1].lower() in STATE_WORDS:
        object_ = STATE_WORDS[tokens[-1].lower()]
        tokens = tokens[:-1]
    if len(tokens) > 1 and tokens[0] in _SUBJECT_STATES:
        subject = STATE_WORDS[tokens[0].lower()]
        tokens = tokens[1:]
    return "_".join(tokens), subject, object_


# Common passive predicates and their active form. "B CAUSED_BY A" points the
# arrow from effect to cause; "A CAUSES B" keeps paths and signs readable.
_ACTIVE = {
    "CAUSED": "CAUSES", "TREATED": "TREATS", "INHIBITED": "INHIBITS", "INDUCED": "INDUCES",
    "PRODUCED": "PRODUCES", "ENCODED": "ENCODES", "REGULATED": "REGULATES", "ACTIVATED": "ACTIVATES",
    "MEDIATED": "MEDIATES", "BLOCKED": "BLOCKS", "PREVENTED": "PREVENTS", "REDUCED": "REDUCES",
    "INCREASED": "INCREASES", "DECREASED": "DECREASES", "SUPPRESSED": "SUPPRESSES", "STIMULATED": "STIMULATES",
    "PROMOTED": "PROMOTES", "TRIGGERED": "TRIGGERS", "WORSENED": "WORSENS", "ALLEVIATED": "ALLEVIATES",
    "EXACERBATED": "EXACERBATES", "AFFECTED": "AFFECTS", "METABOLIZED": "METABOLIZES", "CATALYZED": "CATALYZES",
    "UPREGULATED": "UPREGULATES", "DOWNREGULATED": "DOWNREGULATES", "EXPRESSED": "EXPRESSES",
    "SECRETED": "SECRETES", "TRANSPORTED": "TRANSPORTS", "BOUND": "BINDS", "MADE": "MAKES",
}


def active_voice(predicate: str) -> tuple[str, bool]:
    """``CAUSED_BY`` -> ``(CAUSES, True)``: the active predicate, and whether
    subject and object must be swapped. Unknown passives are left alone."""
    tokens = predicate.split("_")
    if len(tokens) >= 2 and tokens[-1] == "BY":
        verb = tokens[-2]
        if verb in _ACTIVE:
            # "IS_CAUSED_BY" -> CAUSES; "SECRETED_BY" -> SECRETES.
            return _ACTIVE[verb], True
    return predicate, False


# -- signs -----------------------------------------------------------------

_POSITIVE = (
    "INCREAS", "ACTIVAT", "UPREGULAT", "INDUC", "CAUS", "PROMOT", "STIMULAT", "WORSEN",
    "ENHANC", "RAIS", "EXACERBAT", "AGGRAVAT", "TRIGGER", "ELEVAT", "AMPLIF", "POTENTIAT",
    "LEADS", "PRODUC", "RISK",
)
_NEGATIVE = (
    "REDUC", "DECREAS", "LOWER", "INHIBIT", "SUPPRESS", "DOWNREGULAT", "BLOCK", "PREVENT",
    "TREAT", "ALLEVIAT", "ATTENUAT", "IMPROV", "RELIEV", "AMELIORAT", "ANTAGONI", "DIMINISH",
    "PROTECT", "CUR", "REVERS", "COUNTERACT",
)
_ASSOCIATIVE = ("ASSOCIAT", "CORRELAT", "LINK", "RELATED")
_NEGATION = {"NOT", "NO", "NEVER", "WITHOUT"}


def predicate_sign(predicate: str) -> int | None:
    """+1 if more subject means more object (CAUSES, INCREASES, WORSENS),
    -1 if less (REDUCES, INHIBITS, TREATS), None if unsigned or negated."""
    tokens = predicate.upper().split("_")
    if _NEGATION & set(tokens):
        return None
    pos = any(t.startswith(_POSITIVE) for t in tokens)
    neg = any(t.startswith(_NEGATIVE) for t in tokens)
    if pos == neg:
        return None
    return 1 if pos else -1


# Verbs that already say which way the object changes: "X REDUCES Y" means Y
# goes down. An object qualifier on them can only repeat that (REDUCES with
# DECREASED) or contradict it. Verbs like CAUSES or LEADS_TO don't state an
# amount, so there the object qualifier carries the direction.
_CHANGES_OBJECT = (
    "INCREAS", "DECREAS", "REDUC", "LOWER", "RAIS", "ELEVAT", "DIMINISH", "UPREGULAT",
    "DOWNREGULAT", "ENHANC", "BOOST", "SUPPRESS", "INHIBIT", "DEPLET", "AMPLIF", "ATTENUAT",
)


def changes_object(predicate: str) -> bool:
    return any(t.startswith(_CHANGES_OBJECT) for t in predicate.upper().split("_"))


def redundant_object_qualifier(predicate: str, object_qualifier: str | None) -> bool:
    """True when the object qualifier only repeats the verb: REDUCES + DECREASED."""
    return (
        object_qualifier is not None
        and changes_object(predicate)
        and predicate_sign(predicate) is not None
        and QUALIFIERS.get(object_qualifier) == predicate_sign(predicate)
    )


def relation_sign(predicate: str, subject_qualifier: str | None, object_qualifier: str | None) -> int | None:
    """Sign of "more subject -> more object" for one statement.

    "High X worsens Y" is +1 (more X, more Y); "low X causes Y" is -1;
    "A associated with increased B" is +1; "X causes decreased Y" is -1.
    For verbs that already state the object's change, an object qualifier
    that repeats it is ignored ("X REDUCES decreased Y" is still -1, not +1)
    and one that contradicts it gives None. ABNORMAL or unknown qualifiers,
    and unsigned predicates without qualifiers, give None.
    """
    sign = predicate_sign(predicate)
    if sign is None:
        tokens = predicate.upper().split("_")
        if (subject_qualifier or object_qualifier) and any(t.startswith(_ASSOCIATIVE) for t in tokens):
            sign = 1
        else:
            return None
    if object_qualifier is not None and changes_object(predicate) and predicate_sign(predicate) is not None:
        if redundant_object_qualifier(predicate, object_qualifier):
            object_qualifier = None  # the verb already said it
        else:
            return None  # REDUCES with INCREASED, or ABNORMAL: no clear direction
    for q in (subject_qualifier, object_qualifier):
        if q is None:
            continue
        s = QUALIFIERS.get(q)
        if s is None:
            return None
        sign *= s
    return sign
