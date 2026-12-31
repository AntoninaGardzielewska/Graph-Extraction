"""Keep study details out of the graph.

"200 patients", "double-blind", "p < 0.05" or "the control group" describe
the study, not the biology: they belong in the source's parameters (see
``sources.py``), and a node "200" linked to "patients" helps nobody. The
extractor's prompt asks the model not to emit them; ``route`` catches what
it still does. "patients with X" keeps X, the condition, as the entity.
"""

import re

# Generic study roles and design words, never entities of their own.
_ROLES = {
    "patient", "patients", "participant", "participants", "subject", "subjects", "volunteer",
    "volunteers", "individual", "individuals", "people", "person", "persons", "case", "cases",
    "control", "controls", "control group", "control groups", "placebo", "placebo group",
    "treatment group", "intervention group", "experimental group", "study group", "group", "groups",
    "cohort", "the cohort", "study", "the study", "this study", "trial", "the trial", "this trial",
    "clinical trial", "randomized controlled trial", "randomised controlled trial", "rct",
    "double blind", "single blind", "double blind trial", "placebo controlled", "randomization",
    "randomisation", "baseline", "follow up", "sample", "samples", "the sample", "population",
    "the population", "study population", "authors", "researchers", "investigators",
}

# Bare quantities and statistics: "200", "45%", "p < 0.05", "95% CI", "OR 1.3".
_QUANTITY = re.compile(
    r"""^(
        [\d.,\s]+%?                                   # 200, 1,240, 45%
      | p\s*[<>=≤≥]\s*[\d.]+                          # p < 0.05
      | p[\s-]?value.*                                # p-value ...
      | \d+(\.\d+)?\s*%\s*(ci|confidence\ interval).* # 95% CI ...
      | (or|hr|rr|ci)\s*[\d.(].*                       # OR 1.3, HR 0.8 (0.7-0.9)
      | [<>≤≥±~]\s*[\d.]+.*                           # > 50
    )$""",
    re.IGNORECASE | re.VERBOSE,
)

# A count of subjects or a span of time: "200 patients", "12 weeks", "3 mg".
_COUNT = re.compile(
    r"^[\d.,]+\s*(-|to|–)?\s*[\d.,]*\s*("
    r"patients?|participants?|subjects?|volunteers?|individuals?|people|persons?|adults?|children|"
    r"women|men|mice|rats|animals?|samples?|cases?|controls?|cells?|replicates?|"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"mg|g|kg|µg|ug|ng|ml|l|mmol|µm|um|nm|mm|%"
    r")\b.*$",
    re.IGNORECASE,
)

# "patients with Raynaud's disease" -> "Raynaud's disease".
_WITH = re.compile(
    r"^(?:(?:adult|elderly|young|older|pediatric|paediatric)\s+)?"
    r"(?:patients?|people|persons?|individuals?|subjects?|participants?|adults?|children|women|men|"
    r"mice|rats|animals?|cases?)\s+(?:with|having|suffering\s+from|diagnosed\s+with)\s+(.+)$",
    re.IGNORECASE,
)


def _plain(name: str) -> str:
    return " ".join(re.sub(r"[^\w%<>=.,]+", " ", name.casefold()).split())


def route(name: str) -> str | None:
    """The name to keep in the graph: ``None`` drops a study detail,
    "patients with X" becomes "X", and anything else stays as it is."""
    stripped = name.strip()
    if m := _WITH.match(stripped):
        return m.group(1).strip()
    plain = _plain(stripped)
    if plain in _ROLES or plain.removeprefix("the ") in _ROLES:
        return None
    if _QUANTITY.match(stripped) or _COUNT.match(stripped):
        return None
    return stripped
