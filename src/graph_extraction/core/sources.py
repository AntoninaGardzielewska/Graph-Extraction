"""Sources and their study parameters.

Every input text is a source. A profiler reads it once and fills in a
``StudyProfile`` (design, sample size, blinding...); those parameters stay
with the source and never become graph nodes. Relations and entities only
carry the names of the sources that state them, and a source's ``score``
says how much its evidence weighs when sources disagree.
"""

import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

Design = Literal[
    "meta_analysis", "systematic_review", "rct", "cohort", "case_control", "cross_sectional",
    "case_series", "case_report", "animal", "in_vitro", "narrative_review", "textbook", "other",
]

# Designs that need no quote: they describe what kind of text it is, not a claim.
_NO_QUOTE_DESIGNS = {"other", "textbook", "narrative_review"}


def _q(what: str) -> Any:
    return Field(default=None, description=f"Exact words from the text that state the {what}; null if not stated.")


class Extra(BaseModel):
    name: str = Field(description="What the parameter is, e.g. follow-up, dropout rate, p-value of the main outcome.")
    value: str = Field(description="Its value as written, e.g. 2 years, 12%, p < 0.05.")
    quote: str = Field(description="Exact words from the text that state it.")


class StudyProfile(BaseModel):
    """Parameters of the study or experiment a text reports. Field
    descriptions are part of the schema the LLM fills in."""

    design: Design = Field(
        default="other",
        description=(
            "Kind of source: meta_analysis, systematic_review, rct (randomised controlled trial), cohort, "
            "case_control, cross_sectional, case_series, case_report, animal (animal experiment), in_vitro "
            "(cells, tissues, biochemistry), narrative_review, textbook (textbook or general explanation), "
            "or other."
        ),
    )
    design_quote: str | None = _q("design (e.g. 'randomized, double-blind trial')")
    sample_size: int | None = Field(default=None, description="Number of participants, animals or samples studied in total; null if not stated.")
    sample_size_quote: str | None = _q("sample size")
    control_size: int | None = Field(default=None, description="Size of the control or placebo group; null if not stated.")
    control_size_quote: str | None = _q("control group size")
    species: str | None = Field(default=None, description="Organism studied, e.g. human, mouse, rat; null if not stated.")
    species_quote: str | None = _q("species")
    population: str | None = Field(default=None, description="Who or what was studied, e.g. 'adults with type 2 diabetes', 'HeLa cells'.")
    population_quote: str | None = _q("population")
    randomized: bool | None = Field(default=None, description="Were subjects randomly assigned to groups? null if not stated.")
    randomized_quote: str | None = _q("randomisation")
    blinding: Literal["none", "single", "double"] | None = Field(default=None, description="Blinding: none, single or double; null if not stated.")
    blinding_quote: str | None = _q("blinding")
    controlled: bool | None = Field(default=None, description="Was there a control, placebo or comparison group? null if not stated.")
    controlled_quote: str | None = _q("control group")
    duration: str | None = Field(default=None, description="How long the study or treatment lasted, e.g. '12 weeks'.")
    duration_quote: str | None = _q("duration")
    year: int | None = Field(default=None, description="Year the study was published or carried out; null if not stated.")
    year_quote: str | None = _q("year")
    cell_line: str | None = Field(default=None, description="Cell line used in a lab experiment, e.g. HEK293.")
    cell_line_quote: str | None = _q("cell line")
    replicates: int | None = Field(default=None, description="Number of experimental replicates; null if not stated.")
    replicates_quote: str | None = _q("number of replicates")
    dose: str | None = Field(default=None, description="Dose or concentration given, e.g. '2 g/day', '10 µM'.")
    dose_quote: str | None = _q("dose")
    extras: list[Extra] = Field(
        default_factory=list,
        description="Any other study parameter the text reports: follow-up, dropout, statistics, setting...",
    )


# Fields with a value and a quote, in display order.
FIELDS = [
    "design", "sample_size", "control_size", "species", "population", "randomized", "blinding",
    "controlled", "duration", "year", "cell_line", "replicates", "dose",
]
_NUMERIC = {"sample_size", "control_size", "year", "replicates"}


class Rejected(BaseModel):
    """A value the profiler returned that the text doesn't back up."""

    field: str
    value: Any
    reason: str


class Source(BaseModel):
    name: str
    profile: StudyProfile | None = None  # None: not profiled
    score: float = 1.0  # weight of this source's evidence
    breakdown: list[str] = Field(default_factory=list)  # how the score was reached
    rejected: list[Rejected] = Field(default_factory=list)

    def summary(self) -> str:
        """"rct, n=240, double-blind (score 12.6)"."""
        p = self.profile
        if p is None:
            return f"not profiled (score {self.score:g})"
        parts = [p.design]
        if p.sample_size:
            parts.append(f"n={p.sample_size}")
        if p.randomized:
            parts.append("randomised")
        if p.blinding in ("single", "double"):
            parts.append(f"{p.blinding}-blind")
        if p.species:
            parts.append(p.species)
        return f"{', '.join(parts)} (score {self.score:.3g})"


# -- checking values against the text --------------------------------------

def _norm(s: str) -> str:
    """Case-folded words: punctuation, dashes and spacing don't matter."""
    return " ".join(re.sub(r"[^\w]+", " ", s.casefold()).split())


def _number_in(n: int, quote: str) -> bool:
    """``n`` appears in ``quote`` as a whole number ("1,200" and "1 200" count as 1200)."""
    joined = re.sub(r"(?<=\d)[,\s ](?=\d{3}\b)", "", quote)
    return re.search(rf"(?<![\d.]){n}(?![\d.])", joined) is not None


def verify(profile: StudyProfile, text: str) -> tuple[StudyProfile, list[Rejected]]:
    """Keep only values whose quote is in ``text`` (numbers must appear in it
    too); the others are cleared and returned as rejected."""
    text_n = _norm(text)
    clean = profile.model_copy(deep=True)
    rejected: list[Rejected] = []

    def reject(field: str, value: Any, reason: str) -> None:
        rejected.append(Rejected(field=field, value=value, reason=reason))
        setattr(clean, field, "other" if field == "design" else None)
        setattr(clean, f"{field}_quote", None)

    for field in FIELDS:
        value = getattr(profile, field)
        quote = getattr(profile, f"{field}_quote")
        if value is None or (field == "design" and value in _NO_QUOTE_DESIGNS):
            continue
        if not quote or not _norm(quote):
            reject(field, value, "no quote")
        elif _norm(quote) not in text_n:
            reject(field, value, "quote not in the text")
        elif field in _NUMERIC and not _number_in(value, quote):
            reject(field, value, f"{value} is not in its quote")
    clean.extras = []
    for extra in profile.extras:
        if extra.quote and _norm(extra.quote) and _norm(extra.quote) in text_n:
            clean.extras.append(extra)
        else:
            rejected.append(Rejected(field=f"extras.{extra.name}", value=extra.value, reason="quote not in the text"))
    return clean, rejected


# -- scoring ---------------------------------------------------------------

DEFAULT_WEIGHTS: dict[str, Any] = {
    "design": {
        "meta_analysis": 5, "systematic_review": 5, "rct": 4, "cohort": 3, "case_control": 2.5,
        "cross_sectional": 2, "animal": 1.5, "case_series": 1, "case_report": 1, "in_vitro": 1,
        "narrative_review": 1, "textbook": 1, "other": 1,
    },
    "size_cap": 3.0,  # size factor 1 + log10(n) / 2, at most this
    "randomized": 1.2,
    "double_blind": 1.2,
    "single_blind": 1.1,
    "controlled": 1.1,
}


def merge_weights(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    weights = {**DEFAULT_WEIGHTS, "design": dict(DEFAULT_WEIGHTS["design"])}
    for key, value in (overrides or {}).items():
        if key == "design" and isinstance(value, Mapping):
            weights["design"].update(value)
        else:
            weights[key] = value
    return weights


def score(profile: StudyProfile | None, weights: Mapping[str, Any] | None = None) -> tuple[float, list[str]]:
    """Design weight x size factor x rigour bonuses, with the steps spelled out."""
    if profile is None:
        return 1.0, ["not profiled: 1"]
    w = merge_weights(weights)
    design = w["design"].get(profile.design, 1)
    total, steps = float(design), [f"{profile.design} {design:g}"]
    if profile.sample_size and profile.sample_size > 0:
        size = min(1 + math.log10(profile.sample_size) / 2, w["size_cap"])
        total *= size
        steps.append(f"n={profile.sample_size} ×{size:.2f}")
    for flag, ok in (
        ("randomized", profile.randomized),
        ("double_blind", profile.blinding == "double"),
        ("single_blind", profile.blinding == "single"),
        ("controlled", profile.controlled),
    ):
        if ok:
            total *= w[flag]
            steps.append(f"{flag.replace('_', '-')} ×{w[flag]:g}")
    return round(total, 3), steps


def make_source(name: str, profile: StudyProfile | None, text: str | None = None, weights=None) -> Source:
    """A source with its profile checked against ``text`` (if given) and scored."""
    rejected: list[Rejected] = []
    if profile is not None and text is not None:
        profile, rejected = verify(profile, text)
    value, steps = score(profile, weights)
    return Source(name=name, profile=profile, score=value, breakdown=steps, rejected=rejected)
