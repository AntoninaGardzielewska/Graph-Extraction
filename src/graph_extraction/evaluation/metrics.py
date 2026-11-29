"""Precision, recall and F1. A ratio whose denominator is zero is 0."""

from collections import Counter

from pydantic import BaseModel


def ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


class Average(BaseModel):
    precision: float
    recall: float
    f1: float


class PRF(Average):
    tp: int
    fp: int
    fn: int


def prf(tp: int, fp: int, fn: int) -> PRF:
    return PRF(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


class Breakdown(BaseModel):
    labels: dict[str, PRF]  # per entity type or predicate, predicted-only labels included
    micro: PRF  # summed counts
    macro: Average  # unweighted mean over the gold labels (those with TP + FN > 0)


def breakdown(tp: Counter, fp: Counter, fn: Counter) -> Breakdown:
    labels = {lab: prf(tp[lab], fp[lab], fn[lab]) for lab in sorted(tp | fp | fn)}
    gold = [s for s in labels.values() if s.tp + s.fn]
    mean = {k: ratio(sum(getattr(s, k) for s in gold), len(gold)) for k in ("precision", "recall", "f1")}
    return Breakdown(labels=labels, micro=prf(tp.total(), fp.total(), fn.total()), macro=Average(**mean))


class Typing(BaseModel):
    accuracy: float
    confusion: dict[str, dict[str, int]]  # gold type -> predicted type -> count


class Metrics(BaseModel):
    entities: PRF  # same concept
    entities_typed: PRF  # same concept and type
    relations: PRF  # same subject, predicate and object
    relations_unlabeled: PRF  # same subject and object, any predicate
    entity_types: Breakdown
    predicates: Breakdown
    typing: Typing
