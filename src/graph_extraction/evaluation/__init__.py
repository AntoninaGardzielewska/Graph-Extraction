"""Score pipeline output against a gold set (README, "Evaluation")."""

from .runner import EvaluationConfig, EvaluationReport, evaluate
from .scoring import MatchOptions, Score, score

__all__ = ["EvaluationConfig", "EvaluationReport", "MatchOptions", "Score", "evaluate", "score"]
