"""Score pipeline output against a gold set (README, "Evaluation")."""

from .benchmark import METRICS, BenchmarkExample, graph_metrics, load_benchmark
from .runner import EvaluationConfig, EvaluationReport, evaluate
from .scoring import MatchOptions, Score, combine, score

__all__ = [
    "METRICS",
    "BenchmarkExample",
    "EvaluationConfig",
    "EvaluationReport",
    "MatchOptions",
    "Score",
    "combine",
    "evaluate",
    "graph_metrics",
    "load_benchmark",
    "score",
]
