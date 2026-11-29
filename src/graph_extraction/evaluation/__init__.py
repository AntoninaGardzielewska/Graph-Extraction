"""Score pipeline output against a gold set (README, "Evaluation")."""

from .benchmark import BenchmarkExample, graph_metrics, load_benchmark
from .runner import EvaluationConfig, EvaluationReport, evaluate
from .scoring import MatchOptions, Score, score

__all__ = [
    "BenchmarkExample",
    "EvaluationConfig",
    "EvaluationReport",
    "MatchOptions",
    "Score",
    "evaluate",
    "graph_metrics",
    "load_benchmark",
    "score",
]
