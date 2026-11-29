"""graph-extraction CONFIG [INPUT ...]

Runs the pipeline in CONFIG over each INPUT file (or stdin if none / "-").
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from .core.config import load_config
from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError
from .tracking import ExperimentTracker, pipeline_tracking_params


def _read_inputs(paths: list[str]) -> list[str]:
    if not paths or paths == ["-"]:
        return [sys.stdin.read()]
    return [
        sys.stdin.read() if p == "-" else Path(p).read_text(encoding="utf-8")
        for p in paths
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="graph-extraction", description=__doc__.splitlines()[2]
    )
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument(
        "inputs", nargs="*", help="text files to process (default: stdin)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show warnings and progress"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR,
        format="%(levelname)s %(message)s",
    )

    try:
        config = load_config(args.config)
        pipeline = Pipeline.from_config(config)
        texts = _read_inputs(args.inputs)
    except (ConfigError, RegistryError, ImportError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    tracker = ExperimentTracker(config.get("tracking"))
    started = time.perf_counter()
    with tracker.run("cli-extraction"):
        tracker.log_tags({"source": "cli"})
        tracker.log_params(
            {
                **pipeline_tracking_params(config),
                "input_count": len(texts),
                "input_characters": sum(map(len, texts)),
            }
        )
        with pipeline:
            result = pipeline.run(texts)
        metrics = {"duration_seconds": time.perf_counter() - started}
        if hasattr(result, "number_of_nodes"):
            metrics.update(
                {
                    "entity_count": result.number_of_nodes(),
                    "relation_count": result.number_of_edges(),
                }
            )
        elif isinstance(result, list):
            metrics.update(
                {
                    "entity_count": sum(len(item.entities) for item in result),
                    "relation_count": sum(len(item.relations) for item in result),
                }
            )
        tracker.log_metrics(metrics)

    # Summarise to stderr so stdout stays clean for sinks that write there.
    if hasattr(result, "number_of_nodes"):
        print(
            f"{result.number_of_nodes()} entities, {result.number_of_edges()} relations",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
