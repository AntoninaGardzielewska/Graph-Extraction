"""graph-extraction CONFIG [INPUT ...]

Runs the pipeline in CONFIG over each INPUT file (or stdin if none / "-").
"""

import argparse
import logging
import sys
from pathlib import Path

from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError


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
        pipeline = Pipeline.from_config(args.config)
        texts = _read_inputs(args.inputs)
    except (ConfigError, RegistryError, ImportError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    with pipeline:
        result = pipeline.run(texts)

    # Summarise to stderr so stdout stays clean for sinks that write there.
    if hasattr(result, "number_of_nodes"):
        print(
            f"{result.number_of_nodes()} entities, {result.number_of_edges()} relations",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
