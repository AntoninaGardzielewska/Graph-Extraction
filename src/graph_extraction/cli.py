"""graph-extraction CONFIG [INPUT ...]

Runs the pipeline in CONFIG over each INPUT file (or stdin if none / "-").
"graph-extraction eval CONFIG" scores it against a gold set instead.
"""

import argparse
import logging
import sys
from pathlib import Path

from .core.config import load_config
from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError
from .evaluation.runner import evaluate

# Errors reported as "error: ..." with exit code 2 instead of a traceback.
USER_ERRORS = (ConfigError, RegistryError, ImportError, OSError, ValueError)


def _read_inputs(paths: list[str]) -> list[str]:
    if not paths or paths == ["-"]:
        return [sys.stdin.read()]
    return [sys.stdin.read() if p == "-" else Path(p).read_text(encoding="utf-8") for p in paths]


def _logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.ERROR, format="%(levelname)s %(message)s")


def eval_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="graph-extraction eval", description="Score CONFIG against a gold set.")
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument("-d", "--documents", nargs="+", metavar="ID", help="gold document ids (default: all)")
    parser.add_argument("-o", "--output", help="JSON report path (default: out/eval/<config name>.json)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show warnings and progress")
    args = parser.parse_args(argv)
    _logging(args.verbose)

    try:
        config = load_config(args.config)
        section = config.get("evaluation")
        has_output = isinstance(section, dict) and section.get("output")
        default = None if has_output else Path("out", "eval", f"{Path(args.config).stem}.json")
        report = evaluate(config, documents=args.documents, output=args.output or default)
    except USER_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(report.summary())
    print(f"\nReport written to {report.settings.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["eval"]:
        return eval_main(argv[1:])

    parser = argparse.ArgumentParser(
        prog="graph-extraction",
        description=__doc__.splitlines()[2],
        epilog='To score a config against a gold set, run "graph-extraction eval CONFIG" (see "eval -h").',
    )
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument("inputs", nargs="*", help="text files to process (default: stdin)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show warnings and progress")
    args = parser.parse_args(argv)
    _logging(args.verbose)

    try:
        pipeline = Pipeline.from_config(args.config)
        texts = _read_inputs(args.inputs)
    except USER_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    with pipeline:
        result = pipeline.run(texts)

    # Summarise to stderr so stdout stays clean for sinks that write there.
    if hasattr(result, "number_of_nodes"):
        print(f"{result.number_of_nodes()} entities, {result.number_of_edges()} relations", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
