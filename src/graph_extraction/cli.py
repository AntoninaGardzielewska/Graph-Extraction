"""graph-extraction CONFIG [INPUT ...]

Runs the pipeline in CONFIG over each INPUT file (or stdin if none / "-").
"graph-extraction eval CONFIG" scores it against a gold set instead.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from .core.config import load_config
from .core.pipeline import Pipeline
from .core.registry import ConfigError, RegistryError
from .discovery.runner import discover
from .evaluation.runner import evaluate
from .tracking import ExperimentTracker, pipeline_tracking_params

# Errors reported as "error: ..." with exit code 2 instead of a traceback.
USER_ERRORS = (ConfigError, RegistryError, ImportError, OSError, ValueError)


def _read_inputs(paths: list[str]) -> dict[str, str]:
    """Each input is a source, named after its file ("stdin" for piped text);
    a full path is used when two files share a name."""
    if not paths or paths == ["-"]:
        return {"stdin": sys.stdin.read()}
    stems = [Path(p).stem for p in paths]
    out = {}
    for p, stem in zip(paths, stems):
        name = "stdin" if p == "-" else stem if stems.count(stem) == 1 else p
        out[name] = sys.stdin.read() if p == "-" else Path(p).read_text(encoding="utf-8")
    return out


def _logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.ERROR, format="%(levelname)s %(message)s")


def eval_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="graph-extraction eval", description="Score CONFIG against a gold set.")
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument("-g", "--gold-dir", help="gold set directory, e.g. data/cdr (default: evaluation.gold_dir)")
    parser.add_argument("-s", "--split", help="only documents of this manifest split, e.g. test")
    parser.add_argument("-d", "--documents", nargs="+", metavar="ID", help="gold document ids (default: all)")
    parser.add_argument("-n", "--limit", type=int, help="score a random sample of N documents")
    parser.add_argument("--seed", type=int, help="seed of the sample (default: 0)")
    parser.add_argument(
        "-o", "--output", help="JSON report path (default: out/eval/<config name>-<gold set>[-<split>].json)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show warnings and progress")
    args = parser.parse_args(argv)
    _logging(args.verbose)

    try:
        report = evaluate(
            args.config, gold_dir=args.gold_dir, split=args.split, documents=args.documents,
            limit=args.limit, seed=args.seed, output=args.output,
        )
        if report.settings.output is None:
            report.settings.output = report.settings.default_output(Path(args.config).stem)
            report.write()
    except USER_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(report.summary())
    print(f"\nReport written to {report.settings.output}")
    return 0


def discover_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="graph-extraction discover",
        description="Find relation paths that only exist when the SOURCES are combined.",
    )
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument("sources", nargs="+", help="two or more text files, one per source")
    parser.add_argument("--max-hops", type=int, help="longest path in edges (default: discovery.max_hops or 2)")
    parser.add_argument("--directed", action="store_true", help="only follow relations along their arrows (chains only)")
    parser.add_argument("--all-paths", action="store_true", help="also list paths that extend a shorter cross-source path")
    parser.add_argument("--start-types", nargs="+", metavar="TYPE", help="only paths starting at these entity types")
    parser.add_argument("--end-types", nargs="+", metavar="TYPE", help="only paths ending at these entity types")
    parser.add_argument("-n", "--limit", type=int, help="report at most N paths (default: 1000)")
    parser.add_argument("-o", "--output", help="JSON report path (default: out/discovery/<config name>.json)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show warnings and progress")
    args = parser.parse_args(argv)
    _logging(args.verbose)

    try:
        report = discover(
            args.config, args.sources, max_hops=args.max_hops, undirected=False if args.directed else None,
            minimal=False if args.all_paths else None, start_types=args.start_types,
            end_types=args.end_types, limit=args.limit, output=args.output,
        )
        if report.settings.output is None:
            report.settings.output = Path("out/discovery") / f"{Path(args.config).stem}.json"
            report.write()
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
    if argv[:1] == ["discover"]:
        return discover_main(argv[1:])

    parser = argparse.ArgumentParser(
        prog="graph-extraction",
        description=__doc__.splitlines()[2],
        epilog='To score a config against a gold set, run "graph-extraction eval CONFIG" (see "eval -h"). '
        'To find paths that only exist when several sources are combined, run '
        '"graph-extraction discover CONFIG SOURCE SOURCE..." (see "discover -h").',
    )
    parser.add_argument("config", help="YAML pipeline config")
    parser.add_argument(
        "inputs", nargs="*", help="text files to process (default: stdin)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show warnings and progress"
    )
    args = parser.parse_args(argv)
    _logging(args.verbose)

    try:
        config = load_config(args.config)
        pipeline = Pipeline.from_config(config)
        texts = _read_inputs(args.inputs)
    except USER_ERRORS as e:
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
                "input_characters": sum(map(len, texts.values())),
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
        disputed = sum(1 for *_, d in result.edges(data=True) if d.get("disputed"))
        print(
            f"{result.number_of_nodes()} entities, {result.number_of_edges()} relations"
            + (f", {disputed} disputed" if disputed else ""),
            file=sys.stderr,
        )
    for source in pipeline.sink.source_table.values():
        print(f"  source {source.name}: {source.summary()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
