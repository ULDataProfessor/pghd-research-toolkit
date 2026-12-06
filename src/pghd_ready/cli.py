"""Command-line interface.

    pghd-ready ingest --source configs/sources/<source>.yaml \
                      --concepts configs/concepts/shared.yaml configs/conditions/<condition>.yaml \
                      --data-root data/raw/<source> --out data/processed/<source>

    pghd-ready profile --m1 data/processed/<source> --out data/processed/<source>/quality \
                       [--expected-interval STREAM=SECONDS ...] [--gap-factor 1.5]

    pghd-ready prepare --task configs/tasks/<task>.yaml --m1 data/processed/<source> \
                       --out data/processed/<source>/tasks/<task>

Exit codes: 0 = success or warnings, 1 = execution error. For ``assess`` only:
2 = a declared failure threshold matched, 3 = incomplete assessment (NOT_ASSESSED).
Ingestion writes ``ingestion_report.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.ingest import ingest_and_write


def _ingest(args: argparse.Namespace) -> int:
    report = args.out / "ingestion_report.md"
    try:
        outcome = ingest_and_write(args.source, args.concepts, args.data_root, args.out, base_dir=args.base_dir)
    except Exception as exc:  # the report has already been written
        print(f"Ingestion FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Report: {report}", file=sys.stderr)
        return 1
    rows = outcome.result.summary()["rows"]
    label = {"success": "SUCCESS", "warnings": "COMPLETED WITH WARNINGS"}[outcome.status]
    print(f"Ingestion {label}: " + ", ".join(f"{k}={v}" for k, v in rows.items()))
    print(f"Report: {report}")
    return 0


def _agree(args: argparse.Namespace) -> int:
    from .core.agreement import agree_m1_run
    try:
        result = agree_m1_run(args.config, args.m1, args.out, args.base_dir)
    except Exception as exc:
        print(f"Stream agreement FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Stream agreement SUCCESS: {result.summary['n_pairs']} pairs")
    print(f"Report: {args.out / 'agreement_report.md'}")
    return 0


def _inspect(args: argparse.Namespace) -> int:
    import json

    from .core.source_inspection import inspect_source, render_inspection
    try:
        report = inspect_source(args.path, format=args.format, sheet=args.sheet, header_row=args.header_row,
                                preview_rows=args.preview_rows, scan_rows=args.scan_rows,
                                max_columns=args.max_columns, delimiter=args.delimiter, encoding=args.encoding)
    except Exception as exc:
        print(f"Inspection FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    else:
        print(render_inspection(report), end="")
    return 0


def _ui(args: argparse.Namespace) -> int:
    from .local_ui.launcher import launch
    try:
        return launch(args.port)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Local UI FAILED: {exc}", file=sys.stderr)
        return 1


def _interval(text: str) -> tuple[str, float]:
    stream, sep, seconds = text.partition("=")
    if not sep or not stream:
        raise argparse.ArgumentTypeError(f"expected STREAM=SECONDS, got {text!r}")
    return stream, float(seconds)


def _profile(args: argparse.Namespace) -> int:
    from .core.profiling import profile_m1_run
    try:
        profile = profile_m1_run(args.m1, args.out, args.base_dir, dict(args.expected_interval or []), args.gap_factor)
    except Exception as exc:
        print(f"Profiling FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Profiling SUCCESS: {len(profile.dataset_summary)} streams, "
          f"{len(profile.stream_profile)} participant-stream profiles")
    print(f"Report: {args.out / 'profile_report.md'}")
    return 0


def _group_events(args: argparse.Namespace) -> int:
    from .core.event_groups import group_m1_run
    try:
        result = group_m1_run(args.config, args.m1, args.out, args.base_dir)
    except Exception as exc:
        print(f"Event grouping FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Event grouping SUCCESS: {result.summary['n_source_events']} source events, "
          f"{result.summary['n_groups']} groups")
    print(f"Report: {args.out / 'group_report.md'}")
    return 0


def _assess(args: argparse.Namespace) -> int:
    from .core.readiness import assess_profile_run
    try:
        result = assess_profile_run(args.profile, args.config, args.out, args.base_dir)
    except Exception as exc:
        print(f"Readiness assessment ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Readiness assessment {result.summary['overall_status']}")
    print(f"Report: {args.out / 'readiness_report.md'}")
    return result.exit_code


def _prepare(args: argparse.Namespace) -> int:
    import importlib

    import yaml
    try:
        with open(args.task, encoding="utf-8") as fh:
            module = importlib.import_module((yaml.safe_load(fh) or {})["module"])
        result = module.run(args.task, args.m1, args.out, args.base_dir)
    except Exception as exc:
        print(f"Task preparation FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Task preparation SUCCESS: {len(result.ledger)} candidates, {len(result.analysis_table)} analysis rows")
    print(f"Report: {args.out / 'task_report.md'}")
    return 0


def _compare_runs(args: argparse.Namespace) -> int:
    from .core.run_comparison import compare_run_outputs
    try:
        result = compare_run_outputs(args.before, args.after, args.out, args.base_dir,
                                     before_profile=args.before_profile, after_profile=args.after_profile)
    except Exception as exc:
        print(f"Run comparison FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Run comparison SUCCESS: {result.summary['n_changes']} changed entries")
    print(f"Report: {args.out / 'comparison_report.md'}")
    return 3 if args.fail_on_change and result.summary["has_changes"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pghd-ready")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ingest", help="Ingest a tabular source described by a YAML configuration.")
    p.add_argument("--source", required=True, type=Path, help="source configuration YAML")
    p.add_argument("--concepts", required=True, type=Path, nargs="+",
                   help="one or more concept registry YAML files (e.g. shared + condition); merged, conflicts fail")
    p.add_argument("--data-root", required=True, type=Path, help="directory containing the source files")
    p.add_argument("--out", required=True, type=Path, help="output directory (should be git-ignored)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="base for relative paths in manifest and report")
    p.set_defaults(func=_ingest)
    p = sub.add_parser("agree", help="Descriptive agreement between two streams from a finished ingestion run.")
    p.add_argument("--config", required=True, type=Path, help="agreement configuration YAML")
    p.add_argument("--m1", required=True, type=Path, help="ingestion output directory")
    p.add_argument("--out", required=True, type=Path, help="absent or empty output directory (should be git-ignored)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="common base directory for inputs and outputs")
    p.set_defaults(func=_agree)
    p = sub.add_parser("inspect", help="Inspect a local CSV or .xlsx source without ingestion or source changes.")
    p.add_argument("path", type=Path, help="local source file")
    p.add_argument("--format", choices=["csv", "xlsx"], help="source format; otherwise use the file extension")
    p.add_argument("--sheet", help="exact worksheet name; omit to list workbook sheets only")
    p.add_argument("--header-row", type=int, default=1, help="1-based physical header row (default: 1)")
    p.add_argument("--preview-rows", type=int, default=0, help="explicitly display up to 100 data records (default: 0)")
    p.add_argument("--scan-rows", type=int, default=100, help="inspect up to 10000 data records (default: 100)")
    p.add_argument("--max-columns", type=int, default=100, help="inspect/display up to 256 columns (default: 100)")
    p.add_argument("--delimiter", default=",", help="CSV delimiter; no delimiter guessing")
    p.add_argument("--encoding", default="utf-8-sig", help="CSV text encoding (default: utf-8-sig)")
    p.add_argument("--json", action="store_true", help="emit the inspection report as JSON")
    p.set_defaults(func=_inspect)
    p = sub.add_parser("ui", help="Start the optional local import screen at http://127.0.0.1:8501.")
    p.add_argument("--port", type=int, default=8501, help="loopback port (default: 8501)")
    p.set_defaults(func=_ui)
    p = sub.add_parser("profile", help="Descriptive data-quality profile of a finished ingestion run.")
    p.add_argument("--m1", required=True, type=Path, help="Ingestion output directory (e.g. data/processed/<source>)")
    p.add_argument("--out", required=True, type=Path, help="output directory (should be git-ignored)")
    p.add_argument("--expected-interval", type=_interval, action="append", metavar="STREAM=SECONDS",
                   help="explicitly configured expected interval for a stream without a documented one")
    p.add_argument("--gap-factor", type=float, default=1.5,
                   help="a gap is an interval longer than this factor x the expected interval (default 1.5)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="base for relative paths in the manifest")
    p.set_defaults(func=_profile)
    p = sub.add_parser("group-events", help="Group source events using an explicit gap and optional clock labels.")
    p.add_argument("--config", required=True, type=Path, help="grouping configuration YAML")
    p.add_argument("--m1", required=True, type=Path, help="Ingestion output directory")
    p.add_argument("--out", required=True, type=Path, help="fresh output directory (should be git-ignored)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="base for relative paths in the manifest")
    p.set_defaults(func=_group_events)
    p = sub.add_parser("assess", help="Assess profile metrics against researcher-declared thresholds.")
    p.add_argument("--profile", required=True, type=Path, help="completed profiling output directory")
    p.add_argument("--config", required=True, type=Path, help="readiness rules YAML")
    p.add_argument("--out", required=True, type=Path, help="fresh output directory (should be git-ignored)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="base for relative paths in the manifest")
    p.set_defaults(func=_assess)
    p = sub.add_parser("prepare", help="Analytical preparation for a task: windows, eligibility, analysis table.")
    p.add_argument("--task", required=True, type=Path, help="task configuration YAML (configs/tasks/...)")
    p.add_argument("--m1", required=True, type=Path, help="Ingestion output directory")
    p.add_argument("--out", required=True, type=Path, help="output directory (should be git-ignored)")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="base for relative paths in the manifest")
    p.set_defaults(func=_prepare)
    p = sub.add_parser("compare-runs", help="Compare aggregate results and provenance of two ingestion runs.")
    p.add_argument("--before", required=True, type=Path, help="earlier ingestion output directory")
    p.add_argument("--after", required=True, type=Path, help="later ingestion output directory")
    p.add_argument("--before-profile", type=Path, help="optional profile directory linked to the earlier run")
    p.add_argument("--after-profile", type=Path, help="optional profile directory linked to the later run")
    p.add_argument("--out", required=True, type=Path, help="absent or empty output directory")
    p.add_argument("--base-dir", type=Path, default=Path.cwd(), help="common base directory for inputs and outputs")
    p.add_argument("--fail-on-change", action="store_true", help="exit 3 when compared values change (default: exit 0)")
    p.set_defaults(func=_compare_runs)
    arguments = sys.argv[1:] if argv is None else argv
    try:
        args = parser.parse_args(arguments)
    except SystemExit as exc:
        # Assess reserves 2 for a completed run with a matched failure threshold.
        if arguments and arguments[0] == "assess" and exc.code == 2:
            return 1
        raise
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
