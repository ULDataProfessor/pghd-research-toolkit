"""Compare recorded provenance and aggregate summaries of completed ingestion runs.

No participant tables or original source files are read. Differences describe the
selected artifacts, not causation, statistical significance or research suitability.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from numbers import Real
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from .provenance import RunManifest, sha256_file


class ComparisonError(ValueError):
    """A requested run is incomplete, inconsistent or cannot be compared."""


PROFILE_METRICS = (
    "n_participants", "n_observations", "n_value_missing", "n_timestamp_missing",
    "n_duplicate_timestamp_rows", "expected_interval_s", "expected_interval_basis",
    "observed_span_days_median", "observed_span_days_min", "observed_span_days_max",
    "days_with_observations_median", "value_present_fraction_median",
    "interval_median_s_median", "interval_mode_s_most_common", "interval_max_s_max",
    "n_gaps_total", "participants_with_gaps", "longest_gap_hours_median",
    "longest_gap_hours_max", "slot_coverage_median", "slot_coverage_min", "slot_coverage_max",
) + tuple(f"origin_{name}" for name in (
    "native_declared", "native_inferred", "native_unattributed", "interpolated_declared",
    "interpolated_inferred", "interpolated_unattributed", "unknown"))
OUTPUT_FILES = ("comparison.json", "comparison_report.md", "comparison_manifest.json")
PROFILE_INPUT_FILES = {"observations.parquet", "streams.parquet", "_provenance/file_stats.csv",
                       "_provenance/transform_log.jsonl"}


def _json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"),
                           parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError) as exc:
        raise ComparisonError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"{path.name} must contain a JSON object.")
    return value


def _named_hashes(entries: Any, label: str) -> dict[str, str]:
    if not isinstance(entries, list):
        raise ComparisonError(f"Manifest {label} must be a list.")
    result = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ComparisonError(f"Manifest {label} entries must be objects.")
        name, digest = entry.get("path"), entry.get("sha256")
        if not isinstance(name, str) or not name or not isinstance(digest, str) or len(digest) != 64:
            raise ComparisonError(f"Manifest {label} entries need a path and SHA-256 hash.")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ComparisonError(f"Manifest {label} contains an invalid SHA-256 hash.") from exc
        if name in result and result[name] != digest:
            raise ComparisonError(f"Manifest {label} has conflicting hashes for one path.")
        result[name] = digest
    return result


def _verify_output(manifest: dict, path: Path) -> None:
    outputs = _named_hashes(manifest.get("outputs"), "outputs")
    candidates = [digest for name, digest in outputs.items() if PurePosixPath(name).name == path.name]
    if len(candidates) != 1 or candidates[0] != sha256_file(path):
        raise ComparisonError(f"{path.name} does not match its recorded output hash.")


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ComparisonError("Aggregate counts must be nonnegative integers.")
    return value


def _counts(summary: dict) -> dict[tuple[str, ...], Any]:
    result: dict[tuple[str, ...], Any] = {}

    def put(key: tuple[str, ...], value: Any) -> None:
        if key in result:
            raise ComparisonError("Summary contains duplicate aggregate keys.")
        result[key] = _count(value)

    for key in ("n_input_files", "source_records", "transform_steps"):
        if key in summary:
            put((key,), summary[key])
    if not isinstance(summary.get("rows"), dict):
        raise ComparisonError("Ingestion summary must contain row counts.")
    for section in ("rows", "participants", "rejected_by_reason", "observations_by_stream", "attributes_by_concept"):
        values = summary.get(section, {})
        if not isinstance(values, dict):
            raise ComparisonError(f"Summary {section} must be a mapping.")
        for name, value in values.items():
            put((section, name), value)
    tables = (
        ("events_by_type_subtype", ("event_type", "event_subtype"), ("n",)),
        ("column_resolution", ("table", "role", "status"), ("n_files",)),
        ("sampling_origin_by_stream", ("stream_id",), ("native", "interpolated", "unknown")),
        ("sampling_origin_evidence_by_stream", ("stream_id",), (
            "native_declared", "native_inferred", "interpolated_declared", "interpolated_inferred",
            "unknown", "unattributed")),
    )
    for section, identifiers, metrics in tables:
        rows = summary.get(section, [])
        if not isinstance(rows, list):
            raise ComparisonError(f"Summary {section} must be a list.")
        for row in rows:
            if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in identifiers):
                raise ComparisonError(f"Summary {section} has an invalid aggregate key.")
            for metric in metrics:
                if metric in row:
                    put((section, *(row[k] for k in identifiers), metric), row[metric])
    flags = summary.get("flags", {})
    if not isinstance(flags, dict):
        raise ComparisonError("Summary flags must be a mapping.")
    for table, entries in flags.items():
        if not isinstance(entries, list):
            raise ComparisonError("Summary flag entries must be a list.")
        for row in entries:
            if not isinstance(row, dict) or not isinstance(row.get("code"), str):
                raise ComparisonError("Invalid aggregate flag entry.")
            put(("flags", table, row["code"]), row.get("n"))
    return result


@dataclass
class _Snapshot:
    manifest: dict
    summary: dict
    files: list[Path]
    inputs: dict[str, str]
    configs: dict[tuple[str, ...], Any]
    metrics: dict[tuple[str, ...], Any]


def _snapshot(directory: str | Path) -> _Snapshot:
    root = Path(directory)
    manifest_path, summary_path = root / "_provenance/manifest.json", root / "ingest_summary.json"
    manifest, summary = _json_object(manifest_path), _json_object(summary_path)
    _verify_output(manifest, summary_path)
    source = manifest.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("source"), str):
        raise ComparisonError("Expected a completed ingestion manifest with a source name.")
    if summary.get("source") != source["source"]:
        raise ComparisonError("Manifest and ingestion summary refer to different sources.")
    configs = manifest.get("configs")
    if not isinstance(configs, dict) or any(not isinstance(v, dict) or not isinstance(v.get("sha256"), str)
                                           for v in configs.values()):
        raise ComparisonError("Manifest configs must contain named hashes.")
    return _Snapshot(manifest, summary, [manifest_path, summary_path],
                     _named_hashes(manifest.get("inputs"), "inputs"),
                     {(name,): value["sha256"] for name, value in configs.items()}, _counts(summary))


def _profile(directory: str | Path, run: _Snapshot) -> tuple[dict, dict, dict]:
    root = Path(directory)
    manifest_path, table_path = root / "profile_manifest.json", root / "dataset_summary.parquet"
    manifest = _json_object(manifest_path)
    _verify_output(manifest, table_path)
    inputs = _named_hashes(manifest.get("inputs"), "inputs")
    linked = [(path, digest) for path, digest in inputs.items()
              if PurePosixPath(path).parts[-2:] == ("_provenance", "manifest.json")]
    if len(linked) != 1 or linked[0][1] != sha256_file(run.files[0]):
        raise ComparisonError("Profile manifest is not linked to the requested ingestion run.")
    # Compare recorded hashes, never reopen participant tables. Both path sets
    # describe the original run, so the run/profile directories may have moved.
    recorded_root = PurePosixPath(linked[0][0]).parent.parent
    outputs = _named_hashes(run.manifest.get("outputs"), "outputs")
    recorded_inputs = set()
    for path, digest in inputs.items():
        if path == linked[0][0]:
            continue
        try:
            relative = PurePosixPath(path).relative_to(recorded_root).as_posix()
        except ValueError as exc:
            raise ComparisonError("Profile input is outside its linked ingestion run.") from exc
        if relative not in outputs or outputs[relative] != digest:
            raise ComparisonError(f"Profile input {relative!r} does not match its ingestion output hash.")
        recorded_inputs.add(relative)
    if not PROFILE_INPUT_FILES <= recorded_inputs:
        raise ComparisonError("Profile manifest is missing required ingestion input hashes.")
    frame = pd.read_parquet(table_path)
    if "stream_id" not in frame:
        if frame.empty and not len(frame.columns):
            frame = pd.DataFrame(columns=["stream_id"])
        else:
            raise ComparisonError("Profile aggregate table needs stream_id.")
    if (not frame.columns.is_unique or frame.stream_id.duplicated().any()
            or not frame.stream_id.map(lambda x: isinstance(x, str) and bool(x)).all()):
        raise ComparisonError("Profile aggregate stream identifiers must be unique nonempty strings.")
    metrics = {}
    for _, row in frame.iterrows():
        for name in PROFILE_METRICS:
            if name not in frame:
                continue
            value = row[name]
            if pd.isna(value):
                value = None
            elif name == "expected_interval_basis":
                if value not in ("none", "configured", "documented"):
                    raise ComparisonError("Profile has an unknown expected-interval basis.")
            elif not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
                raise ComparisonError(f"Profile metric {name} must be numeric or missing.")
            elif hasattr(value, "item"):
                value = value.item()
            metrics[(row.stream_id, name)] = value
    source = manifest.get("source", {})
    parameters = source.get("parameters") if isinstance(source, dict) else None
    if not isinstance(parameters, dict):
        raise ComparisonError("Profile manifest must record its parameters.")
    run.files += [manifest_path, table_path]
    return (metrics, {("parameters",): parameters},
            {(key,): manifest.get(key) for key in ("git_commit", "toolkit_version")})


def _changes(section: str, before: dict, after: dict) -> list[dict]:
    changes = []
    for key in sorted(set(before) | set(after)):
        old, new = before.get(key), after.get(key)
        if key in before and key in after and old == new:
            continue
        state = "added" if key not in before else "removed" if key not in after else "changed"
        delta = new - old if all(isinstance(v, Real) and not isinstance(v, bool) for v in (old, new)) else None
        changes.append({"section": section, "key": list(key), "status": state,
                        "before": old, "after": new, "delta": delta})
    return changes


@dataclass
class ComparisonResult:
    summary: dict[str, Any]
    changes: list[dict[str, Any]]
    input_files: list[Path]


def compare_runs(before: str | Path, after: str | Path, *, before_profile: str | Path | None = None,
                 after_profile: str | Path | None = None) -> ComparisonResult:
    """Compare checksummed aggregate artifacts; optional profiles must be supplied as a pair."""
    if (before_profile is None) != (after_profile is None):
        raise ComparisonError("Supply both before_profile and after_profile, or neither.")
    left, right = _snapshot(before), _snapshot(after)
    changes = []
    for section, old, new in (
        ("inputs", {(k,): v for k, v in left.inputs.items()}, {(k,): v for k, v in right.inputs.items()}),
        ("configs", left.configs, right.configs), ("counts", left.metrics, right.metrics),
        ("code", {(k,): left.manifest.get(k) for k in ("git_commit", "toolkit_version")},
         {(k,): right.manifest.get(k) for k in ("git_commit", "toolkit_version")}),
        ("source", {(k,): left.manifest["source"].get(k) for k in
                    ("source", "config_version", "output_timezone", "date_shifted")},
         {(k,): right.manifest["source"].get(k) for k in
                    ("source", "config_version", "output_timezone", "date_shifted")}),
    ):
        changes += _changes(section, old, new)
    if before_profile is not None:
        old, op, oc = _profile(before_profile, left)
        new, np, nc = _profile(after_profile, right)
        changes += _changes("profile", old, new) + _changes("profile_parameters", op, np)
        changes += _changes("profile_code", oc, nc)
    summary = {
        "before_source": left.summary["source"], "after_source": right.summary["source"],
        "same_source_name": left.summary["source"] == right.summary["source"],
        "has_changes": bool(changes), "n_changes": len(changes),
        "changes_by_section": dict(sorted(Counter(c["section"] for c in changes).items())),
        "changes_by_status": {s: sum(c["status"] == s for c in changes) for s in ("added", "removed", "changed")},
        "profiles": "compared" if before_profile is not None else "not_requested",
        "interpretation": "Changes describe recorded inputs, configuration, code and aggregate outputs; "
                          "they do not identify the cause of a change or assess research suitability.",
    }
    return ComparisonResult(summary, changes, list(dict.fromkeys(left.files + right.files)))


def _display(value: Any) -> str:
    text = "missing" if value is None else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text.replace("|", "\\|").replace("\n", " ")[:160]


def render_comparison(result: ComparisonResult) -> str:
    s = result.summary
    lines = ["# Run comparison", "", f"Changed entries: {s['n_changes']}. Profile comparison: {s['profiles']}.",
             "", s["interpretation"], "",
             "No participant tables or original source files were read. Summary/profile artifacts were verified "
             "against their manifests; recorded source hashes were compared without rechecking the source files.", ""]
    if not s["same_source_name"]:
        lines += ["The source names differ. Differences may reflect different cohorts or definitions.", ""]
    lines += [f"Input-file changes: {s['changes_by_section'].get('inputs', 0)}. "
              "File paths are retained only in the local JSON output, because filenames can identify participants.",
              "", "| Section | Metric/key | Change | Before | After | Delta (after − before) |",
              "|---|---|---|---|---|---:|"]
    public = [c for c in result.changes if c["section"] != "inputs"]
    for change in public[:200]:
        lines.append("| " + " | ".join([
            change["section"], _display(" / ".join(change["key"])), change["status"],
            _display(change["before"]), _display(change["after"]), _display(change["delta"])]) + " |")
    if not public:
        lines.append("| — | No aggregate or configuration changes | — | — | — | — |")
    if len(public) > 200:
        lines += ["", "The table is limited to 200 entries; all differences are in comparison.json."]
    lines += ["", "Added/removed metrics are distinct from zero; missing profile values are never filled. "
              "Equal summaries do not prove equal individual records. Generated timestamps and output locations "
              "are excluded from the comparison.", ""]
    return "\n".join(lines)


def compare_run_outputs(before: str | Path, after: str | Path, out_dir: str | Path, base_dir: str | Path,
                        *, before_profile: str | Path | None = None,
                        after_profile: str | Path | None = None) -> ComparisonResult:
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ComparisonError("Comparison output directory must be absent or empty.")
    manifest = RunManifest("compare-runs", base_dir)
    for name in OUTPUT_FILES:
        manifest._rel(out / name)
    result = compare_runs(before, after, before_profile=before_profile, after_profile=after_profile)
    for path in result.input_files:
        manifest.add_input(path)
    parameters = {"before": manifest._rel(before), "after": manifest._rel(after),
                  "before_profile": None if before_profile is None else manifest._rel(before_profile),
                  "after_profile": None if after_profile is None else manifest._rel(after_profile)}
    manifest.set_source(parameters)
    manifest.add_config("comparison", {"profile_metrics": list(PROFILE_METRICS), "profile_comparison": result.summary["profiles"]})
    payload = json.dumps({"summary": result.summary, "changes": result.changes}, indent=2, sort_keys=True, allow_nan=False)
    report = render_comparison(result)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(payload + "\n", encoding="utf-8")
    (out / "comparison_report.md").write_text(report, encoding="utf-8")
    for name in OUTPUT_FILES[:-1]:
        manifest.add_output(out / name)
    manifest.write(out / OUTPUT_FILES[-1])
    return result
