"""Derive events from consecutive starts under an explicit, condition-independent policy.

Source events are never changed. Grouping, clock labels and attribute totals are
analytical choices recorded with the output, not inferred definitions.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from .annotations import FLAG_CODE_PATTERN
from .provenance import RunManifest, config_hash

GROUP_COLUMNS = ["group_event_id", "member_event_id", "participant_id", "position",
                 "gap_from_previous_s", "source_file", "source_sheet", "source_table", "source_row"]
COVERAGE_COLUMNS = ["group_event_id", "attribute", "n_members", "n_valid", "n_missing", "n_invalid",
                    "coverage", "total_computed"]
EVENT_FIELDS = {"event_id", "participant_id", "source_dataset", "event_type", "event_subtype", "raw_label",
                "start_time", "end_time", "quality_flags", "raw_attributes", "source_file", "source_sheet",
                "source_table", "source_row"}
OUTPUT_FILES = ("grouped_events.parquet", "membership.parquet", "attribute_coverage.parquet",
                "group_report.md", "group_summary.json", "group_manifest.json")


class GroupingError(ValueError):
    """Raised when a grouping configuration or its inputs cannot be applied."""


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ClockLabel:
    subtype: str
    start_minute: int  # inclusive, from midnight; 0..1439
    end_minute: int    # exclusive; 1440 is permitted for the end of a day

    def __post_init__(self) -> None:
        if not _nonempty(self.subtype):
            raise GroupingError("Clock label subtype must be a non-empty string.")
        for name, upper in (("start_minute", 1439), ("end_minute", 1440)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= upper:
                raise GroupingError(f"{name} must be an integer between 0 and {upper}.")
        if self.start_minute == self.end_minute:
            raise GroupingError("Clock label start and end are the same; the end is exclusive.")

    def contains(self, minute: int) -> bool:
        if self.start_minute < self.end_minute:
            return self.start_minute <= minute < self.end_minute
        return minute >= self.start_minute or minute < self.end_minute


@dataclass(frozen=True)
class GroupingSpec:
    source_event_type: str
    output_event_type: str
    gap_s: float
    sum_attributes: tuple[str, ...] = ()
    clock_labels: tuple[ClockLabel, ...] = ()
    unlabelled_subtype: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        for name in ("source_event_type", "output_event_type"):
            if not _nonempty(getattr(self, name)):
                raise GroupingError(f"{name} must be a non-empty string.")
        if self.source_event_type == self.output_event_type:
            raise GroupingError("output_event_type must differ from source_event_type.")
        if (isinstance(self.gap_s, bool) or not isinstance(self.gap_s, numbers.Real)
                or not math.isfinite(self.gap_s) or self.gap_s <= 0):
            raise GroupingError("gap_s must be a finite positive number of seconds.")
        if not isinstance(self.sum_attributes, (list, tuple)) or not all(_nonempty(c) for c in self.sum_attributes):
            raise GroupingError("sum_attributes must be a list of column names.")
        if len(set(self.sum_attributes)) != len(self.sum_attributes):
            raise GroupingError("sum_attributes must not contain duplicate column names.")
        if set(self.sum_attributes) & EVENT_FIELDS:
            raise GroupingError("sum_attributes cannot contain event identity, time or provenance columns.")
        if not isinstance(self.clock_labels, (list, tuple)) or not all(isinstance(x, ClockLabel) for x in self.clock_labels):
            raise GroupingError("clock_labels must be a list of clock labels.")
        for minute in range(1440):
            names = [lab.subtype for lab in self.clock_labels if lab.contains(minute)]
            if len(names) > 1:
                raise GroupingError(f"Clock labels {names[0]!r} and {names[1]!r} both cover minute {minute}.")
        if self.unlabelled_subtype is not None and not _nonempty(self.unlabelled_subtype):
            raise GroupingError("unlabelled_subtype must be null or a non-empty string.")
        if self.note is not None and not isinstance(self.note, str):
            raise GroupingError("note must be null or a string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_event_type": self.source_event_type, "output_event_type": self.output_event_type,
            "gap_s": float(self.gap_s), "gap_from": "previous_start",
            "sum_attributes": list(self.sum_attributes),
            "clock_labels": [{"subtype": lab.subtype, "start_minute": lab.start_minute,
                              "end_minute": lab.end_minute} for lab in self.clock_labels],
            "unlabelled_subtype": self.unlabelled_subtype, "note": self.note,
        }


def _minutes(value: Any, where: str) -> int:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{2}:[0-9]{2}", value) is None:
        raise GroupingError(f"{where}: expected a quoted HH:MM clock time.")
    hour, minute = map(int, value.split(":"))
    if hour > 24 or minute > 59 or (hour == 24 and minute != 0):
        raise GroupingError(f"{where}: {value!r} is not a clock time.")
    return hour * 60 + minute


def load_grouping(path: str | Path) -> GroupingSpec:
    """Load a grouping YAML document; reject misspelled and unsupported options."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise GroupingError(f"Invalid grouping YAML: {exc}") from exc
    if not isinstance(data, Mapping) or set(data) != {"grouping"} or not isinstance(data["grouping"], Mapping):
        raise GroupingError("Grouping config must be a mapping with only a 'grouping' key.")
    spec = dict(data["grouping"])
    unknown = set(spec) - {"source_event_type", "output_event_type", "gap_s", "sum_attributes", "clock_labels",
                           "unlabelled_subtype", "note", "gap_from"}
    if unknown:
        raise GroupingError(f"Unknown grouping keys: {sorted(map(str, unknown))}.")
    if spec.pop("gap_from", "previous_start") != "previous_start":
        raise GroupingError("gap_from must be 'previous_start'.")
    for name in ("source_event_type", "output_event_type", "gap_s"):
        if name not in spec:
            raise GroupingError(f"Missing required grouping key: {name}.")
    raw_labels = spec.pop("clock_labels", [])
    if not isinstance(raw_labels, list):
        raise GroupingError("clock_labels must be a list.")
    labels = []
    for i, item in enumerate(raw_labels):
        if not isinstance(item, Mapping) or set(item) != {"subtype", "start", "end"}:
            raise GroupingError(f"clock_labels[{i}]: expected only subtype, start and end.")
        labels.append(ClockLabel(item["subtype"], _minutes(item["start"], f"clock_labels[{i}].start"),
                                 _minutes(item["end"], f"clock_labels[{i}].end")))
    sums = spec.pop("sum_attributes", [])
    if not isinstance(sums, list):
        raise GroupingError("sum_attributes must be a list of column names.")
    return GroupingSpec(**spec, sum_attributes=tuple(sums), clock_labels=tuple(labels))


def _source_events(events: pd.DataFrame, spec: GroupingSpec) -> pd.DataFrame:
    if not events.columns.is_unique:
        raise GroupingError("Events table has duplicate column names.")
    required = {"event_id", "participant_id", "source_dataset", "event_type", "event_subtype", "start_time",
                "source_file", "source_row", "quality_flags", "raw_attributes"}
    missing = (required | set(spec.sum_attributes)) - set(events.columns)
    if missing:
        raise GroupingError(f"Events table is missing columns (including sum_attributes): {sorted(missing)}.")
    src = events.loc[events["event_type"] == spec.source_event_type].copy()
    for name in ("event_id", "participant_id", "source_dataset", "source_file"):
        if not src[name].map(_nonempty).all():
            raise GroupingError(f"Source event {name} values must be non-empty strings.")
    if src["event_id"].duplicated().any():
        raise GroupingError("Source event_id values must be unique for unambiguous membership.")
    if src["start_time"].isna().any():
        raise GroupingError("A source event with no start time cannot be grouped.")
    if not pd.api.types.is_datetime64_any_dtype(src["start_time"].dtype):
        raise GroupingError("Source start_time must have a datetime dtype with a single timezone policy.")
    for flags in src["quality_flags"]:
        if not isinstance(flags, (list, tuple, np.ndarray)) or not all(
                isinstance(code, str) and FLAG_CODE_PATTERN.fullmatch(code) for code in flags):
            raise GroupingError("Source quality_flags must be lists of lower_snake_case codes.")
    for value in src["source_row"]:
        if not pd.api.types.is_scalar(value):
            raise GroupingError("Source source_row must contain positive integers or nulls.")
        if pd.isna(value):
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < 1:
            raise GroupingError("Source source_row must contain positive integers or nulls.")
    if "end_time" in src and not src["end_time"].isna().all():
        if src["end_time"].dtype != src["start_time"].dtype:
            raise GroupingError("Source end_time must use the same datetime dtype as start_time.")
    return src.sort_values(["participant_id", "start_time", "event_id"], kind="mergesort")


def _number(value: Any) -> tuple[str, float | None]:
    if not pd.api.types.is_scalar(value):
        return "invalid", None
    if pd.isna(value):
        return "missing", None
    if isinstance(value, (bool, np.bool_)) or (
            isinstance(value, numbers.Complex) and not isinstance(value, numbers.Real)):
        return "invalid", None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return "invalid", None
    return ("valid", number) if math.isfinite(number) else ("invalid", None)


@dataclass
class GroupResult:
    events: pd.DataFrame
    membership: pd.DataFrame
    attribute_coverage: pd.DataFrame
    summary: dict[str, Any]


def group_events(events: pd.DataFrame, spec: GroupingSpec) -> GroupResult:
    """Cluster one event type without mutating input; null totals with incomplete contributions."""
    src = _source_events(events, spec)
    existing_ids = set(events["event_id"])
    membership_rows, grouped_rows, coverage_rows = [], [], []
    for pid, members in src.groupby("participant_id", sort=True):
        members = members.reset_index(drop=True)
        if members["source_dataset"].nunique() != 1:
            raise GroupingError(f"Participant {pid!r} has source events from more than one dataset.")
        # A chain can exceed gap_s in total: each gap is measured from the previous start.
        cluster_numbers = members["start_time"].diff().dt.total_seconds().gt(spec.gap_s).cumsum()
        for _, block in members.groupby(cluster_numbers, sort=True):
            anchor = block.iloc[0]
            group_id = f"{spec.output_event_type}:{anchor['event_id']}"
            if group_id in existing_ids:
                raise GroupingError("A generated group event_id already exists in the source events table.")
            start = anchor["start_time"]
            minute = start.hour * 60 + start.minute
            label = next((lab.subtype for lab in spec.clock_labels if lab.contains(minute)), spec.unlabelled_subtype)
            out = {c: pd.NA for c in events.columns}
            out.update({
                "participant_id": pid, "source_dataset": anchor["source_dataset"], "event_id": group_id,
                "event_type": spec.output_event_type, "event_subtype": label, "raw_label": None,
                "start_time": start, "end_time": block["end_time"].max() if "end_time" in block else pd.NaT,
                "quality_flags": sorted({code for flags in block["quality_flags"] for code in flags}),
                "source_file": anchor["source_file"], "source_row": anchor["source_row"],
                "source_sheet": anchor.get("source_sheet"), "source_table": anchor.get("source_table"),
            })
            sums, coverage = {}, {}
            for col in spec.sum_attributes:
                parsed = [_number(value) for value in block[col]]
                counts = {f"n_{kind}": sum(status == kind for status, _ in parsed)
                          for kind in ("valid", "missing", "invalid")}
                complete = counts["n_valid"] == len(block)
                try:
                    total = math.fsum(value for _, value in parsed) if complete else None
                except OverflowError as exc:
                    raise GroupingError(f"Attribute total overflowed for {col!r}.") from exc
                sums[col] = out[col] = total
                coverage[col] = {"n_members": len(block), **counts, "coverage": counts["n_valid"] / len(block),
                                 "total_computed": complete}
                coverage_rows.append({"group_event_id": group_id, "attribute": col, **coverage[col]})
            out["raw_attributes"] = json.dumps({"summed": sums, "attribute_coverage": coverage,
                                                 "n_members": len(block), "gap_s": float(spec.gap_s),
                                                 "gap_from": "previous_start"}, sort_keys=True, allow_nan=False)
            grouped_rows.append(out)
            previous = None
            for position, (_, member) in enumerate(block.iterrows()):
                membership_rows.append({
                    "group_event_id": group_id, "member_event_id": member["event_id"], "participant_id": pid,
                    "position": position, "gap_from_previous_s": None if previous is None else
                        (member["start_time"] - previous).total_seconds(),
                    "source_file": member["source_file"], "source_row": member["source_row"],
                    "source_sheet": member.get("source_sheet"), "source_table": member.get("source_table"),
                })
                previous = member["start_time"]
    grouped = pd.DataFrame(grouped_rows, columns=events.columns) if grouped_rows else events.iloc[:0].copy()
    for name in ("start_time", "end_time"):
        if name in grouped:
            grouped[name] = pd.Series(grouped[name], dtype=src["start_time"].dtype)
    grouped["source_row"] = grouped["source_row"].astype("Int64")
    for name in spec.sum_attributes:
        grouped[name] = pd.to_numeric(grouped[name], errors="raise").astype(float)
    membership = pd.DataFrame(membership_rows, columns=GROUP_COLUMNS).astype(
        {"position": "int64", "gap_from_previous_s": "float64", "source_row": "Int64"})
    coverage = pd.DataFrame(coverage_rows, columns=COVERAGE_COLUMNS).astype(
        {"n_members": "int64", "n_valid": "int64", "n_missing": "int64", "n_invalid": "int64",
         "coverage": "float64", "total_computed": bool})
    subtype_counts = grouped["event_subtype"].fillna("(unlabelled)").value_counts().sort_index().to_dict()
    attribute_summary = {}
    for name in spec.sum_attributes:
        rows = coverage.loc[coverage["attribute"] == name]
        attribute_summary[name] = {"n_groups_complete": int(rows["total_computed"].sum()),
                                   "n_groups_incomplete": int((~rows["total_computed"]).sum()),
                                   **{col: int(rows[col].sum()) for col in ("n_valid", "n_missing", "n_invalid")}}
    summary = {"n_source_events": len(src), "n_groups": len(grouped), "n_participants": src["participant_id"].nunique(),
               "subtype_counts": {str(k): int(v) for k, v in subtype_counts.items()},
               "gap_s": float(spec.gap_s), "gap_from": "previous_start", "attributes": attribute_summary}
    return GroupResult(grouped, membership, coverage, summary)


def render_report(spec: GroupingSpec, result: GroupResult, provenance: Mapping[str, Any]) -> str:
    """Aggregate report; participant identities and membership remain in local tables."""
    lines = ["# Event grouping", "",
             f"A new group starts when the gap from the previous event's start exceeds {spec.gap_s:g} seconds. "
             "Clock labels use the timestamp's own clock and the group's first start. This is a configured "
             "analytical choice, not a validated definition. Source events are unchanged.", "",
             "Attribute totals are null if any member value is missing, invalid or nonfinite. Source quality "
             "flags are retained as a union; no missing values are imputed.", "",
             f"- Source event type: `{spec.source_event_type}`", f"- Output event type: `{spec.output_event_type}`",
             f"- Source events: {result.summary['n_source_events']}", f"- Groups: {result.summary['n_groups']}",
             f"- Participants: {result.summary['n_participants']}",
             f"- Config sha256: `{provenance['config_sha256']}`", f"- Code: `{provenance['git_commit']}`", "",
             "| Subtype | Groups |", "|---|---|"]
    for name, count in result.summary["subtype_counts"].items():
        lines.append(f"| {name} | {count} |")
    if not result.summary["subtype_counts"]:
        lines.append("| (none) | 0 |")
    if spec.sum_attributes:
        lines += ["", "| Attribute | Complete groups | Incomplete groups | Missing values | Invalid values |",
                  "|---|---:|---:|---:|---:|"]
        for name, counts in result.summary["attributes"].items():
            lines.append(f"| {name} | {counts['n_groups_complete']} | {counts['n_groups_incomplete']} | "
                         f"{counts['n_missing']} | {counts['n_invalid']} |")
    if spec.note:
        lines += ["", spec.note.strip()]
    return "\n".join(lines + ["", "Grouped events, membership and attribute coverage are participant-level outputs "
                              "and must stay local.", ""])


def group_m1_run(config_path: str | Path, m1_dir: str | Path, out_dir: str | Path,
                 base_dir: str | Path) -> GroupResult:
    """Read a finished ingestion run and write derived tables to unused output paths."""
    spec = load_grouping(config_path)
    m1, out = Path(m1_dir), Path(out_dir)
    events_path, source_manifest = m1 / "events.parquet", m1 / "_provenance" / "manifest.json"
    inputs = (events_path, source_manifest, Path(config_path))
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Grouping input not found: {path}")
    manifest = RunManifest("group-events", base_dir)
    # Preflight every path before producing files. Existing files (including aliases
    # of input paths) are never replaced; reruns use a fresh output directory.
    for name in OUTPUT_FILES:
        path = out / name
        manifest._rel(path)
        if path.exists() or path.is_symlink():
            raise GroupingError(f"Output already exists: {path}. Choose a fresh output directory.")
    for path in inputs:
        manifest.add_input(path)
    upstream = json.loads(source_manifest.read_text(encoding="utf-8"))
    if not isinstance(upstream, dict):
        raise GroupingError("The ingestion manifest must be a JSON object.")
    manifest.data["annotations"] = upstream.get("annotations", {})
    manifest.add_config("grouping", spec.to_dict())
    manifest.set_source({"m1_dir": manifest._rel(m1), "parameters": spec.to_dict()})
    result = group_events(pd.read_parquet(events_path), spec)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("grouped_events", result.events), ("membership", result.membership),
                        ("attribute_coverage", result.attribute_coverage)):
        path = out / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        manifest.add_output(path, table=name, rows=len(frame))
    report = render_report(spec, result, {"config_sha256": config_hash(spec.to_dict()),
                                         "git_commit": manifest.data["git_commit"]})
    (out / "group_report.md").write_text(report, encoding="utf-8")
    manifest.add_output(out / "group_report.md")
    (out / "group_summary.json").write_text(json.dumps(result.summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                            encoding="utf-8")
    manifest.add_output(out / "group_summary.json")
    manifest.write(out / "group_manifest.json")
    return result
