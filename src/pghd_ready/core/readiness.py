"""Assess existing profile metrics against a researcher's explicit thresholds.

No default thresholds, imputations or universal eligibility decisions are supplied.
Unavailable metrics remain NOT_ASSESSED, including absent required streams.
"""

from __future__ import annotations

import json
import math
import numbers
import operator
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .provenance import RunManifest, config_hash, sha256_file

OPERATORS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le,
             "==": operator.eq, "!=": operator.ne}
STATUSES = ("PASS", "WARN", "NOT_ASSESSED", "FAIL")
EXIT_CODES = {"PASS": 0, "WARN": 0, "FAIL": 2, "NOT_ASSESSED": 3}
COUNT_METRICS = {"n_observations", "n_value_missing", "n_timestamp_missing", "n_duplicate_timestamp_rows",
                 "n_distinct_timestamps", "n_gaps"}
GAP_METRICS = {"n_gaps", "total_gap_hours", "longest_gap_hours"}
METRICS = COUNT_METRICS | GAP_METRICS | {"observed_span_hours", "slot_coverage", "value_present_fraction",
                                       "value_missing_fraction", "timestamp_missing_fraction",
                                       "duplicate_timestamp_fraction"}
LEDGER_COLUMNS = ["participant_id", "stream_id", "rule_id", "metric", "value", "warn_op", "warn_threshold",
                  "fail_op", "fail_threshold", "status", "reason"]
OUTPUT_FILES = ("readiness_ledger.parquet", "participant_stream_status.parquet", "readiness_summary.json",
                "readiness_report.md", "readiness_manifest.json")


class ReadinessError(ValueError):
    """Raised for invalid configuration or a malformed profile input."""


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Threshold:
    op: str
    threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATORS:
            raise ReadinessError(f"Threshold op must be one of {list(OPERATORS)}.")
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, numbers.Real)
                or not math.isfinite(self.threshold)):
            raise ReadinessError("Threshold must be a finite number, not a boolean or numeric string.")

    def matches(self, value: float) -> bool:
        return bool(OPERATORS[self.op](value, self.threshold))

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "threshold": float(self.threshold)}


@dataclass(frozen=True)
class Rule:
    id: str
    metric: str
    warn: Threshold | None = None
    fail: Threshold | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or re.fullmatch(r"[a-z][a-z0-9_]*", self.id) is None:
            raise ReadinessError("Rule id must be a non-empty lower_snake_case name.")
        if not isinstance(self.metric, str) or self.metric not in METRICS:
            raise ReadinessError(f"Unknown metric {self.metric!r}; supported metrics: {sorted(METRICS)}.")
        if self.warn is None and self.fail is None:
            raise ReadinessError("Each rule must declare a warn or fail threshold (or both).")
        if any(value is not None and not isinstance(value, Threshold) for value in (self.warn, self.fail)):
            raise ReadinessError("warn and fail must be Threshold objects or null.")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "metric": self.metric,
                "warn": None if self.warn is None else self.warn.to_dict(),
                "fail": None if self.fail is None else self.fail.to_dict()}


@dataclass(frozen=True)
class ReadinessSpec:
    required_streams: tuple[str, ...]
    rules: tuple[Rule, ...]
    note: str | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.required_streams, (tuple, list)) or not self.required_streams
                or not all(_nonempty(s) for s in self.required_streams)):
            raise ReadinessError("required_streams must be a non-empty list of stream names.")
        if len(set(self.required_streams)) != len(self.required_streams):
            raise ReadinessError("required_streams must not contain duplicates.")
        if not isinstance(self.rules, (tuple, list)) or not self.rules or not all(isinstance(r, Rule) for r in self.rules):
            raise ReadinessError("rules must be a non-empty list of Rule objects.")
        if len({r.id for r in self.rules}) != len(self.rules):
            raise ReadinessError("Rule ids must be unique.")
        if self.note is not None and not isinstance(self.note, str):
            raise ReadinessError("note must be null or a string.")

    def to_dict(self) -> dict[str, Any]:
        return {"required_streams": list(self.required_streams), "rules": [r.to_dict() for r in self.rules],
                "note": self.note}


def load_readiness(path: str | Path) -> ReadinessSpec:
    try:
        with open(path, encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ReadinessError(f"Invalid readiness YAML: {exc}") from exc
    if not isinstance(document, dict) or set(document) != {"readiness"} or not isinstance(document["readiness"], dict):
        raise ReadinessError("Configuration must contain only a 'readiness' mapping.")
    spec = document["readiness"]
    if set(spec) - {"required_streams", "rules", "note"}:
        raise ReadinessError("Unknown readiness configuration key.")
    if not isinstance(spec.get("required_streams"), list) or not isinstance(spec.get("rules"), list):
        raise ReadinessError("required_streams and rules must be explicit lists.")
    rules = []
    for item in spec["rules"]:
        if (not isinstance(item, dict) or not {"id", "metric"} <= set(item)
                or set(item) - {"id", "metric", "warn", "fail"}):
            raise ReadinessError("Rules require id and metric, and optional warn/fail conditions only.")
        thresholds = {}
        for name in ("warn", "fail"):
            value = item.get(name)
            if value is not None:
                if not isinstance(value, dict) or set(value) != {"op", "threshold"}:
                    raise ReadinessError(f"{name} requires exactly op and threshold.")
                thresholds[name] = Threshold(**value)
        rules.append(Rule(item["id"], item["metric"], **thresholds))
    return ReadinessSpec(tuple(spec["required_streams"]), tuple(rules), spec.get("note"))


class _Unavailable(Exception):
    pass


def _number(row: pd.Series, name: str, *, count: bool = False) -> float:
    if name not in row:
        raise _Unavailable(f"missing_metric_column:{name}")
    value = row[name]
    if not pd.api.types.is_scalar(value):
        raise _Unavailable(f"invalid_metric:{name}")
    if pd.isna(value):
        raise _Unavailable(f"missing_metric_value:{name}")
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0 or (count and value != int(value))):
        raise _Unavailable(f"invalid_metric:{name}")
    return float(value)


def _distinct_timestamps(row: pd.Series, n: float) -> float:
    missing = _number(row, "n_timestamp_missing", count=True)
    if missing > n:
        raise _Unavailable("invalid_metric:n_timestamp_missing")
    available = n - missing
    distinct = _number(row, "n_distinct_timestamps", count=True)
    if distinct > available or (available > 0 and distinct == 0):
        raise _Unavailable("invalid_metric:n_distinct_timestamps")
    return distinct


def _metric(row: pd.Series, name: str) -> float:
    n = _number(row, "n_observations", count=True)
    if name == "n_observations":
        return n
    if n == 0:
        raise _Unavailable("no_observations")
    if name in {"value_missing_fraction", "timestamp_missing_fraction"}:
        column = "n_value_missing" if name == "value_missing_fraction" else "n_timestamp_missing"
        missing = _number(row, column, count=True)
        if missing > n:
            raise _Unavailable(f"invalid_metric:{column}")
        return missing / n
    if name in {"n_duplicate_timestamp_rows", "duplicate_timestamp_fraction"}:
        timestamp_missing = _number(row, "n_timestamp_missing", count=True)
        if timestamp_missing > n:
            raise _Unavailable("invalid_metric:n_timestamp_missing")
        available = n - timestamp_missing
        if available == 0:
            raise _Unavailable("no_timestamps")
        duplicates = _number(row, "n_duplicate_timestamp_rows", count=True)
        if duplicates >= available:
            raise _Unavailable("invalid_metric:n_duplicate_timestamp_rows")
        return duplicates / available if name == "duplicate_timestamp_fraction" else duplicates
    if name == "n_distinct_timestamps":
        return _distinct_timestamps(row, n)
    if name in GAP_METRICS | {"slot_coverage"}:
        expected = _number(row, "expected_interval_s")
        basis = row.get("expected_interval_basis")
        if expected <= 0 or not isinstance(basis, str) or basis not in {"documented", "configured"}:
            raise _Unavailable("expected_interval_unavailable")
        distinct = _distinct_timestamps(row, n)
        if distinct < (2 if name in GAP_METRICS else 1):
            raise _Unavailable("insufficient_timestamps")
    if name == "value_present_fraction" and _number(row, "source_rows", count=True) == 0:
        raise _Unavailable("no_source_rows")
    value = _number(row, name, count=name in COUNT_METRICS)
    if name in {"n_value_missing", "n_timestamp_missing", "n_distinct_timestamps"} and value > n:
        raise _Unavailable(f"invalid_metric:{name}")
    if name == "n_gaps" and value >= distinct:
        raise _Unavailable("invalid_metric:n_gaps")
    if name == "slot_coverage" and value > 1:
        raise _Unavailable("invalid_metric:slot_coverage")
    return value


def _overall(statuses) -> str:
    values = set(statuses)
    return next((status for status in reversed(STATUSES) if status in values), "NOT_ASSESSED")


def _counts(statuses) -> dict[str, int]:
    values = pd.Series(list(statuses), dtype=object).value_counts()
    return {status: int(values.get(status, 0)) for status in STATUSES}


@dataclass
class ReadinessResult:
    ledger: pd.DataFrame
    participant_stream_status: pd.DataFrame
    summary: dict[str, Any]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.summary["overall_status"]]


def assess_profile(profile: pd.DataFrame, spec: ReadinessSpec) -> ReadinessResult:
    """Apply every rule to required streams for every participant appearing in the profile."""
    if not profile.columns.is_unique or not {"participant_id", "stream_id"} <= set(profile.columns):
        raise ReadinessError("Profile needs unique columns including participant_id and stream_id.")
    for name in ("participant_id", "stream_id"):
        if not profile[name].map(_nonempty).all():
            raise ReadinessError(f"Profile {name} values must be non-empty strings.")
    if profile.duplicated(["participant_id", "stream_id"]).any():
        raise ReadinessError("Profile must contain at most one row per participant and stream.")
    participants = sorted(profile["participant_id"].unique())
    indexed = profile.set_index(["participant_id", "stream_id"])
    rows = []
    for pid in participants or [None]:
        for sid in spec.required_streams:
            present = pid is not None and (pid, sid) in indexed.index
            row = indexed.loc[(pid, sid)] if present else None
            for rule in spec.rules:
                value, status = None, "NOT_ASSESSED"
                reason = "empty_profile" if pid is None else "missing_required_stream"
                if present:
                    try:
                        value = _metric(row, rule.metric)
                    except _Unavailable as exc:
                        reason = str(exc)
                    else:
                        if rule.fail is not None and rule.fail.matches(value):
                            status, reason = "FAIL", "fail_threshold_matched"
                        elif rule.warn is not None and rule.warn.matches(value):
                            status, reason = "WARN", "warn_threshold_matched"
                        else:
                            status, reason = "PASS", "no_threshold_matched"
                rows.append({"participant_id": pid, "stream_id": sid, "rule_id": rule.id, "metric": rule.metric,
                             "value": value, "warn_op": None if rule.warn is None else rule.warn.op,
                             "warn_threshold": None if rule.warn is None else rule.warn.threshold,
                             "fail_op": None if rule.fail is None else rule.fail.op,
                             "fail_threshold": None if rule.fail is None else rule.fail.threshold,
                             "status": status, "reason": reason})
    ledger = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    for name in ("value", "warn_threshold", "fail_threshold"):
        ledger[name] = ledger[name].astype(float)
    rollup = ledger.groupby(["participant_id", "stream_id"], dropna=False, sort=True)["status"].agg(_overall).reset_index()
    streams = {}
    for sid in spec.required_streams:
        checks = ledger.loc[ledger.stream_id == sid]
        participants_for_stream = rollup.loc[rollup.stream_id == sid]
        streams[sid] = {"overall_status": _overall(checks.status),
                        "participant_stream_status_counts": _counts(participants_for_stream.status),
                        "rule_status_counts": _counts(checks.status)}
    summary = {"overall_status": _overall(ledger.status), "n_participants": len(participants),
               "n_required_streams": len(spec.required_streams), "n_rules": len(spec.rules),
               "rule_status_counts": _counts(ledger.status),
               "participant_stream_status_counts": _counts(rollup.status), "streams": streams,
               "rules": {rule.id: {"metric": rule.metric, "status_counts": _counts(
                   ledger.loc[ledger.rule_id == rule.id, "status"])} for rule in spec.rules}}
    return ReadinessResult(ledger, rollup, summary)


def render_report(result: ReadinessResult, spec: ReadinessSpec, provenance: dict[str, Any]) -> str:
    lines = ["# Research readiness checks", "", f"Overall status: **{result.summary['overall_status']}**", "",
             "These results apply only to the declared metric rules. They do not establish general suitability "
             "for research. Observations and profiles were not changed. Unavailable metrics are NOT_ASSESSED.", "",
             f"- Participants represented in the profile: {result.summary['n_participants']}",
             f"- Config sha256: `{provenance['config_sha256']}`", f"- Code: `{provenance['git_commit']}`", "",
             "## Configured rules", "", "Fail conditions take precedence over warn conditions.", "",
             "| Rule | Metric | Warn condition | Fail condition |", "|---|---|---|---|"]
    def condition(value):
        return "—" if value is None else f"{value.op} {value.threshold:g}"
    for rule in spec.rules:
        lines.append(f"| {rule.id} | {rule.metric} | {condition(rule.warn)} | {condition(rule.fail)} |")
    lines += ["", "## Required streams", "", "Counts below are participant/stream outcomes. An empty profile "
              "has one NOT_ASSESSED placeholder per required stream, with no participant identity.", "",
              "| Stream | Overall | PASS | WARN | NOT_ASSESSED | FAIL |", "|---|---|---:|---:|---:|---:|"]
    for sid, counts in result.summary["streams"].items():
        values = counts["participant_stream_status_counts"]
        lines.append(f"| {sid} | {counts['overall_status']} | " + " | ".join(str(values[s]) for s in STATUSES) + " |")
    if spec.note:
        lines += ["", spec.note.strip()]
    lines += ["", "The ledger and participant/stream status table contain participant-level information and must "
              "stay local. PASS means only that no configured condition matched; it does not assess omitted metrics.", ""]
    return "\n".join(lines)


def assess_profile_run(profile_dir: str | Path, config_path: str | Path, out_dir: str | Path,
                       base_dir: str | Path) -> ReadinessResult:
    """Assess a checksummed profile and create a fresh, reproducible output bundle."""
    spec = load_readiness(config_path)
    source, out = Path(profile_dir), Path(out_dir)
    profile_path, profile_manifest = source / "stream_profile.parquet", source / "profile_manifest.json"
    inputs = (profile_path, profile_manifest, Path(config_path))
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Readiness input not found: {path}")
    manifest = RunManifest("assess", base_dir)
    for name in OUTPUT_FILES:
        destination = out / name
        manifest._rel(destination)
        if destination.exists() or destination.is_symlink():
            raise ReadinessError(f"Output already exists: {destination}. Choose a fresh output directory.")
    for path in inputs:
        manifest.add_input(path)
    upstream = json.loads(profile_manifest.read_text(encoding="utf-8"))
    if not isinstance(upstream, dict) or upstream.get("run_name") != "profile":
        raise ReadinessError("Expected a profile run manifest.")
    outputs = upstream.get("outputs")
    if not isinstance(outputs, list):
        raise ReadinessError("Profile manifest is missing output checksums.")
    entries = [entry for entry in outputs if isinstance(entry, dict) and entry.get("table") == "stream_profile"]
    if len(entries) != 1 or entries[0].get("sha256") != sha256_file(profile_path):
        raise ReadinessError("stream_profile checksum does not match the profile manifest.")
    result = assess_profile(pd.read_parquet(profile_path), spec)
    manifest.add_config("readiness", spec.to_dict())
    manifest.set_source({"profile_dir": manifest._rel(source), "parameters": spec.to_dict(),
                         "profile_parameters": upstream.get("source", {}).get("parameters", {}),
                         "status_precedence": list(reversed(STATUSES)), "exit_codes": EXIT_CODES})
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("readiness_ledger", result.ledger), ("participant_stream_status", result.participant_stream_status)):
        path = out / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        manifest.add_output(path, table=name, rows=len(frame))
    (out / "readiness_summary.json").write_text(json.dumps(result.summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                                encoding="utf-8")
    manifest.add_output(out / "readiness_summary.json")
    report = render_report(result, spec, {"config_sha256": config_hash(spec.to_dict()),
                                          "git_commit": manifest.data["git_commit"]})
    (out / "readiness_report.md").write_text(report, encoding="utf-8")
    manifest.add_output(out / "readiness_report.md")
    manifest.write(out / "readiness_manifest.json")
    return result
