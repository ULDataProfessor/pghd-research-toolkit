"""Descriptive, traceable comparison of two streams recording one concept in one unit.

No resampling, imputation, unit conversion or automatic quality-flag filtering is performed.
Nearest pairing is chronological and greedy, with no reuse of a right-hand observation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from .provenance import RunManifest, config_hash
from .sampling import InclusionPolicy, ORIGIN_LABELS, origin_labels, select_observations


class AgreementError(ValueError):
    """Raised when an agreement configuration or its inputs cannot be applied."""


@dataclass(frozen=True)
class AgreementSpec:
    left_stream: str
    right_stream: str
    pairing: str
    tolerance_s: float
    concept: str | None
    inclusion_policy: str

    def __post_init__(self) -> None:
        for key in ("left_stream", "right_stream"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise AgreementError(f"{key} must be a non-empty string.")
        if self.left_stream == self.right_stream:
            raise AgreementError("left_stream and right_stream must name different streams.")
        if self.pairing not in ("exact_timestamp", "nearest"):
            raise AgreementError("pairing must be 'exact_timestamp' or 'nearest'.")
        if (isinstance(self.tolerance_s, bool) or not isinstance(self.tolerance_s, Real)
                or not math.isfinite(self.tolerance_s) or self.tolerance_s < 0):
            raise AgreementError("tolerance_s must be a finite number of seconds >= 0.")
        if self.pairing == "exact_timestamp" and self.tolerance_s != 0:
            raise AgreementError("exact_timestamp pairing does not use a tolerance; omit tolerance_s or set it to 0.")
        if self.concept is not None and (not isinstance(self.concept, str) or not self.concept.strip()):
            raise AgreementError("concept must be null or a non-empty string.")
        try:
            policy = InclusionPolicy(self.inclusion_policy)
        except (ValueError, TypeError) as exc:
            raise AgreementError("inclusion_policy must be 'native_only', 'native_and_unknown' or 'all'.") from exc
        object.__setattr__(self, "inclusion_policy", policy.value)
        object.__setattr__(self, "tolerance_s", float(self.tolerance_s))

    def to_dict(self) -> dict[str, Any]:
        return {"left_stream": self.left_stream, "right_stream": self.right_stream, "pairing": self.pairing,
                "tolerance_s": self.tolerance_s, "concept": self.concept, "inclusion_policy": self.inclusion_policy}


def load_agreement(path: str | Path) -> AgreementSpec:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping) or set(data) != {"agreement"} or not isinstance(data["agreement"], Mapping):
        raise AgreementError("Agreement config must be a mapping with only an 'agreement' key.")
    spec = data["agreement"]
    unknown = set(spec) - {"left_stream", "right_stream", "pairing", "tolerance_s", "concept", "inclusion_policy"}
    if unknown:
        raise AgreementError(f"Unknown agreement keys: {sorted(unknown, key=str)}.")
    required = {"left_stream", "right_stream", "inclusion_policy"} - set(spec)
    if required:
        raise AgreementError(f"Missing agreement keys: {sorted(required)}.")
    pairing = spec.get("pairing", "exact_timestamp")
    if pairing == "nearest" and "tolerance_s" not in spec:
        raise AgreementError("nearest pairing requires tolerance_s (seconds, >= 0).")
    return AgreementSpec(spec["left_stream"], spec["right_stream"], pairing, spec.get("tolerance_s", 0),
                         spec.get("concept"), spec["inclusion_policy"])


_REQUIRED = ("participant_id", "stream_id", "concept", "unit", "timestamp", "value", "is_interpolated")
_LINEAGE = ("source_dataset", "source_file", "source_sheet", "source_table", "source_row", "source_column",
            "raw_value", "quality_flags")
_SIDE_COLUMNS = ("observation_row", "stream_id", "timestamp", "value", "is_interpolated") + _LINEAGE
_CAVEAT = (
    "These summaries pool repeated observations and weight participants by their number of pairs. "
    "Mean difference ± 1.96 sample SD describes the observed differences only: it is not a confidence interval, "
    "does not adjust for within-participant dependence, and does not establish clinical interchangeability "
    "or future agreement. No independence or normality assessment is performed."
)


def _origin_counts(side: pd.DataFrame) -> dict[str, int]:
    labels = origin_labels(side["is_interpolated"])
    return {label: int((labels == label).sum()) for label in ORIGIN_LABELS}


def _side(observations: pd.DataFrame, stream: str, concept: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    side = observations.loc[observations.stream_id == stream].copy()
    if side.empty:
        raise AgreementError(f"Stream {stream!r} has no observations.")
    counts: dict[str, Any] = {"n_stream_rows": len(side)}
    if concept is not None:
        side = side.loc[side.concept == concept].copy()
    counts["n_rows_excluded_other_concept"] = counts["n_stream_rows"] - len(side)
    counts["n_selected_rows"] = len(side)
    if side.empty:
        raise AgreementError(f"Stream {stream!r} has no observations for concept {concept!r}.")
    return side, counts


def _eligible(side: pd.DataFrame, counts: dict[str, Any], policy: str) -> pd.DataFrame:
    counts["sampling_origin_selected"] = _origin_counts(side)
    missing = side.timestamp.isna()
    counts["n_rows_excluded_missing_timestamp"] = int(missing.sum())
    side = side.loc[~missing].copy()
    # Detect repeated timestamps before filtering values or origin: a bad row cannot disambiguate its twin.
    duplicated = side.duplicated(["participant_id", "timestamp"], keep=False)
    counts["n_rows_excluded_duplicate_timestamp"] = int(duplicated.sum())
    side = side.loc[~duplicated].copy()
    finite = side.value.map(lambda value: isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                            and math.isfinite(value)).astype(bool)
    counts["n_rows_excluded_invalid_value"] = int((~finite).sum())
    side = side.loc[finite].copy()
    admitted = select_observations(side, policy).copy()
    counts["n_rows_excluded_sampling_policy"] = len(side) - len(admitted)
    counts["n_eligible_rows"] = len(admitted)
    counts["sampling_origin_eligible"] = _origin_counts(admitted)
    admitted["value"] = admitted.value.astype(float)
    return admitted.sort_values(["participant_id", "timestamp"], kind="mergesort")


def _pair_exact(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    columns = ["participant_id", "timestamp", "observation_row"]
    pairs = left[columns].merge(right[columns], on=["participant_id", "timestamp"], suffixes=("_left", "_right"),
                               validate="one_to_one")
    return pairs[["observation_row_left", "observation_row_right"]]


def _pair_nearest(left: pd.DataFrame, right: pd.DataFrame, tolerance_s: float) -> pd.DataFrame:
    """Chronological left rows claim the nearest unused right; earlier right timestamps break equal-distance ties.

    This greedy rule is deterministic, not a global maximum-cardinality or minimum-distance assignment.
    Integer nanoseconds avoid rounding sub-microsecond differences or overflowing timestamp subtraction.
    """
    rows = []
    tolerance_ns = int(Decimal(str(tolerance_s)) * 1_000_000_000)
    rights = {pid: group for pid, group in right.groupby("participant_id", sort=False)}
    for pid, lgrp in left.groupby("participant_id", sort=True):
        rgrp = rights.get(pid)
        if rgrp is None:
            continue
        rtimes = rgrp.timestamp.array.asi8
        rids = rgrp.observation_row.to_numpy()
        used = np.zeros(len(rgrp), dtype=bool)
        for lt, lid in zip(lgrp.timestamp.array.asi8, lgrp.observation_row):
            lt = int(lt)
            pos = int(np.searchsorted(rtimes, lt))
            j, k = pos - 1, pos
            # Walk outward in distance order and stop at the first eligible unused observation.
            while j >= 0 or k < len(rtimes):
                dj = lt - int(rtimes[j]) if j >= 0 else math.inf
                dk = int(rtimes[k]) - lt if k < len(rtimes) else math.inf
                if min(dj, dk) > tolerance_ns:
                    break
                if dj <= dk:
                    chosen = j
                    j -= 1
                else:
                    chosen = k
                    k += 1
                if used[chosen]:
                    continue
                used[chosen] = True
                rows.append((lid, rids[chosen]))
                break
    return pd.DataFrame(rows, columns=["observation_row_left", "observation_row_right"], dtype="int64")


@dataclass
class AgreementResult:
    pairs: pd.DataFrame
    summary: dict[str, Any]


def agree(observations: pd.DataFrame, spec: AgreementSpec) -> AgreementResult:
    """Compare standardised observations under an explicit sampling-origin policy.

    ``observation_row_*`` are 1-based positions in the input table, independent of its index labels.
    Existing source lineage, raw values and quality flags are retained when present.
    """
    if not isinstance(spec, AgreementSpec):
        raise AgreementError("spec must be an AgreementSpec.")
    missing = set(_REQUIRED) - set(observations.columns)
    if missing:
        raise AgreementError(f"Observations table is missing columns: {sorted(missing)}.")
    if not observations.columns.is_unique:
        raise AgreementError("Observations table must have unique column names.")
    obs = observations.loc[:, [col for col in _REQUIRED + _LINEAGE if col in observations]].reset_index(drop=True).copy()
    obs["observation_row"] = np.arange(1, len(obs) + 1, dtype="int64")
    for col in _LINEAGE:
        if col not in obs:
            obs[col] = pd.Series([None] * len(obs), dtype=object)
    left, lc = _side(obs, spec.left_stream, spec.concept)
    right, rc = _side(obs, spec.right_stream, spec.concept)
    selected = pd.concat([left, right])
    for col in ("participant_id", "concept", "unit"):
        valid = selected[col].map(lambda value: isinstance(value, str) and bool(value.strip()))
        if not valid.all():
            raise AgreementError(f"Selected observations require non-empty {col} values.")
    if selected.concept.nunique() != 1:
        raise AgreementError("Selected streams must record one matching concept; declare concept to select one.")
    if selected.unit.nunique() != 1:
        raise AgreementError("Selected streams must use one common unit; no implicit conversion is performed.")
    if not (isinstance(selected.timestamp.dtype, pd.DatetimeTZDtype)
            or pd.api.types.is_datetime64_dtype(selected.timestamp.dtype)):
        raise AgreementError("Timestamps must have one datetime dtype and a common timezone policy; strings are not parsed.")
    try:
        for side in (left, right):
            side["timestamp"] = side.timestamp.dt.as_unit("ns")
            flags = side.is_interpolated
            valid = flags.map(lambda value: pd.isna(value) or isinstance(value, (bool, np.bool_)))
            if not valid.all():
                raise AgreementError("is_interpolated must contain booleans or missing values.")
            side["is_interpolated"] = flags.astype("boolean")
    except (ValueError, TypeError, OverflowError) as exc:
        raise AgreementError(f"Invalid timestamp or sampling-origin values: {exc}") from exc
    left = _eligible(left, lc, spec.inclusion_policy)
    right = _eligible(right, rc, spec.inclusion_policy)
    matches = _pair_exact(left, right) if spec.pairing == "exact_timestamp" else _pair_nearest(left, right, spec.tolerance_s)
    pairs = matches.merge(left[["participant_id", "concept", "unit"] + list(_SIDE_COLUMNS)].rename(
        columns={col: f"{col}_left" for col in _SIDE_COLUMNS}), on="observation_row_left", validate="one_to_one")
    pairs = pairs.merge(right[list(_SIDE_COLUMNS)].rename(columns={col: f"{col}_right" for col in _SIDE_COLUMNS}),
                        on="observation_row_right", validate="one_to_one")
    pairs = pairs.sort_values(["participant_id", "timestamp_left"], kind="mergesort").reset_index(drop=True)
    pairs["time_difference_s_right_minus_left"] = pd.Series(
        [(int(r) - int(l)) / 1e9 for l, r in zip(pairs.timestamp_left.array.asi8, pairs.timestamp_right.array.asi8)],
        dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        pairs["difference"] = pairs.value_left - pairs.value_right
        diff = pairs.difference
        bias = float(diff.mean()) if len(diff) else None
        sd = float(diff.std(ddof=1)) if len(diff) >= 2 else None
        low = None if sd is None else bias - 1.96 * sd
        high = None if sd is None else bias + 1.96 * sd
    if not np.isfinite(diff).all() or any(v is not None and not math.isfinite(v) for v in (bias, sd, low, high)):
        raise AgreementError("Paired differences or summary statistics exceed the finite floating-point range.")
    for counts, suffix in ((lc, "left"), (rc, "right")):
        counts["n_matched_rows"] = len(pairs)
        counts["n_unmatched_rows"] = counts["n_eligible_rows"] - len(pairs)
        labels = origin_labels(pairs[f"is_interpolated_{suffix}"])
        counts["sampling_origin_matched"] = {label: int((labels == label).sum()) for label in ORIGIN_LABELS}
    summary = {
        **spec.to_dict(), "concept": selected.concept.iloc[0], "unit": selected.unit.iloc[0],
        "duplicate_timestamp_policy": "exclude_all", "left": lc, "right": rc,
        "n_pairs": len(pairs), "n_participants_with_a_pair": int(pairs.participant_id.nunique()),
        "bias_left_minus_right": bias, "sd_difference": sd, "loa_low": low, "loa_high": high,
        "interpretation": _CAVEAT,
    }
    return AgreementResult(pairs, summary)


def _fmt(value: Any) -> str:
    return "not computed" if value is None else f"{value:.4g}"


def render_report(result: AgreementResult, provenance: Mapping[str, Any]) -> str:
    s = result.summary
    lines = [
        "# Stream agreement", "", "Descriptive comparison of two streams; differences are left minus right.", "",
        f"- Left stream: `{s['left_stream']}`", f"- Right stream: `{s['right_stream']}`",
        f"- Concept: `{s['concept']}`; common unit: `{s['unit']}`",
        f"- Pairing: `{s['pairing']}`; tolerance: {s['tolerance_s']:g} seconds",
        f"- Sampling-origin inclusion policy: `{s['inclusion_policy']}`",
        f"- Pairs: {s['n_pairs']}; participants with a pair: {s['n_participants_with_a_pair']}", "",
        "| Row accounting (sequential, disjoint exclusions) | Left | Right |", "|---|---:|---:|",
    ]
    for label, key in (
        ("Input stream rows", "n_stream_rows"), ("Other concept", "n_rows_excluded_other_concept"),
        ("Missing timestamp", "n_rows_excluded_missing_timestamp"),
        ("Repeated timestamp", "n_rows_excluded_duplicate_timestamp"),
        ("Missing, nonnumeric or nonfinite value", "n_rows_excluded_invalid_value"),
        ("Sampling policy exclusion", "n_rows_excluded_sampling_policy"),
        ("Eligible", "n_eligible_rows"), ("Matched", "n_matched_rows"), ("Unmatched", "n_unmatched_rows"),
    ):
        lines.append(f"| {label} | {s['left'][key]} | {s['right'][key]} |")
    lines += ["", "| Sampling origin | Matched left | Matched right |", "|---|---:|---:|"]
    for label in ORIGIN_LABELS:
        lines.append(f"| {label} | {s['left']['sampling_origin_matched'][label]} | "
                     f"{s['right']['sampling_origin_matched'][label]} |")
    lines += [
        "", f"- Mean difference: {_fmt(s['bias_left_minus_right'])}",
        f"- Sample SD of differences: {_fmt(s['sd_difference'])}",
        f"- Descriptive limits (mean ± 1.96 SD): {_fmt(s['loa_low'])} to {_fmt(s['loa_high'])}", "", _CAVEAT, "",
        "SD and limits are omitted for fewer than two pairs. All rows at a repeated participant/timestamp key "
        "are excluded before value and sampling-policy filtering. Quality flags are retained, not automatically "
        "filtered. Nothing is resampled, imputed or converted.", "",
        "Nearest pairing processes left rows chronologically and claims the nearest unused right row within "
        "the inclusive tolerance; an earlier right timestamp wins a tie. This greedy policy may leave possible "
        "pairs unmatched and can change when the left and right streams are swapped.", "",
        f"- Config sha256: `{provenance['config_sha256']}`",
        f"- M1 manifest sha256: `{provenance['m1_manifest_sha256']}`",
        f"- Code: `{provenance['git_commit']}`", "",
        "The pair table contains participant-level values and source lineage and must stay local. "
        "This report contains aggregate counts and summaries only.", "",
    ]
    return "\n".join(lines)


def agree_m1_run(config_path: str | Path, m1_dir: str | Path, out_dir: str | Path,
                 base_dir: str | Path) -> AgreementResult:
    """Write a comparison to an absent or empty directory; existing files are never overwritten."""
    config_path, m1, out = Path(config_path).resolve(), Path(m1_dir).resolve(), Path(out_dir).resolve()
    inputs = [m1 / "observations.parquet", m1 / "_provenance" / "manifest.json", config_path]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(f"Agreement input not found: {path}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AgreementError("Agreement output directory must be absent or empty; existing files are not overwritten.")
    manifest = RunManifest("agree", base_dir)
    for path in inputs:
        manifest.add_input(path)
    # Validate every output path against the provenance root before creating files.
    names = ("pairs.parquet", "agreement_summary.json", "agreement_report.md", "agreement_manifest.json")
    for name in names:
        manifest._rel(out / name)
    spec = load_agreement(config_path)
    result = agree(pd.read_parquet(inputs[0]), spec)
    manifest.add_config("agreement", spec.to_dict())
    manifest.set_source({"m1_dir": manifest._rel(m1), "parameters": spec.to_dict(),
                         "concept": result.summary["concept"], "unit": result.summary["unit"],
                         "duplicate_timestamp_policy": "exclude_all", "pair_row_number_basis": "1-based input table position"})
    report = render_report(result, {"config_sha256": config_hash(spec.to_dict()),
                                    "m1_manifest_sha256": manifest.data["inputs"][1]["sha256"],
                                    "git_commit": manifest.data["git_commit"]})
    summary_json = json.dumps(result.summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    result.pairs.to_parquet(out / "pairs.parquet", index=False)
    manifest.add_output(out / "pairs.parquet", table="pairs", rows=len(result.pairs))
    (out / "agreement_summary.json").write_text(summary_json, encoding="utf-8")
    manifest.add_output(out / "agreement_summary.json")
    (out / "agreement_report.md").write_text(report, encoding="utf-8")
    manifest.add_output(out / "agreement_report.md")
    manifest.write(out / "agreement_manifest.json")
    return result
