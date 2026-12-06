"""Stream agreement uses synthetic observations only."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from pghd_ready.cli import main
from pghd_ready.core.agreement import AgreementError, AgreementSpec, agree, agree_m1_run, load_agreement
from pghd_ready.core.provenance import RunManifest, config_hash, sha256_file


def _obs(rows):
    df = pd.DataFrame(rows, columns=["participant_id", "stream_id", "concept", "timestamp", "value"])
    df["timestamp"] = pd.to_datetime(df.timestamp, format="ISO8601", utc=True)
    df["unit"] = "unit_a"
    df["is_interpolated"] = pd.array([False] * len(df), dtype="boolean")
    df["source_dataset"] = "synthetic"
    df["source_file"] = df.stream_id + ".csv"
    df["source_row"] = pd.array(range(2, len(df) + 2), dtype="Int64")
    df["source_column"] = "signal"
    df["raw_value"] = df.value.map(str)
    df["quality_flags"] = [[] for _ in rows]
    return df


def _spec(**updates):
    args = {"left_stream": "left", "right_stream": "right", "pairing": "exact_timestamp", "tolerance_s": 0,
            "concept": None, "inclusion_policy": "all"}
    return AgreementSpec(**(args | updates))


def _simple():
    return _obs([
        ("p1", "left", "signal", "2024-01-01 00:00", 10),
        ("p1", "right", "signal", "2024-01-01 00:00", 8),
    ])


def test_exact_pairs_report_bias_limits_and_traceability():
    obs = _obs([
        ("p1", "left", "signal", "2024-01-01 00:00", 10),
        ("p1", "left", "signal", "2024-01-01 00:05", 20),
        ("p1", "right", "signal", "2024-01-01 00:00", 8),
        ("p1", "right", "signal", "2024-01-01 00:05", 14),
        ("p2", "left", "signal", "2024-01-01 00:00", 5),
        ("p2", "right", "signal", "2024-01-01 00:00", 5),
    ])
    obs.index = [7] * len(obs)  # Row positions remain distinct even with a nonunique caller index.
    obs.iloc[0, obs.columns.get_loc("quality_flags")] = ["suspected_spike"]
    result = agree(obs, _spec())
    assert result.summary["n_pairs"] == 3
    assert result.summary["n_participants_with_a_pair"] == 2
    assert result.summary["bias_left_minus_right"] == pytest.approx(8 / 3)
    sd = np.std([2, 6, 0], ddof=1)
    assert result.summary["sd_difference"] == pytest.approx(sd)
    assert result.summary["loa_low"] == pytest.approx(8 / 3 - 1.96 * sd)
    assert result.summary["loa_high"] == pytest.approx(8 / 3 + 1.96 * sd)
    assert result.pairs.observation_row_left.tolist() == [1, 2, 5]
    assert result.pairs.observation_row_right.tolist() == [3, 4, 6]
    assert result.pairs.source_row_left.tolist() == [2, 3, 6]
    assert result.pairs.quality_flags_left.iloc[0] == ["suspected_spike"]
    assert result.pairs.time_difference_s_right_minus_left.tolist() == [0, 0, 0]
    assert result.summary["concept"] == "signal" and result.summary["unit"] == "unit_a"


def test_duplicate_timestamps_are_excluded_before_value_and_origin_filtering():
    obs = _obs([
        ("p1", "left", "signal", "2024-01-01 00:00", 10),
        ("p1", "left", "signal", "2024-01-01 00:00", np.nan),
        ("p1", "right", "signal", "2024-01-01 00:00", 9),
    ])
    obs.loc[1, "is_interpolated"] = True
    result = agree(obs, _spec(inclusion_policy="native_only"))
    assert result.summary["n_pairs"] == 0
    assert result.summary["left"]["n_rows_excluded_duplicate_timestamp"] == 2
    assert result.summary["left"]["n_rows_excluded_invalid_value"] == 0
    assert result.summary["right"]["n_unmatched_rows"] == 1
    assert result.summary["bias_left_minus_right"] is None
    assert result.pairs.difference.dtype == "float64"
    assert isinstance(result.pairs.timestamp_left.dtype, pd.DatetimeTZDtype)


def test_nearest_is_greedy_one_to_one_and_ties_choose_earlier_right():
    obs = _obs([
        ("p1", "left", "signal", "2024-01-01 00:00:04", 10),
        ("p1", "left", "signal", "2024-01-01 00:00:06", 11),
        ("p1", "right", "signal", "2024-01-01 00:00:00", 7),
        ("p1", "right", "signal", "2024-01-01 00:00:05", 1),
    ])
    result = agree(obs, _spec(pairing="nearest", tolerance_s=4))
    assert result.pairs.value_left.tolist() == [10]
    assert result.pairs.value_right.tolist() == [1]  # A maximum-cardinality assignment could form two pairs.
    assert result.pairs.time_difference_s_right_minus_left.tolist() == [1]
    obs.loc[3, "timestamp"] = pd.Timestamp("2024-01-01 00:00:08", tz="UTC")
    result = agree(obs.sample(frac=1, random_state=4), _spec(pairing="nearest", tolerance_s=4))
    assert result.pairs.value_right.tolist() == [7, 1]
    assert result.pairs.source_row_left.tolist() == [2, 3]


def test_nearest_tolerance_is_inclusive_and_preserves_nanosecond_resolution():
    obs = _simple()
    obs.loc[1, "timestamp"] += pd.Timedelta(1, unit="ns")
    assert agree(obs, _spec(pairing="nearest", tolerance_s=0)).summary["n_pairs"] == 0
    result = agree(obs, _spec(pairing="nearest", tolerance_s=1e-9))
    assert result.summary["n_pairs"] == 1
    assert result.pairs.time_difference_s_right_minus_left.tolist() == [1e-9]
    assert result.summary["sd_difference"] is None and result.summary["loa_low"] is None


@pytest.mark.parametrize("pairing", ["exact_timestamp", "nearest"])
def test_pairing_never_crosses_participants(pairing):
    obs = _simple()
    obs.loc[1, "participant_id"] = "p2"
    assert agree(obs, _spec(pairing=pairing)).summary["n_pairs"] == 0


@pytest.mark.parametrize("policy,n_pairs,excluded", [("native_only", 1, 2), ("native_and_unknown", 2, 1), ("all", 3, 0)])
def test_sampling_policy_and_counts_are_explicit(policy, n_pairs, excluded):
    obs = _obs([(pid, side, "signal", "2024-01-01", 1) for pid in ("p1", "p2", "p3") for side in ("left", "right")])
    obs["is_interpolated"] = pd.array([False, False, pd.NA, pd.NA, True, True], dtype="boolean")
    result = agree(obs, _spec(inclusion_policy=policy))
    assert result.summary["n_pairs"] == n_pairs
    for side in ("left", "right"):
        counts = result.summary[side]
        assert counts["n_rows_excluded_sampling_policy"] == excluded
        assert counts["sampling_origin_selected"] == {"native": 1, "unknown": 1, "interpolated": 1}
        assert sum(counts["sampling_origin_matched"].values()) == n_pairs


def test_sequential_exclusions_reconcile_to_stream_row_count():
    obs = _obs([
        ("p1", "left", "signal", "2024-01-01 00:00", 1),
        ("p1", "left", "other", "2024-01-01 00:00", 1),
        ("p1", "left", "signal", None, 1),
        ("p1", "left", "signal", "2024-01-01 00:01", np.inf),
        ("p1", "left", "signal", "2024-01-01 00:02", 2),
        ("p1", "left", "signal", "2024-01-01 00:03", 2),
        ("p1", "right", "signal", "2024-01-01 00:00", 1),
    ])
    obs.loc[4, "is_interpolated"] = True
    result = agree(obs, _spec(concept="signal", inclusion_policy="native_only"))
    left = result.summary["left"]
    assert left["n_rows_excluded_other_concept"] == 1
    assert left["n_rows_excluded_missing_timestamp"] == 1
    assert left["n_rows_excluded_invalid_value"] == 1
    assert left["n_rows_excluded_sampling_policy"] == 1
    assert left["n_unmatched_rows"] == 1
    assert sum(v for k, v in left.items() if k.startswith("n_rows_excluded_")) + left["n_eligible_rows"] == 6
    assert left["n_matched_rows"] + left["n_unmatched_rows"] == left["n_eligible_rows"]


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, None, True, "12", "bad", complex(1, 2)])
def test_nonfinite_or_nonnumeric_values_are_excluded_and_counted(value):
    obs = _simple()
    obs["value"] = pd.Series([value, 8], dtype=object)
    result = agree(obs, _spec())
    assert result.summary["n_pairs"] == 0
    assert result.summary["left"]["n_rows_excluded_invalid_value"] == 1


@pytest.mark.parametrize("column,value,match", [
    ("concept", "other", "matching concept"), ("concept", None, "non-empty concept"), ("unit", "other_unit", "common unit"),
    ("unit", None, "non-empty unit"), ("unit", " ", "non-empty unit"),
    ("participant_id", None, "non-empty participant_id"), ("is_interpolated", "native", "sampling-origin"),
])
def test_invalid_input_semantics_fail(column, value, match):
    obs = _simple()
    obs[column] = obs[column].astype(object)
    obs.loc[1, column] = value
    with pytest.raises(AgreementError, match=match):
        agree(obs, _spec())


def test_missing_streams_columns_and_non_datetime_input_fail():
    obs = _simple()
    with pytest.raises(AgreementError, match="no observations"):
        agree(obs, _spec(left_stream="missing"))
    with pytest.raises(AgreementError, match="no observations for concept"):
        agree(obs, _spec(concept="missing"))
    with pytest.raises(AgreementError, match="missing columns"):
        agree(obs.drop(columns="unit"), _spec())
    with pytest.raises(AgreementError, match="datetime dtype"):
        agree(obs.assign(timestamp=obs.timestamp.astype(str)), _spec())


def test_float_overflow_fails_without_infinite_summary():
    obs = _simple()
    obs["value"] = [1e308, -1e308]
    with pytest.raises(AgreementError, match="finite floating-point range"):
        agree(obs, _spec())


@pytest.mark.parametrize("updates", [
    {"right_stream": "left"}, {"left_stream": ""}, {"right_stream": None}, {"pairing": "invented"},
    {"tolerance_s": 1}, {"tolerance_s": -1}, {"tolerance_s": np.nan}, {"tolerance_s": np.inf},
    {"tolerance_s": True}, {"tolerance_s": "5"}, {"concept": " "}, {"inclusion_policy": "invented"},
])
def test_public_spec_validates_invalid_configuration(updates):
    with pytest.raises(AgreementError):
        _spec(**updates)


@pytest.mark.parametrize("config,match", [
    ({"agreement": {"left_stream": "a", "right_stream": "b"}}, "inclusion_policy"),
    ({"agreement": {"left_stream": "a", "right_stream": "b", "inclusion_policy": "all", "pairing": "nearest"}}, "tolerance"),
    ({"agreement": {"left_stream": "a", "right_stream": "b", "inclusion_policy": "all", "typo": 1}}, "Unknown"),
    ({"agreement": {}, "typo": 1}, "only an 'agreement'"),
    ([], "mapping"),
])
def test_yaml_validation(tmp_path, config, match):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(AgreementError, match=match):
        load_agreement(path)


def _write_run(tmp_path, obs, spec=None):
    m1 = tmp_path / "m1"
    m1.mkdir()
    obs.to_parquet(m1 / "observations.parquet", index=False)
    manifest = RunManifest("ingest", tmp_path, record_git=False)
    manifest.add_output(m1 / "observations.parquet", table="observations", rows=len(obs))
    manifest.write(m1 / "_provenance" / "manifest.json")
    config = tmp_path / "agreement.yaml"
    config.write_text(yaml.safe_dump({"agreement": (spec or _spec()).to_dict()}), encoding="utf-8")
    return config, m1, tmp_path / "agreement"


@pytest.mark.parametrize("empty", [None, "no_overlap", "no_eligible"])
def test_cli_parquet_report_and_manifest_round_trip(tmp_path, capsys, empty):
    obs = _simple()
    obs.at[0, "quality_flags"] = ["suspected_spike"]
    spec = _spec(inclusion_policy="native_only")
    if empty == "no_overlap":
        obs.loc[1, "timestamp"] += pd.Timedelta(seconds=1)
    elif empty == "no_eligible":
        obs["is_interpolated"] = True
    config, m1, out = _write_run(tmp_path, obs, spec)
    assert main(["agree", "--config", str(config), "--m1", str(m1), "--out", str(out), "--base-dir", str(tmp_path)]) == 0
    assert "Stream agreement SUCCESS" in capsys.readouterr().out
    pairs = pd.read_parquet(out / "pairs.parquet")
    assert len(pairs) == (0 if empty else 1)
    assert pairs.difference.dtype == "float64"
    assert str(pairs.timestamp_left.dtype) == "datetime64[ns, UTC]"
    if not empty:
        assert pairs.quality_flags_left.iloc[0].tolist() == ["suspected_spike"]
        assert pairs.raw_value_left.tolist() == ["10"]
        assert pairs.observation_row_right.tolist() == [2]
    summary = json.loads((out / "agreement_summary.json").read_text())
    assert summary["n_pairs"] == len(pairs)
    report = (out / "agreement_report.md").read_text()
    assert "p1" not in report
    assert "within-participant dependence" in report and "not a confidence interval" in report
    assert "chronologically" in report and "Sampling-origin inclusion policy" in report
    manifest = json.loads((out / "agreement_manifest.json").read_text())
    assert manifest["run_name"] == "agree" and len(manifest["inputs"]) == 3
    assert manifest["configs"]["agreement"]["sha256"] == config_hash(spec.to_dict())
    for entry in manifest["inputs"] + manifest["outputs"]:
        assert entry["sha256"] == sha256_file(tmp_path / entry["path"])
    assert next(e for e in manifest["outputs"] if e["table"] == "pairs")["rows"] == len(pairs)


def test_writer_refuses_source_or_existing_output_overwrites(tmp_path):
    config, m1, out = _write_run(tmp_path, _simple())
    before = sha256_file(m1 / "observations.parquet")
    with pytest.raises(AgreementError, match="absent or empty"):
        agree_m1_run(config, m1, m1, tmp_path)
    out.mkdir()
    (out / "pairs.parquet").symlink_to(m1 / "observations.parquet")
    with pytest.raises(AgreementError, match="absent or empty"):
        agree_m1_run(config, m1, out, tmp_path)
    assert sha256_file(m1 / "observations.parquet") == before


def test_writer_preflights_paths_before_creating_outputs(tmp_path):
    config, m1, out = _write_run(tmp_path, _simple())
    with pytest.raises(ValueError, match="outside the manifest base"):
        agree_m1_run(config, m1, out, m1)
    assert not out.exists()


def test_cli_failure_returns_one_without_creating_outputs(tmp_path, capsys):
    config, m1, out = _write_run(tmp_path, _simple().assign(unit=["a", "b"]))
    assert main(["agree", "--config", str(config), "--m1", str(m1), "--out", str(out), "--base-dir", str(tmp_path)]) == 1
    assert "common unit" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("delta_ns,tolerance_s,expected", [
    (300_000_000, 0.3, 1),
    (9_007_199_254_740_994, 9_007_199.254740993, 0),
])
def test_nearest_tolerance_does_not_round_outside_boundary(delta_ns, tolerance_s, expected):
    obs = _simple()
    obs.loc[1, "timestamp"] += pd.Timedelta(delta_ns, unit="ns")
    result = agree(obs, _spec(pairing="nearest", tolerance_s=tolerance_s))
    assert result.summary["n_pairs"] == expected


@pytest.mark.parametrize("with_worksheet_lineage", [True, False])
def test_optional_worksheet_lineage_round_trips_without_excel_dependency(tmp_path, with_worksheet_lineage):
    obs = _simple()
    obs["source_file"] = "input.xlsx" if with_worksheet_lineage else "input.csv"
    obs["source_row"] = pd.array([2, 2], dtype="Int64")
    if with_worksheet_lineage:
        obs["source_sheet"] = ["First", "Second"]
        obs["source_table"] = ["first_selection", "second_selection"]
    config, m1, out = _write_run(tmp_path, obs)
    result = agree_m1_run(config, m1, out, tmp_path)
    pairs = pd.read_parquet(out / "pairs.parquet")
    assert len(pairs) == 1
    assert pairs.source_row_left.tolist() == pairs.source_row_right.tolist() == [2]
    assert pairs.source_file_left.tolist() == pairs.source_file_right.tolist()
    assert pairs.observation_row_left.tolist() == [1] and pairs.observation_row_right.tolist() == [2]
    for field, left, right in (("source_sheet", "First", "Second"),
                                ("source_table", "first_selection", "second_selection")):
        if with_worksheet_lineage:
            assert pairs[field + "_left"].tolist() == [left]
            assert pairs[field + "_right"].tolist() == [right]
        else:
            assert pairs[field + "_left"].isna().all() and pairs[field + "_right"].isna().all()
        pd.testing.assert_series_equal(pairs[field + "_left"], result.pairs[field + "_left"])
    source = pd.read_parquet(m1 / "observations.parquet")
    assert ("source_sheet" in source) is with_worksheet_lineage
