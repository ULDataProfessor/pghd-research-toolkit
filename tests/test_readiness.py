"""Explicit readiness thresholds against synthetic profile metrics only."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from pghd_ready.cli import main
from pghd_ready.core.readiness import (ReadinessError, ReadinessSpec, Rule, Threshold, assess_profile,
                                       assess_profile_run, load_readiness)
from pghd_ready.core.provenance import config_hash, sha256_file
from conftest import REPO_ROOT


def _profile():
    return pd.DataFrame([
        {"participant_id": "synthetic:one", "stream_id": "signal", "n_observations": 10,
         "n_value_missing": 0, "n_timestamp_missing": 0, "n_distinct_timestamps": 10,
         "n_duplicate_timestamp_rows": 0, "expected_interval_s": 60, "expected_interval_basis": "configured",
         "n_gaps": 0, "total_gap_hours": 0, "longest_gap_hours": 0, "slot_coverage": 1.,
         "value_present_fraction": 1., "source_rows": 10, "observed_span_hours": .15},
        {"participant_id": "synthetic:two", "stream_id": "signal", "n_observations": 10,
         "n_value_missing": 1, "n_timestamp_missing": 1, "n_distinct_timestamps": 8,
         "n_duplicate_timestamp_rows": 1, "expected_interval_s": 60, "expected_interval_basis": "configured",
         "n_gaps": 1, "total_gap_hours": .5, "longest_gap_hours": .5, "slot_coverage": .3,
         "value_present_fraction": .9, "source_rows": 10, "observed_span_hours": .6},
    ])


def _spec(metric="value_missing_fraction", warn=None, fail=None, streams=("signal",)):
    return ReadinessSpec(streams, (Rule("declared_rule", metric,
                                      Threshold(">", .05) if warn is None else warn,
                                      Threshold(">", .2) if fail is None else fail),))


def test_pass_warn_fail_and_inclusive_boundaries():
    profile = _profile().iloc[:1].copy()
    profile["n_value_missing"] = 1
    result = assess_profile(profile, _spec(warn=Threshold(">", .1), fail=Threshold(">", .2)))
    assert result.ledger.status.tolist() == ["PASS"]
    assert result.exit_code == 0
    result = assess_profile(profile, _spec(warn=Threshold(">=", .1), fail=Threshold(">", .2)))
    assert result.ledger.status.tolist() == ["WARN"]
    assert result.exit_code == 0
    profile["n_value_missing"] = 2
    result = assess_profile(profile, _spec(warn=Threshold(">=", .1), fail=Threshold(">=", .2)))
    assert result.ledger.status.tolist() == ["FAIL"]
    assert result.exit_code == 2


@pytest.mark.parametrize("op,value,matched", [(">", 2, False), (">=", 2, True), ("<", 2, False),
                                            ("<=", 2, True), ("==", 2, True), ("!=", 2, False),
                                            ("!=", 3, True), ("<", 1, True), (">", 3, True)])
def test_operator_semantics(op, value, matched):
    assert Threshold(op, 2).matches(value) == matched


def test_missing_and_duplicate_fraction_denominators_are_explicit():
    spec = ReadinessSpec(("signal",), (
        Rule("values", "value_missing_fraction", fail=Threshold(">", .5)),
        Rule("timestamps", "timestamp_missing_fraction", fail=Threshold(">", .5)),
        Rule("duplicates", "duplicate_timestamp_fraction", fail=Threshold(">", .5)),
    ))
    result = assess_profile(_profile().iloc[1:], spec)
    values = result.ledger.set_index("rule_id").value
    assert values["values"] == .1
    assert values["timestamps"] == .1
    assert values["duplicates"] == pytest.approx(1 / 9)


def test_every_profile_participant_is_checked_for_every_required_stream():
    profile = _profile()
    profile.loc[1, "stream_id"] = "second"
    result = assess_profile(profile, _spec(streams=("signal", "second")))
    missing = result.ledger[result.ledger.reason == "missing_required_stream"]
    assert set(zip(missing.participant_id, missing.stream_id)) == {
        ("synthetic:one", "second"), ("synthetic:two", "signal")}
    assert result.summary["overall_status"] == "NOT_ASSESSED"
    assert result.exit_code == 3
    assert len(result.participant_stream_status) == 4


@pytest.mark.parametrize("mutation,metric,reason", [
    (lambda p: p.drop(columns="n_value_missing"), "value_missing_fraction", "missing_metric_column"),
    (lambda p: p.assign(n_value_missing=np.nan), "value_missing_fraction", "missing_metric_value"),
    (lambda p: p.assign(n_value_missing=np.inf), "value_missing_fraction", "invalid_metric"),
    (lambda p: p.assign(n_value_missing="1"), "value_missing_fraction", "invalid_metric"),
    (lambda p: p.assign(n_value_missing=-1), "value_missing_fraction", "invalid_metric"),
    (lambda p: p.assign(n_value_missing=11), "value_missing_fraction", "invalid_metric"),
    (lambda p: p.assign(n_observations=0), "value_missing_fraction", "no_observations"),
    (lambda p: p.assign(n_timestamp_missing=10), "duplicate_timestamp_fraction", "no_timestamps"),
    (lambda p: p.assign(n_duplicate_timestamp_rows=10), "duplicate_timestamp_fraction", "invalid_metric"),
    (lambda p: p.assign(expected_interval_s=np.nan, expected_interval_basis="none"), "n_gaps", "missing_metric_value"),
    (lambda p: p.assign(expected_interval_basis="inferred"), "longest_gap_hours", "expected_interval_unavailable"),
    (lambda p: p.assign(n_distinct_timestamps=1), "n_gaps", "insufficient_timestamps"),
    (lambda p: p.assign(source_rows=0), "value_present_fraction", "no_source_rows"),
    (lambda p: p.assign(slot_coverage=1.1), "slot_coverage", "invalid_metric"),
])
def test_unavailable_metrics_never_pass(mutation, metric, reason):
    result = assess_profile(mutation(_profile().iloc[:1]), _spec(metric=metric))
    assert result.ledger.status.tolist() == ["NOT_ASSESSED"]
    assert result.ledger.reason.iloc[0].startswith(reason)
    assert result.ledger.value.isna().all()
    assert result.exit_code == 3


def test_zero_observations_can_explicitly_fail_a_count_rule():
    result = assess_profile(_profile().iloc[:1].assign(n_observations=0),
                            ReadinessSpec(("signal",), (Rule("size", "n_observations", fail=Threshold("<", 1)),)))
    assert result.summary["overall_status"] == "FAIL"


def test_overall_failure_takes_precedence_over_unavailable_checks():
    profile = _profile().assign(n_value_missing=5)
    result = assess_profile(profile, _spec(streams=("signal", "absent")))
    assert result.summary["overall_status"] == "FAIL"
    assert result.summary["rule_status_counts"]["NOT_ASSESSED"] == 2
    assert result.summary["rule_status_counts"]["FAIL"] == 2
    assert result.exit_code == 2


def test_empty_profile_is_incomplete_with_explicit_stream_placeholders():
    result = assess_profile(_profile().iloc[:0], _spec(streams=("signal", "second")))
    assert result.summary["n_participants"] == 0
    assert result.ledger.participant_id.isna().all()
    assert result.ledger.reason.tolist() == ["empty_profile", "empty_profile"]
    assert result.ledger.status.tolist() == ["NOT_ASSESSED"] * 2
    assert result.exit_code == 3


def test_input_is_unchanged_and_outputs_are_deterministic():
    profile = _profile()
    original = profile.copy(deep=True)
    first = assess_profile(profile, _spec())
    second = assess_profile(profile.sample(frac=1, random_state=30), _spec())
    pd.testing.assert_frame_equal(profile, original)
    pd.testing.assert_frame_equal(first.ledger, second.ledger)
    assert first.summary == second.summary


@pytest.mark.parametrize("metric", ["unknown", "first_timestamp", "", None])
def test_unknown_and_nonnumeric_metrics_rejected(metric):
    with pytest.raises(ReadinessError, match="Unknown metric"):
        Rule("rule", metric, fail=Threshold(">", 0))


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf"), True, "0.1", None])
def test_invalid_thresholds_rejected(threshold):
    with pytest.raises(ReadinessError, match="finite number"):
        Threshold(">", threshold)


def test_invalid_operators_and_direct_specs_rejected():
    with pytest.raises(ReadinessError):
        Threshold("=>", 1)
    with pytest.raises(ReadinessError):
        Rule("rule", "n_gaps")
    with pytest.raises(ReadinessError):
        ReadinessSpec((), (Rule("rule", "n_gaps", fail=Threshold(">", 1)),))
    with pytest.raises(ReadinessError):
        ReadinessSpec(("signal",), ())
    with pytest.raises(ReadinessError):
        ReadinessSpec(("signal", "signal"), _spec().rules)
    with pytest.raises(ReadinessError):
        ReadinessSpec(("signal",), _spec().rules * 2)


@pytest.mark.parametrize("profile", [
    pd.DataFrame({"stream_id": ["signal"]}),
    pd.concat([_profile(), _profile()]),
    _profile().assign(participant_id=None),
    _profile().assign(stream_id=""),
])
def test_invalid_profile_keys_rejected(profile):
    with pytest.raises(ReadinessError):
        assess_profile(profile, _spec())


def _config(path, spec=None):
    spec = _spec() if spec is None else spec
    path.write_text(yaml.safe_dump({"readiness": spec.to_dict()}))
    return path


@pytest.mark.parametrize("document", [
    {}, {"readiness": []}, {"readiness": {"required_streams": ["signal"], "rules": [], "typo": 1}},
    {"readiness": {"required_streams": "signal", "rules": []}},
    {"readiness": {"required_streams": ["signal"], "rules": [{"id": "rule", "metric": "n_gaps", "fail": 1}]}},
    {"readiness": {"required_streams": ["signal"], "rules": [{"id": "rule", "metric": "n_gaps", "unknown": 1}]}},
])
def test_invalid_yaml_structure_rejected(tmp_path, document):
    path = tmp_path / "readiness.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ReadinessError):
        load_readiness(path)


def _profile_run_fixture(tmp_path, profile=None):
    source = tmp_path / "profile"
    source.mkdir()
    path = source / "stream_profile.parquet"
    (_profile() if profile is None else profile).to_parquet(path, index=False)
    (source / "profile_manifest.json").write_text(json.dumps({
        "run_name": "profile", "source": {"parameters": {"gap_factor": 1.5}},
        "outputs": [{"table": "stream_profile", "path": "profile/stream_profile.parquet", "sha256": sha256_file(path)}],
    }))
    return source, _config(tmp_path / "rules.yaml")


@pytest.mark.parametrize("missing,status,exit_code", [(0, "PASS", 0), (1, "WARN", 0), (3, "FAIL", 2), (None, "NOT_ASSESSED", 3)])
def test_cli_status_exit_codes_and_provenance_round_trip(tmp_path, capsys, missing, status, exit_code):
    source, config = _profile_run_fixture(tmp_path, _profile().iloc[:1].assign(n_value_missing=missing))
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    out = tmp_path / "assessment"
    assert main(["assess", "--profile", str(source), "--config", str(config), "--out", str(out),
                 "--base-dir", str(tmp_path)]) == exit_code
    assert f"Readiness assessment {status}" in capsys.readouterr().out
    ledger = pd.read_parquet(out / "readiness_ledger.parquet")
    assert ledger.status.tolist() == [status]
    assert pd.read_parquet(out / "participant_stream_status.parquet").status.tolist() == [status]
    summary = json.loads((out / "readiness_summary.json").read_text())
    assert summary["overall_status"] == status
    manifest = json.loads((out / "readiness_manifest.json").read_text())
    assert manifest["configs"]["readiness"]["sha256"] == config_hash(load_readiness(config).to_dict())
    assert len(manifest["inputs"]) == 3 and len(manifest["outputs"]) == 4
    assert manifest["source"]["profile_parameters"] == {"gap_factor": 1.5}
    for entry in manifest["inputs"] + manifest["outputs"]:
        assert entry["sha256"] == sha256_file(tmp_path / entry["path"])
    report = (out / "readiness_report.md").read_text()
    assert "synthetic:one" not in report and "synthetic:one" not in json.dumps(summary)
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before


def test_empty_profile_parquet_outputs_and_missing_required_stream(tmp_path):
    source, config = _profile_run_fixture(tmp_path, _profile().iloc[:0])
    result = assess_profile_run(source, config, tmp_path / "out", tmp_path)
    assert result.exit_code == 3
    assert pd.read_parquet(tmp_path / "out/readiness_ledger.parquet").participant_id.isna().all()


def test_changed_profile_checksum_fails_without_outputs(tmp_path, capsys):
    source, config = _profile_run_fixture(tmp_path)
    _profile().assign(n_value_missing=0).to_parquet(source / "stream_profile.parquet", index=False)
    out = tmp_path / "assessment"
    assert main(["assess", "--profile", str(source), "--config", str(config), "--out", str(out),
                 "--base-dir", str(tmp_path)]) == 1
    assert "checksum" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("args", [["assess"], ["assess", "--profile", "p", "--config", "c", "--out", "o", "--typo"]])
def test_assess_argument_errors_do_not_use_threshold_failure_exit_code(args, capsys):
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_existing_output_symlink_is_not_replaced(tmp_path):
    source, config = _profile_run_fixture(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    target = source / "stream_profile.parquet"
    before = target.read_bytes()
    (out / "readiness_ledger.parquet").symlink_to(target)
    with pytest.raises(ReadinessError, match="already exists"):
        assess_profile_run(source, config, out, tmp_path)
    assert target.read_bytes() == before
    assert len(list(out.iterdir())) == 1


def test_path_preflight_happens_before_writes(tmp_path):
    source, config = _profile_run_fixture(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="outside the manifest base"):
        assess_profile_run(source, config, out, source)
    assert not out.exists()


def test_readiness_consumes_actual_synthetic_profile_outputs(tmp_path):
    from pghd_ready.core.ingest import ingest_and_write
    from pghd_ready.core.profiling import profile_m1_run

    demo = REPO_ROOT / "data/synthetic/wearable_demo"
    m1 = tmp_path / "m1"
    ingest_and_write(demo / "config/source.yaml",
                     [REPO_ROOT / "configs/concepts/shared.yaml", REPO_ROOT / "configs/conditions/cardiometabolic.yaml"],
                     demo / "raw", m1, base_dir=tmp_path)
    profile_dir = tmp_path / "profile"
    profile = profile_m1_run(m1, profile_dir, tmp_path)
    streams = tuple(sorted(profile.stream_profile.stream_id.unique()))
    spec = ReadinessSpec(streams, (Rule("some_observations", "n_observations", fail=Threshold("<", 1)),))
    config = _config(tmp_path / "rules.yaml", spec)
    result = assess_profile_run(profile_dir, config, tmp_path / "out", tmp_path)
    assert result.summary["n_participants"] == profile.stream_profile.participant_id.nunique()
    assert len(result.ledger) == result.summary["n_participants"] * len(streams)
    assert set(result.ledger.status) <= {"PASS", "NOT_ASSESSED"}


@pytest.mark.parametrize("metric", ["n_distinct_timestamps", "n_gaps", "total_gap_hours", "longest_gap_hours", "slot_coverage"])
@pytest.mark.parametrize("n,missing,distinct", [(1, 1, 2), (10, 9, 2), (10, 0, 11), (10, 0, 0)])
def test_inconsistent_timestamp_support_never_passes_readiness(metric, n, missing, distinct):
    profile = _profile().iloc[:1].assign(n_observations=n, n_timestamp_missing=missing,
                                        n_distinct_timestamps=distinct)
    spec = ReadinessSpec(("signal",), (Rule("check", metric, fail=Threshold("<", 0)),))
    result = assess_profile(profile, spec)
    assert result.ledger.status.tolist() == ["NOT_ASSESSED"]
    assert result.ledger.reason.tolist() == ["invalid_metric:n_distinct_timestamps"]
    assert result.ledger.value.isna().all()
    assert result.exit_code == 3


def test_distinct_timestamp_count_of_zero_is_valid_when_all_timestamps_are_missing():
    profile = _profile().iloc[:1].assign(n_timestamp_missing=10, n_distinct_timestamps=0)
    spec = ReadinessSpec(("signal",), (Rule("timestamps", "n_distinct_timestamps", fail=Threshold("<", 1)),))
    result = assess_profile(profile, spec)
    assert result.ledger.value.tolist() == [0]
    assert result.ledger.status.tolist() == ["FAIL"]


def test_gap_count_cannot_exceed_number_of_timestamp_intervals():
    profile = _profile().iloc[:1].assign(n_gaps=10)
    result = assess_profile(profile, _spec(metric="n_gaps"))
    assert result.ledger.status.tolist() == ["NOT_ASSESSED"]
    assert result.ledger.reason.tolist() == ["invalid_metric:n_gaps"]
