"""Comparisons of fictional aggregate runs; no participant data needed."""

import copy
import json

import pandas as pd
import pytest

from pghd_ready.cli import main
from pghd_ready.core.provenance import sha256_file
from pghd_ready.core.run_comparison import ComparisonError, compare_runs, compare_run_outputs


def _run(tmp_path, name, *, summary=None, source=None, inputs=None, configs=None, code="abc"):
    root = tmp_path / name
    (root / "_provenance").mkdir(parents=True)
    data = {"source": "fictional", "config_version": "1", "n_input_files": 1, "source_records": 10,
            "rows": {"observations": 10, "events": 0, "streams": 1, "participant_attributes": 0,
                     "rejected_records": 0}, "participants": {"observations": 2},
            "observations_by_stream": {"sensor_a": 10}, "rejected_by_reason": {},
            "events_by_type_subtype": [], "flags": {}, "transform_steps": 2}
    data.update(summary or {})
    (root / "ingest_summary.json").write_text(json.dumps(data))
    manifest = {"run_name": "ingest:fictional", "created_at": name, "git_commit": code,
                "toolkit_version": "0.1", "source": {"source": data["source"], "config_version": "1",
                "output_timezone": None, "date_shifted": False, "output_dir": name, **(source or {})},
                "configs": configs if configs is not None else {"source_config": {"sha256": "a" * 64}},
                "inputs": inputs if inputs is not None else [{"path": "synthetic/input.csv", "sha256": "b" * 64}],
                "outputs": [{"path": "ingest_summary.json", "sha256": sha256_file(root / "ingest_summary.json")}] +
                           [{"path": path, "sha256": "e" * 64} for path in (
                               "observations.parquet", "streams.parquet", "_provenance/file_stats.csv",
                               "_provenance/transform_log.jsonl")]}
    (root / "_provenance/manifest.json").write_text(json.dumps(manifest))
    return root


def _profile(tmp_path, name, run, rows, *, parameters=None):
    root = tmp_path / name
    root.mkdir()
    pd.DataFrame(rows).to_parquet(root / "dataset_summary.parquet", index=False)
    ingestion_manifest = json.loads((run / "_provenance/manifest.json").read_text())
    manifest = {"run_name": "profile", "source": {"parameters": parameters or {"gap_factor": 1.5}},
                "inputs": [{"path": f"{run.name}/_provenance/manifest.json",
                            "sha256": sha256_file(run / "_provenance/manifest.json")}] +
                          [{"path": f"{run.name}/{entry['path']}", "sha256": entry["sha256"]}
                           for entry in ingestion_manifest["outputs"] if entry["path"] != "ingest_summary.json"],
                "outputs": [{"path": f"{name}/dataset_summary.parquet",
                             "sha256": sha256_file(root / "dataset_summary.parquet")}]}
    (root / "profile_manifest.json").write_text(json.dumps(manifest))
    return root


def test_equal_runs_ignore_generation_times_and_output_locations(tmp_path):
    a, b = _run(tmp_path, "before"), _run(tmp_path, "after")
    result = compare_runs(a, b)
    assert result.summary["has_changes"] is False
    assert result.changes == []
    assert result.summary["profiles"] == "not_requested"


def test_named_counts_added_removed_and_changed_are_not_assumed_zero(tmp_path):
    a = _run(tmp_path, "a", summary={"observations_by_stream": {"gone": 2, "sensor_a": 10}})
    b = _run(tmp_path, "b", summary={"observations_by_stream": {"new": 0, "sensor_a": 7}})
    changes = {tuple(c["key"]): c for c in compare_runs(a, b).changes}
    assert changes[("observations_by_stream", "sensor_a")]["delta"] == -3
    assert changes[("observations_by_stream", "new")]["status"] == "added"
    assert changes[("observations_by_stream", "new")]["before"] is None
    assert changes[("observations_by_stream", "new")]["delta"] is None
    assert changes[("observations_by_stream", "gone")]["status"] == "removed"


def test_nested_aggregate_rows_compare_by_identity_not_order(tmp_path):
    entries = [{"event_type": "episode", "event_subtype": "early", "n": 2},
               {"event_type": "episode", "event_subtype": "late", "n": 3}]
    a = _run(tmp_path, "a", summary={"events_by_type_subtype": entries})
    b = _run(tmp_path, "b", summary={"events_by_type_subtype": list(reversed(entries))})
    assert compare_runs(a, b).changes == []


def test_input_and_config_changes_recorded_but_paths_not_in_markdown(tmp_path):
    a = _run(tmp_path, "a", inputs=[{"path": "private_identifier_A.csv", "sha256": "b" * 64}])
    b = _run(tmp_path, "b", inputs=[{"path": "private_identifier_A.csv", "sha256": "c" * 64}],
             configs={"source_config": {"sha256": "d" * 64}}, code="different")
    out = tmp_path / "comparison"
    result = compare_run_outputs(a, b, out, tmp_path)
    assert result.summary["changes_by_section"] == {"code": 1, "configs": 1, "inputs": 1}
    assert "private_identifier_A" not in (out / "comparison_report.md").read_text()
    assert "private_identifier_A" in (out / "comparison.json").read_text()
    manifest = json.loads((out / "comparison_manifest.json").read_text())
    assert len(manifest["inputs"]) == 4
    for entry in manifest["outputs"]:
        assert sha256_file(tmp_path / entry["path"]) == entry["sha256"]


def test_duplicate_input_entries_are_deduplicated_but_conflicting_hashes_fail(tmp_path):
    entry = {"path": "data.csv", "sha256": "b" * 64}
    a = _run(tmp_path, "a", inputs=[entry, entry])
    b = _run(tmp_path, "b", inputs=[entry])
    assert compare_runs(a, b).changes == []
    c = _run(tmp_path, "c", inputs=[entry, {**entry, "sha256": "c" * 64}])
    with pytest.raises(ComparisonError, match="conflicting"):
        compare_runs(a, c)


def test_summary_tampering_fails_without_outputs(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    (b / "ingest_summary.json").write_text('{"rows":{}, "source":"fictional"}')
    out = tmp_path / "out"
    with pytest.raises(ComparisonError, match="hash"):
        compare_run_outputs(a, b, out, tmp_path)
    assert not out.exists()


@pytest.mark.parametrize("bad", [-1, True, 1.5, "10"])
def test_invalid_aggregate_counts_are_rejected(tmp_path, bad):
    a = _run(tmp_path, "a", summary={"rows": {"observations": bad}})
    with pytest.raises(ComparisonError, match="counts"):
        compare_runs(a, a)


def test_missing_manifest_and_malformed_json_fail(tmp_path):
    a = _run(tmp_path, "a")
    with pytest.raises(FileNotFoundError):
        compare_runs(a, tmp_path / "absent")
    (a / "ingest_summary.json").write_text('{"rows":NaN}')
    with pytest.raises(ComparisonError, match="JSON"):
        compare_runs(a, a)


def test_different_sources_are_explicit_without_causal_claims(tmp_path):
    a = _run(tmp_path, "a")
    b = _run(tmp_path, "b", summary={"source": "other"})
    result = compare_run_outputs(a, b, tmp_path / "out", tmp_path)
    assert result.summary["same_source_name"] is False
    assert "source names differ" in (tmp_path / "out/comparison_report.md").read_text()


def test_profiles_compare_missing_values_and_parameters_without_filling(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    ap = _profile(tmp_path, "ap", a, [{"stream_id": "sensor_a", "slot_coverage_median": None,
                                      "n_observations": 10, "expected_interval_basis": "none"}])
    bp = _profile(tmp_path, "bp", b, [{"stream_id": "sensor_a", "slot_coverage_median": 0.8,
                                      "n_observations": 8, "expected_interval_basis": "configured"}],
                  parameters={"gap_factor": 2})
    result = compare_runs(a, b, before_profile=ap, after_profile=bp)
    coverage = next(c for c in result.changes if c["key"] == ["sensor_a", "slot_coverage_median"])
    assert coverage["before"] is None and coverage["after"] == 0.8 and coverage["delta"] is None
    assert result.summary["changes_by_section"]["profile_parameters"] == 1
    assert len(result.input_files) == 8


def test_profile_must_be_linked_to_requested_run_and_unmodified(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    ap = _profile(tmp_path, "ap", a, [{"stream_id": "sensor_a", "n_observations": 10}])
    bp = _profile(tmp_path, "bp", a, [{"stream_id": "sensor_a", "n_observations": 10}])
    with pytest.raises(ComparisonError, match="linked"):
        compare_runs(a, b, before_profile=ap, after_profile=bp)
    with pytest.raises(ComparisonError, match="both"):
        compare_runs(a, b, before_profile=ap)
    pd.DataFrame([{"stream_id": "sensor_a", "n_observations": 9}]).to_parquet(ap / "dataset_summary.parquet")
    with pytest.raises(ComparisonError, match="hash"):
        compare_runs(a, a, before_profile=ap, after_profile=ap)


def test_empty_profiles_and_unknown_columns_do_not_expose_extra_values(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    ap = _profile(tmp_path, "ap", a, [])
    bp = _profile(tmp_path, "bp", b, [])
    assert not compare_runs(a, b, before_profile=ap, after_profile=bp).summary["has_changes"]
    cp = _profile(tmp_path, "cp", b, [{"stream_id": "sensor_a", "n_observations": 0,
                                      "unexpected_sensitive_field": "never_in_report"}])
    result = compare_runs(a, b, before_profile=ap, after_profile=cp)
    assert "never_in_report" not in json.dumps(result.changes)


def test_no_source_or_existing_output_overwrite(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    digest = sha256_file(a / "ingest_summary.json")
    with pytest.raises(ComparisonError, match="absent or empty"):
        compare_run_outputs(a, b, a, tmp_path)
    assert sha256_file(a / "ingest_summary.json") == digest
    with pytest.raises(ValueError, match="outside"):
        compare_run_outputs(a, b, tmp_path / "out", a)
    assert not (tmp_path / "out").exists()


def test_cli_exit_codes_and_real_ingestion_summaries(tmp_path, capsys):
    import synthetic_sources as syn
    from pghd_ready.core.config import SourceConfig
    from pghd_ready.core.ingest import ingest_and_write
    from pghd_ready.core.profiling import profile_m1_run
    raw = syn.write_wide_source(tmp_path / "raw")
    a, b = tmp_path / "a", tmp_path / "b"
    cfg = syn.wide_config()
    ingest_and_write(SourceConfig.from_mapping(cfg), syn.concepts(), raw, a, tmp_path)
    cfg = copy.deepcopy(cfg)
    cfg["version"] = "2"
    ingest_and_write(SourceConfig.from_mapping(cfg), syn.concepts(), raw, b, tmp_path)
    args = ["compare-runs", "--before", str(a), "--after", str(b), "--base-dir", str(tmp_path)]
    assert main(args + ["--out", str(tmp_path / "plain")]) == 0
    assert main(args + ["--out", str(tmp_path / "strict"), "--fail-on-change"]) == 3
    assert main(args + ["--out", str(tmp_path / "error"), "--before-profile", str(a)]) == 1
    assert "Supply both" in capsys.readouterr().err
    result = json.loads((tmp_path / "plain/comparison.json").read_text())
    assert result["summary"]["has_changes"]
    assert any(c["section"] == "configs" for c in result["changes"])
    assert not any(c["section"] == "counts" for c in result["changes"])
    ap, bp = tmp_path / "a_profile", tmp_path / "b_profile"
    profile_m1_run(a, ap, tmp_path)
    profile_m1_run(b, bp, tmp_path)
    with_profiles = compare_runs(a, b, before_profile=ap, after_profile=bp)
    assert with_profiles.summary["profiles"] == "compared"
    assert not any(change["section"] == "profile" for change in with_profiles.changes)


def test_duplicate_aggregate_keys_fail_instead_of_silently_overwriting(tmp_path):
    entry = {"event_type": "episode", "event_subtype": "early", "n": 2}
    a = _run(tmp_path, "a", summary={"events_by_type_subtype": [entry, entry]})
    with pytest.raises(ComparisonError, match="duplicate"):
        compare_runs(a, a)


def test_profile_inputs_must_match_the_recorded_ingestion_outputs(tmp_path):
    run = _run(tmp_path, "run")
    profile = _profile(tmp_path, "profile", run, [{"stream_id": "sensor_a", "n_observations": 10}])
    path = profile / "profile_manifest.json"
    manifest = json.loads(path.read_text())
    entry = next(item for item in manifest["inputs"] if item["path"].endswith("observations.parquet"))
    entry["sha256"] = "f" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ComparisonError, match="ingestion output hash"):
        compare_runs(run, run, before_profile=profile, after_profile=profile)


def test_profile_cannot_omit_input_hashes_even_with_the_right_ingestion_manifest(tmp_path):
    run = _run(tmp_path, "run")
    profile = _profile(tmp_path, "profile", run, [{"stream_id": "sensor_a", "n_observations": 10}])
    path = profile / "profile_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["inputs"] = [item for item in manifest["inputs"] if not item["path"].endswith("observations.parquet")]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ComparisonError, match="missing required"):
        compare_runs(run, run, before_profile=profile, after_profile=profile)


def test_profile_code_changes_are_detected_when_aggregates_are_identical(tmp_path):
    run = _run(tmp_path, "run")
    before = _profile(tmp_path, "before", run, [{"stream_id": "sensor_a", "n_observations": 10}])
    after = _profile(tmp_path, "after", run, [{"stream_id": "sensor_a", "n_observations": 10}])
    for directory, commit, version in ((before, "abc", "0.1"), (after, "def", "0.2")):
        path = directory / "profile_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.update(git_commit=commit, toolkit_version=version)
        path.write_text(json.dumps(manifest))
    result = compare_runs(run, run, before_profile=before, after_profile=after)
    assert result.summary["has_changes"]
    assert result.summary["changes_by_section"] == {"profile_code": 2}
    assert {tuple(change["key"]) for change in result.changes} == {("git_commit",), ("toolkit_version",)}


def test_relocated_run_linkage_uses_recorded_paths_without_reading_participant_files(tmp_path):
    run = _run(tmp_path, "original_run")
    profile = _profile(tmp_path, "profile", run, [{"stream_id": "sensor_a", "n_observations": 10}])
    relocated = tmp_path / "relocated_run"
    run.rename(relocated)
    # Fixtures deliberately contain no observations/streams/files referenced by
    # the recorded hashes. Comparing a relocated run must still succeed.
    assert not (relocated / "observations.parquet").exists()
    result = compare_runs(relocated, relocated, before_profile=profile, after_profile=profile)
    assert not result.summary["has_changes"]

