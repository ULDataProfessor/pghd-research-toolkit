"""Grouping source events by a declared gap. Synthetic rows only."""

import pandas as pd
import pytest

from pghd_ready.core.event_groups import ClockLabel, GroupingError, GroupingSpec, group_events, load_grouping


def _events():
    rows = [
        ("a1", "p1", "syn", "food_item", None, "2024-01-01 08:00:00", 10.0),
        ("a2", "p1", "syn", "food_item", None, "2024-01-01 08:10:00", 5.0),
        ("a3", "p1", "syn", "food_item", None, "2024-01-01 12:30:00", 20.0),
        ("b1", "p2", "syn", "food_item", None, "2024-01-01 19:00:00", 8.0),
        ("x1", "p1", "syn", "note", None, "2024-01-01 08:05:00", 1.0),
    ]
    df = pd.DataFrame(rows, columns=["event_id", "participant_id", "source_dataset", "event_type",
                                     "event_subtype", "start_time", "carbohydrate_g"])
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.NaT
    df["source_file"] = "food.csv"
    df["source_row"] = pd.array(range(1, len(df) + 1), dtype="Int64")
    df["quality_flags"] = [[] for _ in range(len(df))]
    df["raw_attributes"] = None
    df["raw_label"] = None
    return df


def _spec(**overrides):
    data = dict(source_event_type="food_item", output_event_type="eating_episode", gap_s=1800,
                sum_attributes=("carbohydrate_g",), clock_labels=(), unlabelled_subtype=None, note=None)
    data.update(overrides)
    return GroupingSpec(**data)


def test_gap_splits_episodes_and_sums_only_the_configured_column():
    result = group_events(_events(), _spec(clock_labels=(
        ClockLabel("morning", 5 * 60, 11 * 60),
        ClockLabel("midday", 11 * 60, 16 * 60),
        ClockLabel("evening", 16 * 60, 22 * 60),
    )))
    assert result.summary["n_source_events"] == 4
    assert result.summary["n_groups"] == 3
    carbs = dict(zip(result.events.event_subtype, result.events.carbohydrate_g))
    assert carbs == {"morning": 15.0, "midday": 20.0, "evening": 8.0}
    morning = result.events[result.events.event_subtype == "morning"].iloc[0]
    members = result.membership[result.membership.group_event_id == morning.event_id]
    assert members.member_event_id.tolist() == ["a1", "a2"]
    assert members.gap_from_previous_s.tolist()[1] == 600
    assert "note" not in set(result.events.event_type)


def test_items_outside_the_gap_stay_separate():
    result = group_events(_events(), _spec(gap_s=300))
    assert result.summary["n_groups"] == 4


def test_load_grouping_rejects_overlapping_clock_labels(tmp_path):
    path = tmp_path / "group.yaml"
    path.write_text("""
grouping:
  source_event_type: food_item
  output_event_type: eating_episode
  gap_s: 60
  clock_labels:
    - {subtype: early, start: "08:00", end: "10:00"}
    - {subtype: late, start: "09:00", end: "11:00"}
""", encoding="utf-8")
    with pytest.raises(GroupingError, match="both cover"):
        load_grouping(path)


def test_missing_sum_column_is_an_error():
    events = _events().drop(columns=["carbohydrate_g"])
    with pytest.raises(GroupingError, match="sum_attributes"):
        group_events(events, _spec())


@pytest.mark.parametrize("missing,invalid", [(None, "oops"), (pd.NA, float("inf")), (float("nan"), True)])
def test_incomplete_totals_have_coverage_and_preserve_flags(missing, invalid):
    import json

    events = _events()
    events["carbohydrate_g"] = events["carbohydrate_g"].astype(object)
    events.loc[0, "carbohydrate_g"] = missing
    events.loc[1, "carbohydrate_g"] = invalid
    events.at[0, "quality_flags"] = ["source_issue", "shared_flag"]
    events.at[1, "quality_flags"] = ["shared_flag", "other_issue"]
    original = events.copy(deep=True)
    result = group_events(events, _spec())
    first = result.events.iloc[0]
    assert pd.isna(first.carbohydrate_g)
    assert first.quality_flags == ["other_issue", "shared_flag", "source_issue"]
    coverage = result.attribute_coverage.iloc[0]
    assert (coverage.n_members, coverage.n_valid, coverage.n_missing, coverage.n_invalid) == (2, 0, 1, 1)
    assert coverage.coverage == 0
    assert not coverage.total_computed
    assert json.loads(first.raw_attributes)["attribute_coverage"]["carbohydrate_g"]["n_missing"] == 1
    assert result.summary["attributes"]["carbohydrate_g"]["n_groups_incomplete"] == 1
    pd.testing.assert_frame_equal(events, original)


def test_one_missing_contribution_never_becomes_a_partial_total():
    events = _events()
    events.loc[1, "carbohydrate_g"] = float("nan")
    result = group_events(events, _spec())
    assert pd.isna(result.events.iloc[0].carbohydrate_g)
    assert result.attribute_coverage.iloc[0].coverage == 0.5
    assert result.attribute_coverage.iloc[0].n_valid == 1


def test_groups_without_configured_totals_have_empty_coverage():
    result = group_events(_events(), _spec(sum_attributes=()))
    assert result.attribute_coverage.empty
    assert result.summary["attributes"] == {}
    assert result.events.carbohydrate_g.isna().all()


def test_finite_values_with_an_overflowing_total_fail():
    events = _events()
    events.loc[[0, 1], "carbohydrate_g"] = 1e308
    with pytest.raises(GroupingError, match="overflowed"):
        group_events(events, _spec())


def test_chained_gaps_boundary_ties_and_membership_are_deterministic():
    events = _events().iloc[:3].copy()
    events["start_time"] = pd.to_datetime(["2024-01-01 08:00", "2024-01-01 08:10", "2024-01-01 08:20"])
    result = group_events(events, _spec(gap_s=600))
    assert len(result.events) == 1  # total span exceeds the gap; consecutive gaps do not
    assert result.membership.position.tolist() == [0, 1, 2]
    assert result.membership.source_row.tolist() == [1, 2, 3]
    assert result.membership.source_file.tolist() == ["food.csv"] * 3
    events.loc[1, "start_time"] = events.loc[0, "start_time"]
    forward = group_events(events, _spec())
    shuffled = group_events(events.sample(frac=1, random_state=31), _spec())
    pd.testing.assert_frame_equal(forward.events, shuffled.events)
    pd.testing.assert_frame_equal(forward.membership, shuffled.membership)
    assert forward.membership.member_event_id.tolist() == ["a1", "a2", "a3"]


def test_clock_labels_use_first_start_own_timezone_and_cross_midnight():
    events = _events().iloc[:2].copy()
    events["start_time"] = pd.to_datetime(["2024-01-01 23:59", "2024-01-02 00:00"]).tz_localize("America/Edmonton")
    events["end_time"] = events["start_time"]
    labels = (ClockLabel("night", 22 * 60, 6 * 60), ClockLabel("day", 6 * 60, 22 * 60))
    result = group_events(events, _spec(clock_labels=labels))
    assert result.events.event_subtype.tolist() == ["night"]
    assert result.events.start_time.dtype == events.start_time.dtype
    assert result.events.end_time.iloc[0] == events.end_time.max()
    assert ClockLabel("full_day", 0, 1440).contains(1439)
    assert not ClockLabel("morning", 0, 600).contains(600)


@pytest.mark.parametrize("updates", [
    {"gap_s": float("inf")}, {"gap_s": float("nan")}, {"gap_s": 0}, {"gap_s": -1}, {"gap_s": True},
    {"source_event_type": ""}, {"output_event_type": "food_item"}, {"note": 7},
    {"sum_attributes": ("carbohydrate_g", "carbohydrate_g")},
    {"sum_attributes": ("participant_id",)}, {"sum_attributes": ("event_id",)},
    {"sum_attributes": ("quality_flags",)}, {"sum_attributes": ("raw_attributes",)},
    {"sum_attributes": ("source_row",)}, {"sum_attributes": ("start_time",)},
    {"sum_attributes": ("source_sheet",)}, {"sum_attributes": ("source_table",)},
    {"sum_attributes": "carbohydrate_g"}, {"clock_labels": "invalid"},
])
def test_direct_spec_validation(updates):
    with pytest.raises(GroupingError):
        _spec(**updates)


@pytest.mark.parametrize("extra", [
    "  gap_s: .inf\n", "  gap_s: true\n", "  sum_attributes: carbohydrate_g\n",
    "  sum_attributes: [source_row]\n", "  clock_labels: false\n", "  clock_labels: null\n",
    "  note: [invalid]\n", "  typo: true\n", "  gap_from: first_start\n",
    '  clock_labels: [{subtype: day, start: "24:00", end: "01:00"}]\n',
    '  clock_labels: [{subtype: day, start: "06:00", end: "25:00"}]\n',
    '  clock_labels: [{subtype: day, start: "6:00", end: "10:00"}]\n',
    '  clock_labels: [{subtype: day, start: "06:00", end: "10:00", typo: true}]\n',
])
def test_invalid_yaml_config_is_rejected(tmp_path, extra):
    path = tmp_path / "group.yaml"
    path.write_text("grouping:\n  source_event_type: item\n  output_event_type: episode\n  gap_s: 60\n" + extra)
    with pytest.raises(GroupingError):
        load_grouping(path)


@pytest.mark.parametrize("column,value", [
    ("participant_id", None), ("source_dataset", None), ("source_file", ""), ("source_row", 0),
    ("quality_flags", "source_issue"), ("start_time", pd.NaT),
])
def test_invalid_source_values_do_not_silently_drop_events(column, value):
    events = _events()
    events.at[0, column] = value
    with pytest.raises(GroupingError):
        group_events(events, _spec())


def test_duplicate_member_ids_and_mixed_participant_sources_are_rejected():
    events = _events()
    events.loc[1, "event_id"] = "a1"
    with pytest.raises(GroupingError, match="unique"):
        group_events(events, _spec())
    events = _events()
    events.loc[1, "source_dataset"] = "second"
    with pytest.raises(GroupingError, match="more than one dataset"):
        group_events(events, _spec())


def test_string_timestamps_and_existing_group_ids_are_rejected():
    events = _events()
    events["start_time"] = events.start_time.astype(str)
    with pytest.raises(GroupingError, match="datetime dtype"):
        group_events(events, _spec())
    events = _events()
    events.loc[4, "event_id"] = "eating_episode:a1"
    with pytest.raises(GroupingError, match="already exists"):
        group_events(events, _spec())


@pytest.mark.parametrize("empty", [True, False])
def test_empty_inputs_and_unmatched_event_types_have_stable_columns(empty):
    events = _events().iloc[:0] if empty else _events().loc[lambda frame: frame.event_type == "note"]
    result = group_events(events, _spec())
    assert result.events.empty and result.membership.empty and result.attribute_coverage.empty
    assert result.events.columns.tolist() == events.columns.tolist()
    assert result.events.start_time.dtype == events.start_time.dtype
    assert result.summary["n_groups"] == result.summary["n_source_events"] == 0


def _m1_fixture(tmp_path, events=None):
    import json

    source = tmp_path / "m1"
    (source / "_provenance").mkdir(parents=True)
    (_events() if events is None else events).to_parquet(source / "events.parquet", index=False)
    (source / "_provenance" / "manifest.json").write_text(json.dumps({"annotations": {"flags": {}, "assumptions": {}}}))
    config = tmp_path / "group.yaml"
    config.write_text("grouping:\n  source_event_type: food_item\n  output_event_type: eating_episode\n"
                      "  gap_s: 1800\n  sum_attributes: [carbohydrate_g]\n")
    return source, config


@pytest.mark.parametrize("empty", [False, True])
def test_cli_parquet_and_provenance_round_trip(tmp_path, capsys, empty):
    import json

    from pghd_ready.cli import main
    from pghd_ready.core.provenance import config_hash, sha256_file

    events = _events().iloc[:0] if empty else _events()
    if not empty:
        events.at[0, "quality_flags"] = ["source_issue"]
    source, config = _m1_fixture(tmp_path, events)
    input_hash = sha256_file(source / "events.parquet")
    out = tmp_path / "grouped"
    code = main(["group-events", "--config", str(config), "--m1", str(source), "--out", str(out),
                 "--base-dir", str(tmp_path)])
    assert code == 0
    assert "Event grouping SUCCESS" in capsys.readouterr().out
    grouped = pd.read_parquet(out / "grouped_events.parquet")
    members = pd.read_parquet(out / "membership.parquet")
    coverage = pd.read_parquet(out / "attribute_coverage.parquet")
    assert len(grouped) == (0 if empty else 3)
    assert len(members) == (0 if empty else 4)
    assert len(coverage) == len(grouped)
    if not empty:
        assert list(grouped.quality_flags.iloc[0]) == ["source_issue"]
        assert members.member_event_id.tolist() == ["a1", "a2", "a3", "b1"]
    manifest = json.loads((out / "group_manifest.json").read_text())
    assert manifest["run_name"] == "group-events"
    assert manifest["configs"]["grouping"]["sha256"] == config_hash(load_grouping(config).to_dict())
    assert {item["path"] for item in manifest["inputs"]} == {"m1/events.parquet", "m1/_provenance/manifest.json", "group.yaml"}
    assert len(manifest["outputs"]) == 5
    for item in manifest["inputs"] + manifest["outputs"]:
        assert item["sha256"] == sha256_file(tmp_path / item["path"])
    assert sha256_file(source / "events.parquet") == input_hash
    assert json.loads((out / "group_summary.json").read_text())["n_groups"] == len(grouped)
    assert "eating_episode:a1" not in (out / "group_report.md").read_text()


def test_run_never_replaces_existing_outputs_or_source_aliases(tmp_path):
    from pghd_ready.core.event_groups import group_m1_run
    from pghd_ready.core.provenance import sha256_file

    source, config = _m1_fixture(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "grouped_events.parquet").symlink_to(source / "events.parquet")
    before = sha256_file(source / "events.parquet")
    with pytest.raises(GroupingError, match="already exists"):
        group_m1_run(config, source, out, tmp_path)
    assert sha256_file(source / "events.parquet") == before
    assert list(out.iterdir()) == [out / "grouped_events.parquet"]


def test_manifest_paths_are_checked_before_writing_outputs(tmp_path):
    from pghd_ready.core.event_groups import group_m1_run

    source, config = _m1_fixture(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="outside the manifest base directory"):
        group_m1_run(config, source, out, source)
    assert not out.exists()


def test_cli_failure_is_reported_without_outputs(tmp_path, capsys):
    from pghd_ready.cli import main

    source, config = _m1_fixture(tmp_path)
    config.write_text("grouping: {source_event_type: item, output_event_type: episode, gap_s: .inf}\n")
    out = tmp_path / "out"
    assert main(["group-events", "--config", str(config), "--m1", str(source), "--out", str(out),
                 "--base-dir", str(tmp_path)]) == 1
    assert "Event grouping FAILED" in capsys.readouterr().err
    assert not out.exists()


def test_grouping_keeps_each_members_sheet_and_the_anchors_lineage(tmp_path):
    from pghd_ready.core.event_groups import group_m1_run

    events = _events().iloc[:2].copy()
    events["source_file"] = "input.xlsx"
    events["source_row"] = pd.array([2, 2], dtype="Int64")
    events["source_sheet"] = ["First", "Second"]
    events["source_table"] = ["first_selection", "second_selection"]
    source, config = _m1_fixture(tmp_path, events)
    result = group_m1_run(config, source, tmp_path / "grouped", tmp_path)
    assert result.events.source_file.tolist() == ["input.xlsx"]
    assert result.events.source_row.tolist() == [2]
    assert result.events.source_sheet.tolist() == ["First"]
    assert result.events.source_table.tolist() == ["first_selection"]
    assert result.membership.source_file.tolist() == ["input.xlsx", "input.xlsx"]
    assert result.membership.source_row.tolist() == [2, 2]
    assert result.membership.source_sheet.tolist() == ["First", "Second"]
    assert result.membership.source_table.tolist() == ["first_selection", "second_selection"]
    assert result.membership.member_event_id.tolist() == ["a1", "a2"]
    members = pd.read_parquet(tmp_path / "grouped/membership.parquet")
    assert members.source_sheet.tolist() == ["First", "Second"]
    grouped = pd.read_parquet(tmp_path / "grouped/grouped_events.parquet")
    assert grouped.source_table.tolist() == ["first_selection"]
    pd.testing.assert_frame_equal(pd.read_parquet(source / "events.parquet").drop(columns="quality_flags"),
                                  events.drop(columns="quality_flags"))


def test_legacy_grouping_inputs_do_not_require_sheet_or_table_lineage():
    events = _events()
    result = group_events(events, _spec())
    assert result.events.columns.tolist() == events.columns.tolist()
    assert result.membership.source_sheet.isna().all()
    assert result.membership.source_table.isna().all()
    assert result.summary["n_source_events"] == 4
    empty = group_events(events.iloc[:0], _spec())
    assert {"source_sheet", "source_table"} <= set(empty.membership)
