"""Generated synthetic workbooks; Excel remains an optional dependency."""

import json
from datetime import datetime, time

import pandas as pd
import pytest
import yaml

openpyxl = pytest.importorskip("openpyxl")
from openpyxl import Workbook
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from pghd_ready.cli import main
from pghd_ready.core.config import ConfigError, ReadSpec, SourceConfig, TransformSpec
from pghd_ready.core.ingest import IngestError, _Engine, ingest_source, write_outputs
from pghd_ready.core.io import read_metadata, read_table, write_table
from pghd_ready.core.profiling import profile_m1_run, profile_observations
from pghd_ready.core.provenance import _utc_now, sha256_file
from pghd_ready.core.schemas import observation_schema

import synthetic_sources as syn


HEADER = ["User", "Time", "Signal", "Event", "Weight", "Note"]


def test_xlsx_rejects_declared_headerless_columns():
    with pytest.raises(ConfigError, match="XLSX requires a worksheet header"):
        ReadSpec.parse("read", {"format": "xlsx", "sheet": "Readings", "columns": ["User", "Time"]})


def _config(sheets=("Readings",)):
    tables = []
    for i, sheet in enumerate(sheets):
        tables.append({
            "name": f"readings_{i}", "files": {"path": "input.xlsx"},
            "read": {"format": "xlsx", "sheet": sheet},
            "participant_id": {"from": "column", "column": "User"},
            "timestamp": {"column": "Time", "format": "ISO8601"},
            "observations": [{"stream_id": f"signal_{i}", "concept": "heart_rate", "column": "Signal", "unit": "/min"}],
            "events": [{"event_type": "recording", "when_present": "Event"}],
            "attributes": [{"concept": "body_weight", "column": "Weight", "unit": "kg", "measured_at_raw": "Note"}],
        })
    return {"source": "synthetic_excel", "version": "1", "temporal": {"output_timezone": None}, "tables": tables}


def _write(tmp_path, sheets=None, epoch=None):
    wb = Workbook()
    wb.remove(wb.active)
    if epoch is not None:
        wb.epoch = epoch
    for name, rows in (sheets or {"Readings": [HEADER, ["001", datetime(2024, 1, 1, 12), 60, "yes", 70, "text"]]}).items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    path = tmp_path / "input.xlsx"
    wb.save(path)
    wb.close()
    return path


def _ingest(tmp_path, config=None):
    return ingest_source(SourceConfig.from_mapping(config or _config()), tmp_path, syn.concepts())


def test_types_dates_ids_and_sheet_lineage_are_preserved(tmp_path):
    path = _write(tmp_path, {"Readings": [HEADER,
        ["001", datetime(2024, 1, 1, 12), 60.5, "yes", 70, time(12, 30)],
        [12, datetime(2024, 1, 1, 12, 1), True, "yes", 71, "0012"],
        ["003", None, 61, "yes", 72, "missing date"],
    ]})
    wb = openpyxl.load_workbook(path)
    wb["Readings"]["A3"].number_format = "0000"
    wb.save(path)
    wb.close()
    result = _ingest(tmp_path)
    assert result.observations.participant_id.tolist() == ["synthetic_excel:001", "synthetic_excel:12"]
    assert result.observations.raw_value.tolist() == ["60.5", "TRUE"]
    assert pd.isna(result.observations.value.iloc[1])
    assert result.observations.quality_flags.iloc[1] == ["unparseable_numeric"]
    assert result.observations.timestamp.iloc[0] == pd.Timestamp("2024-01-01 12:00")
    assert result.participant_attributes.measured_at_raw.tolist() == ["12:30:00", "0012"]
    for frame in (result.observations, result.events, result.participant_attributes, result.rejected_records):
        assert frame.source_file.eq("input.xlsx").all() and frame.source_sheet.eq("Readings").all()
    assert result.observations.source_row.tolist() == [2, 3]
    assert result.rejected_records.reason.tolist() == ["missing_timestamp"]
    assert result.rejected_records.source_row.tolist() == [4]
    metadata = next(r for r in result.transform_log.records if r.operation == "read").params["workbooks"][0]
    assert metadata["workbook_epoch"] == "1899-12-30T00:00:00"
    assert metadata["selected_cell_python_types"]["datetime"] == 2
    assert metadata["formula_policy"] == "reject_selected_row"


def test_1904_epoch_converts_dates_without_timezone_guessing(tmp_path):
    _write(tmp_path, epoch=CALENDAR_MAC_1904)
    result = _ingest(tmp_path)
    assert result.observations.timestamp.iloc[0] == pd.Timestamp("2024-01-01 12:00")
    metadata = next(r for r in result.transform_log.records if r.operation == "read").params["workbooks"][0]
    assert metadata["workbook_epoch"] == "1904-01-01T00:00:00"
    cfg = _config()
    cfg["temporal"]["output_timezone"] = "UTC"
    with pytest.raises(IngestError, match="assume_timezone"):
        _ingest(tmp_path, cfg)


def test_multiple_sheets_and_reused_selection_have_distinct_ids_counts_and_one_hash(tmp_path):
    _write(tmp_path, {
        "One": [HEADER, ["001", datetime(2024, 1, 1), 60, "yes", 70, None]],
        "Two": [HEADER, ["001", datetime(2024, 1, 1), 61, "yes", 70, None],
                ["001", datetime(2024, 1, 2), 62, "yes", 70, None]],
    })
    result = _ingest(tmp_path, _config(("One", "Two", "Two")))
    assert result.events.event_id.is_unique and len(result.events) == 5
    assert result.summary()["n_input_files"] == 1
    assert result.file_stats.n_records.tolist() == [1, 2, 2]
    assert result.file_stats.source_sheet.tolist() == ["One", "Two", "Two"]
    assert result.observations.source_table.tolist() == ["readings_0", "readings_1", "readings_1", "readings_2", "readings_2"]
    assert set(result.column_resolution.source_sheet) == {"One", "Two"}
    profile = profile_observations(result.observations, result.streams, result.file_stats)
    assert profile.stream_profile.set_index("stream_id").source_rows.to_dict() == {"signal_0": 1, "signal_1": 2, "signal_2": 2}
    assert profile.stream_profile.value_present_fraction.eq(1).all()
    manifest = write_outputs(result, tmp_path / "m1", tmp_path, record_git=False)
    assert len(manifest["inputs"]) == 1
    assert manifest["inputs"][0]["sha256"] == sha256_file(tmp_path / "input.xlsx")
    profile_m1_run(tmp_path / "m1", tmp_path / "profile", tmp_path)
    back = read_table(tmp_path / "m1/observations.parquet", observation_schema())
    pd.testing.assert_frame_equal(back, result.observations)
    assert read_metadata(tmp_path / "m1/observations.parquet")["schema_version"] == "0.3"


def test_formulas_and_error_cells_are_rejected_with_original_cell_details(tmp_path):
    _write(tmp_path, {"Readings": [HEADER,
        ["001", datetime(2024, 1, 1), "=30+30", "yes", 70, None],
        ["002", datetime(2024, 1, 1), "#DIV/0!", "yes", 70, None],
        ["003", datetime(2024, 1, 1), 65, "yes", 70, None],
    ]})
    result = _ingest(tmp_path)
    assert result.observations.participant_id.tolist() == ["synthetic_excel:003"]
    assert result.rejected_records.reason.tolist() == ["excel_formula_cell", "excel_error_cell"]
    assert result.rejected_records.source_row.tolist() == [2, 3]
    formula = json.loads(result.rejected_records.raw_record.iloc[0])["cells"]["C2"]
    assert formula["value"] == "=30+30" and formula["cell_type"] == "f"
    assert result.file_stats.n_records.iloc[0] == 3 and result.file_stats.n_rejected.iloc[0] == 2


def test_metadata_and_dropped_formula_columns_do_not_reject_selected_rows(tmp_path):
    path = _write(tmp_path, {"Readings": [["=formula in metadata"], HEADER,
        ["001", datetime(2024, 1, 1), 60, "yes", 70, "=1+1"],
        ["002", datetime(2024, 1, 2), 61, "yes", 71, None],
    ]})
    wb = openpyxl.load_workbook(path)
    ws = wb["Readings"]
    ws.merge_cells("A1:F1")
    ws.merge_cells("F3:F4")
    wb.save(path); wb.close()
    cfg = _config()
    cfg["tables"][0]["read"].update(header_row=2, drop_columns=["Note"])
    result = _ingest(tmp_path, cfg)
    assert result.observations.source_row.tolist() == [3, 4]
    assert result.rejected_records.empty


def test_hidden_content_is_included_and_reported(tmp_path):
    path = _write(tmp_path)
    wb = openpyxl.load_workbook(path)
    ws = wb["Readings"]
    ws.sheet_state = "hidden"
    wb.create_sheet("Visible")
    ws.row_dimensions[2].hidden = True
    ws.column_dimensions["C"].hidden = True
    wb.save(path); wb.close()
    result = _ingest(tmp_path)
    assert len(result.observations) == 1
    metadata = next(r for r in result.transform_log.records if r.operation == "read").params["workbooks"][0]
    assert metadata["worksheet_state"] == "hidden" and metadata["hidden_data_rows"] == 1
    assert metadata["hidden_selected_columns"] == ["C"]


def test_selected_merged_cells_fail_instead_of_filling(tmp_path):
    path = _write(tmp_path)
    wb = openpyxl.load_workbook(path)
    wb["Readings"].merge_cells("C2:C3")
    wb.save(path); wb.close()
    with pytest.raises(IngestError, match="Merged range"):
        _ingest(tmp_path)


@pytest.mark.parametrize("rows,match", [([], "no header"), ([["User", None, "Signal"]], "nonempty"),
                                         ([["User", "=1+1", "Signal"]], "headers must not contain"),
                                         ([["User", " User "]], "indistinguishable")])
def test_invalid_headers_fail(tmp_path, rows, match):
    _write(tmp_path, {"Readings": rows})
    with pytest.raises(IngestError, match=match):
        _ingest(tmp_path)


def test_header_only_and_entirely_rejected_sheet_produce_valid_empty_outputs(tmp_path):
    for i, rows in enumerate(([HEADER], [HEADER, ["001", datetime(2024, 1, 1), "=1+1"]])):
        root = tmp_path / str(i)
        root.mkdir()
        _write(root, {"Readings": rows})
        result = _ingest(root)
        assert result.observations.empty and result.events.empty and result.participant_attributes.empty
        write_outputs(result, root / "m1", root, record_git=False)
        assert read_table(root / "m1/observations.parquet", observation_schema()).empty


def test_blank_rows_missing_cells_and_excess_data_are_accounted_for(tmp_path):
    _write(tmp_path, {"Readings": [HEADER, [],
        ["001", datetime(2024, 1, 1), 60],
        ["002", datetime(2024, 1, 1), 61, None, None, None, "unlabelled extra"],
    ]})
    result = _ingest(tmp_path)
    assert result.observations.source_row.tolist() == [3]
    assert result.file_stats.n_blank_lines.iloc[0] == 1
    assert result.file_stats.n_records.iloc[0] == 2
    assert result.rejected_records.reason.tolist() == ["field_count_mismatch"]


def test_csv_default_and_explicit_format_keep_same_behavior(tmp_path):
    (tmp_path / "input.csv").write_text("User,Time,Signal,Event,Weight,Note\n001,2024-01-01 00:00:00,60,yes,70,text\n")
    cfg = _config()
    cfg["tables"][0]["files"]["path"] = "input.csv"
    cfg["tables"][0].pop("read")
    default = _ingest(tmp_path, cfg)
    cfg["tables"][0]["read"] = {"format": "csv"}
    explicit = _ingest(tmp_path, cfg)
    pd.testing.assert_frame_equal(default.observations, explicit.observations)
    assert default.observations.source_sheet.isna().all()
    assert default.events.event_id.tolist() == explicit.events.event_id.tolist()
    assert default.observations.source_row.tolist() == [2]


@pytest.mark.parametrize("read", [{"format": "xls", "sheet": "Readings"}, {"format": "xlsx"},
    {"format": "xlsx", "sheet": 0}, {"format": "xlsx", "sheet": ""}, {"sheet": "Readings"},
    {"format": "xlsx", "sheet": "Readings", "delimiter": ","}])
def test_invalid_read_configs(read):
    cfg = _config(); cfg["tables"][0]["read"] = read
    with pytest.raises(ConfigError):
        SourceConfig.from_mapping(cfg)


def test_direct_read_spec_and_missing_sheet_validation(tmp_path):
    with pytest.raises(ConfigError):
        ReadSpec(format="xlsx")
    _write(tmp_path)
    cfg = _config(("Missing",))
    with pytest.raises(IngestError, match="not found"):
        _ingest(tmp_path, cfg)
    cfg = _config(); cfg["tables"][0]["read"]["header_row"] = 5
    with pytest.raises(IngestError, match="ends before"):
        _ingest(tmp_path, cfg)


@pytest.mark.parametrize("identity_change", [{"source_sheet": "Other"}, {"source_table": "other"}])
def test_transform_identity_distinguishes_sheet_and_table(tmp_path, identity_change):
    _write(tmp_path)
    cfg = SourceConfig.from_mapping(_config())
    engine = _Engine(cfg, tmp_path, syn.concepts(), _utc_now)
    result = engine.run()
    before = pd.concat([result.observations, result.observations.assign(**identity_change)], ignore_index=True)
    tr = TransformSpec.parse(
        "transform", {"name": "synthetic.identity", "basis": "structural"})
    removed, flags = engine._check_transform_output(tr, before, before.copy())
    assert removed.empty and not flags


def test_cli_xlsx_run_records_manifest_and_report(tmp_path, capsys):
    _write(tmp_path)
    config = tmp_path / "source.yaml"
    config.write_text(yaml.safe_dump(_config()), encoding="utf-8")
    out = tmp_path / "m1"
    code = main(["ingest", "--source", str(config), "--concepts", *map(str, syn.CONCEPT_FILES),
                 "--data-root", str(tmp_path), "--out", str(out), "--base-dir", str(tmp_path)])
    assert code == 0 and "Ingestion SUCCESS" in capsys.readouterr().out
    manifest = json.loads((out / "_provenance/manifest.json").read_text())
    assert manifest["inputs"][0]["path"] == "input.xlsx"
    assert len(manifest["inputs"]) == 1
    assert "Readings" in (out / "ingestion_report.md").read_text()
    assert "source_sheet" in (out / "ingestion_report.md").read_text()
    assert pd.read_parquet(out / "events.parquet").source_sheet.tolist() == ["Readings"]


def test_legacy_parquet_without_new_lineage_still_reads(tmp_path):
    from conftest import make_observations
    legacy = observation_schema().remove_columns(["source_sheet", "source_table"])
    legacy.metadata = {**legacy.metadata, "schema_version": "0.2"}
    original = make_observations()
    path = tmp_path / "legacy.parquet"
    write_table(original, legacy, path)
    back = read_table(path, observation_schema())
    pd.testing.assert_frame_equal(back, original)


def test_xlsx_and_csv_produce_same_standardised_values(tmp_path):
    _write(tmp_path)
    excel = _ingest(tmp_path)
    (tmp_path / "input.csv").write_text("User,Time,Signal,Event,Weight,Note\n001,2024-01-01 12:00:00,60,yes,70,text\n")
    cfg = _config()
    cfg["tables"][0]["files"]["path"] = "input.csv"
    cfg["tables"][0].pop("read")
    text = _ingest(tmp_path, cfg)
    cols = [c for c in excel.observations if c not in ("source_file", "source_sheet")]
    pd.testing.assert_frame_equal(excel.observations[cols], text.observations[cols])


def test_transform_diagnostics_and_removal_rejections_keep_sheet(tmp_path):
    _write(tmp_path, {"Readings": [HEADER,
        ["001", datetime(2024, 1, 1), 60, "yes", 70, None],
        ["001", datetime(2024, 1, 1, 0, 1), 61, "yes", 70, None],
    ]})
    cfg = _config()
    cfg["plugins"] = ["synthetic_plugin"]
    cfg["annotations"] = syn.TEST_ANNOTATIONS
    cfg["tables"][0]["observations"][0]["transforms"] = [
        {"name": "synthetic.classify_origin", "params": {"lattice_min": 1, "min_readings": 1},
         "basis": "assumption", "assumption_ids": ["A-SYN-01"],
         "flags": ["inferred_native", "inferred_interpolated", "origin_undetermined"]},
        {"name": "synthetic.keep_every_other", "basis": "assumption", "assumption_ids": ["A-SYN-01"],
         "flags": ["lattice_reading"]},
    ]
    result = _ingest(tmp_path, cfg)
    assert result.stream_diagnostics.source_sheet.eq("Readings").all()
    assert result.stream_diagnostics.source_table.eq("readings_0").all()
    assert not result.stream_diagnostics.empty
    removed = result.rejected_records.query("reason == 'removed_by_transform'")
    assert removed.source_sheet.tolist() == ["Readings"]
    assert removed.source_row.tolist() == [3]
