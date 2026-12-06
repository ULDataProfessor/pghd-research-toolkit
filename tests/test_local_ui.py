"""The local mapping screen reuses ingestion and keeps all source fixtures fictional."""

import hashlib
import io
import json
from dataclasses import replace
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
import yaml

from pghd_ready.core.concepts import ConceptRegistry
from pghd_ready.core.config import SourceConfig
from pghd_ready.core.ingest import ingest_source
from pghd_ready.local_ui import launcher
from pghd_ready.local_ui.service import (
    ImportMapping, MappingError, ObservationMapping, TIMEZONE_MODES, UploadedSource,
    build_source_config, example_source, inspect_upload, registry_provenance,
    reset_mapping_state, run_import, source_units, starter_registry, uploaded_source,
)

ROOT = Path(__file__).resolve().parents[1]


def mapping(**changes):
    base = ImportMapping("participant", "time", (ObservationMapping("heart_rate", "heart_rate", "/min", "pulse"),),
                         "ISO8601", TIMEZONE_MODES[0])
    return replace(base, **changes)


def test_packaged_registry_snapshots_match_repository_definitions():
    packaged = files("pghd_ready.local_ui.resources")
    for name, original in (("shared.yaml", "configs/concepts/shared.yaml"),
                           ("cardiometabolic.yaml", "configs/conditions/cardiometabolic.yaml")):
        assert yaml.safe_load(packaged.joinpath(name).read_text()) == yaml.safe_load((ROOT / original).read_text())
    assert "/min" in source_units("heart_rate")
    assert "mmol/L" in source_units("glucose_interstitial")
    assert "kg" not in source_units("glucose_interstitial")
    assert starter_registry().get("heart_rate").description
    for source in registry_provenance()["snapshots"]:
        assert source["sha256"] == hashlib.sha256(packaged.joinpath(source["resource"]).read_bytes()).hexdigest()


def test_uploaded_names_cannot_choose_a_filesystem_path(tmp_path):
    content = example_source().content
    source = uploaded_source("../../folder/records.csv", content)
    assert source.filename == "source.csv"
    victim = tmp_path / "existing.csv"
    victim.write_text("unchanged", encoding="utf-8")
    for name in (str(victim), "../existing.csv", "nested/source.csv", "source.xlsx"):
        with pytest.raises(MappingError, match="fixed local basename"):
            UploadedSource(name, "csv", content)
    assert victim.read_text() == "unchanged"


@pytest.mark.parametrize("name, content, message", [
    ("source.txt", b"a", "csv or .xlsx"), ("source.csv", b"", "empty"),
    ("source.xlsx", b"not a zip", "readable .xlsx"),
    ("source.csv", bytearray(b"a"), "empty"),
])
def test_invalid_uploads_fail(name, content, message):
    with pytest.raises(MappingError, match=message):
        uploaded_source(name, content)


def test_upload_and_expansion_limits_are_enforced(monkeypatch):
    import pghd_ready.local_ui.service as service
    monkeypatch.setattr(service, "MAX_UPLOAD_BYTES", 4)
    with pytest.raises(MappingError, match="20 MiB"):
        uploaded_source("source.csv", b"12345")
    monkeypatch.setattr(service, "MAX_UPLOAD_BYTES", 100000)
    monkeypatch.setattr(service, "MAX_WORKBOOK_XML_BYTES", 1)
    with pytest.raises(MappingError, match="expanded workbook"):
        uploaded_source("source.xlsx", _workbook_bytes())


def test_csv_import_bundle_is_reusable_without_repository_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = example_source()
    output = run_import(source, mapping())
    assert output.status == "success"
    assert output.summary["rows"]["observations"] == 4
    assert not list(tmp_path.iterdir())  # the operation uses and cleans its own temporary directory
    with ZipFile(io.BytesIO(output.archive)) as bundle:
        names = bundle.namelist()
        assert "source.yaml" in names and "concepts.yaml" in names and "registry_provenance.json" in names
        assert "results/observations.parquet" in names and "results/_provenance/manifest.json" in names
        assert not any(name.startswith("raw/") or Path(name).is_absolute() or ".." in Path(name).parts for name in names)
        provenance = json.loads(bundle.read("registry_provenance.json"))
        assert provenance["input_sha256"] == source.digest
        assert provenance["concepts_yaml_sha256"] == hashlib.sha256(bundle.read("concepts.yaml")).hexdigest()
        obs = pd.read_parquet(io.BytesIO(bundle.read("results/observations.parquet")))
        assert sorted(obs.participant_id.unique()) == ["local_import:001", "local_import:002"]
        assert obs.is_interpolated.isna().all()
        assert obs.source_file.eq("source.csv").all()
        bundle.extractall(tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / source.filename).write_bytes(source.content)
    again = ingest_source(SourceConfig.from_yaml(tmp_path / "source.yaml"), raw,
                          ConceptRegistry.from_yaml(tmp_path / "concepts.yaml"))
    pd.testing.assert_frame_equal(again.observations, obs)


def _workbook_bytes(formula=False):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.title = "Records"
    wb.active.append(["participant", "time", "value"])
    wb.active.append(["001", datetime(2024, 1, 1, 8), 5.0])
    wb.active.append(["002", datetime(2024, 1, 1, 9), "=1+5" if formula else 6.0])
    buffer = io.BytesIO()
    wb.save(buffer)
    wb.close()
    return buffer.getvalue()


def test_xlsx_import_preserves_sheet_rows_dates_units_and_timezone_assumption():
    source = uploaded_source(r"C:\folder\records.XLSX", _workbook_bytes())
    assert source.filename == "source.xlsx"
    chosen = mapping(sheet="Records", observations=(ObservationMapping("value", "glucose_interstitial", "mmol/L", "sensor"),),
                     timezone_mode=TIMEZONE_MODES[2], timezone="America/Edmonton",
                     timezone_rationale="The fictional export uses the device's local clock.")
    config = build_source_config(source, chosen)
    assert config["annotations"]["assumptions"]["A-UI-TZ-01"]["rationale"] == chosen.timezone_rationale
    output = run_import(source, chosen)
    with ZipFile(io.BytesIO(output.archive)) as bundle:
        obs = pd.read_parquet(io.BytesIO(bundle.read("results/observations.parquet")))
        assert obs.source_sheet.tolist() == ["Records", "Records"]
        assert obs.source_row.tolist() == [2, 3]
        assert obs.value.tolist() == pytest.approx([90.08, 108.096])
        assert obs.timestamp.iloc[0] == pd.Timestamp("2024-01-01T15:00:00Z")
        assert obs.raw_value.tolist() == ["5", "6"]


def test_xlsx_formulas_use_existing_rejection_policy():
    source = uploaded_source("records.xlsx", _workbook_bytes(formula=True))
    chosen = mapping(sheet="Records", observations=(ObservationMapping("value", "heart_rate", "/min", "pulse"),))
    output = run_import(source, chosen)
    assert output.status == "warnings"
    assert output.summary["rows"]["observations"] == 1
    assert output.summary["rejected_by_reason"]["excel_formula_cell"] == 1


@pytest.mark.parametrize("changes, message", [
    ({"participant_column": "time"}, "distinct"),
    ({"observations": ()}, "between 1"),
    ({"source_name": "../source"}, "Source name"),
    ({"timezone_mode": "guess"}, "explicit"),
    ({"timestamp_format": "mixed"}, "strptime"),
    ({"timezone_mode": TIMEZONE_MODES[2]}, "rationale"),
    ({"timezone_mode": TIMEZONE_MODES[2], "timezone": "not/a/zone", "timezone_rationale": "test"}, "IANA"),
    ({"observations": (ObservationMapping("heart_rate", "body_weight", "kg", "weight"),)}, "numeric observation"),
    ({"observations": (ObservationMapping("heart_rate", "heart_rate", "mg/dL", "pulse"),)}, "source unit"),
])
def test_invalid_mappings_do_not_reach_ingestion(changes, message):
    with pytest.raises(MappingError, match=message):
        build_source_config(example_source(), mapping(**changes))


def test_missing_current_column_is_rejected():
    with pytest.raises(MappingError, match="not present"):
        run_import(example_source(), mapping(participant_column="old_id"))


def test_source_change_clears_mappings_and_results_only():
    state = {"map_participant": "id", "map_unit_x": "/min", "result": object(), "result_signature": "old",
             "layout_header": 2, "source_mode": "Upload a file"}
    reset_mapping_state(state)
    assert state == {"layout_header": 2, "source_mode": "Upload a file"}


def test_launcher_uses_loopback_and_disables_telemetry_and_browser(monkeypatch):
    commands = []
    monkeypatch.setattr(launcher, "find_spec", lambda name: object())
    monkeypatch.setattr(launcher.subprocess, "call", lambda cmd: commands.append(cmd) or 0)
    assert launcher.launch(8765) == 0
    args = commands[0]
    assert args[1:4] == ["-m", "streamlit", "run"]
    assert Path(args[4]).is_file()
    assert "--server.address=127.0.0.1" in args
    assert "--server.port=8765" in args
    assert "--server.headless=true" in args
    assert "--browser.gatherUsageStats=false" in args
    assert "--server.enableCORS=true" in args and "--server.enableXsrfProtection=true" in args
    with pytest.raises(ValueError, match="port"):
        launcher.launch(0)


def test_demo_screen_import_and_mapping_invalidation():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src/pghd_ready/local_ui/app.py"), default_timeout=20).run()
    assert not app.exception
    app.radio(key="source_mode").set_value("Fictional example").run()
    assert not app.exception
    assert app.checkbox(key="layout_preview").value is False
    assert not app.dataframe
    app.selectbox(key="map_participant").select("participant")
    app.selectbox(key="map_timestamp").select("time")
    app.run()
    app.multiselect(key="map_columns").select("heart_rate").run()
    token = hashlib.sha256(b"heart_rate").hexdigest()[:12]
    app.selectbox(key=f"map_concept_{token}").select("heart_rate").run()
    app.selectbox(key=f"map_unit_{token}").select("/min")
    app.selectbox(key="map_format_choice").select("ISO8601")
    app.selectbox(key="map_timezone_mode").select(TIMEZONE_MODES[0])
    app.run()
    assert not app.button(key="run_import").disabled
    app.button(key="run_import").click().run()
    assert not app.exception
    assert app.success[0].value == "Import completed."
    assert app.session_state["result"].summary["rows"]["observations"] == 4
    app.text_input(key="map_source_name").set_value("changed").run()
    assert "result" not in app.session_state
    app.button(key="run_import").click().run()
    assert "result" in app.session_state
    app.checkbox(key="layout_preview").check().run()
    assert app.dataframe
    app.number_input(key="layout_header").set_value(2).run()
    assert not app.exception
    assert "result" not in app.session_state
    assert app.selectbox(key="map_participant").value is None
    assert app.multiselect(key="map_columns").value == []
    assert app.checkbox(key="layout_preview").value is False
    app.radio(key="source_mode").set_value("Upload a file").run()
    assert not app.exception
    assert "map_participant" not in app.session_state
