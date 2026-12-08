"""Local source inspection uses fictional data and never changes inputs."""

import json
from datetime import datetime, time
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from pghd_ready.cli import main
from pghd_ready.core.source_inspection import InspectionError, inspect_source, inspect_workbook, render_inspection


def test_csv_multiline_records_keep_physical_coordinates(tmp_path):
    path = tmp_path / "readings.csv"
    original = 'preamble,not a header\nID,Comment,Value\n001,"two\nlines",3\n\n002,ordinary,4\n003,later,5\n'
    path.write_text(original, encoding="utf-8")
    result = inspect_source(path, header_row=2, preview_rows=3, scan_rows=3)
    assert result["header"]["source_row"] == 2
    assert [c["coordinate"] for c in result["header"]["columns"]] == ["R2C1", "R2C2", "R2C3"]
    assert [(r["source_row"], r["source_end_row"]) for r in result["preview"]] == [(3, 4), (5, 5), (6, 6)]
    assert result["preview"][0]["cells"][0]["value"] == "001"
    assert result["preview"][0]["cells"][1]["value"] == "two\nlines"
    assert result["scan"]["records_inspected"] == 3
    assert result["scan"]["blank_records"] == 1
    assert result["scan"]["has_more_rows"] is True
    assert path.read_text(encoding="utf-8") == original
    assert result == inspect_source(path, header_row=2, preview_rows=3, scan_rows=3)


def test_csv_default_has_no_data_values_and_reports_header_problems(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text(" ID ,id,,Status\nprivate-token,001,7,active\n", encoding="utf-8")
    report = inspect_source(path)
    assert report["preview"] == []
    assert "private-token" not in json.dumps(report)
    assert "private-token" not in render_inspection(report)
    issues = {issue["code"]: issue for issue in report["issues"]}
    assert issues["duplicate_header"]["coordinates"] == ["R1C1", "R1C2"]
    assert issues["blank_header"]["coordinates"] == ["R1C3"]
    assert report["scan"]["has_more_rows"] is False


def test_csv_explicit_format_and_separator_and_column_value_bounds(tmp_path):
    path = tmp_path / "records.txt"
    path.write_text("ID;Comment;Unshown\n0001;" + "z" * 400 + ";x\n", encoding="utf-8")
    result = inspect_source(path, format="csv", delimiter=";", preview_rows=1, max_columns=2)
    assert result["preview"][0]["cells"][0]["value"] == "0001"
    text = result["preview"][0]["cells"][1]
    assert len(text["value"]) == 200
    assert text["value_truncated"] is True
    assert len(result["header"]["columns"]) == 2
    assert "columns_truncated" in {i["code"] for i in result["issues"]}


def test_csv_multiline_header_and_empty_scan(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text('"Long\nheading",ID\nfirst,0001\n', encoding="utf-8")
    result = inspect_source(path, scan_rows=0)
    assert result["header"]["source_end_row"] == 2
    assert result["scan"]["records_inspected"] == 0
    assert result["scan"]["has_more_rows"] is True
    assert result["scan"]["cell_types"] == {}


@pytest.mark.parametrize("options, message", [
    ({"header_row": 0}, "header_row"), ({"header_row": True}, "header_row"),
    ({"preview_rows": 101}, "preview_rows"), ({"preview_rows": -1}, "preview_rows"),
    ({"scan_rows": 10001}, "scan_rows"), ({"scan_rows": False}, "scan_rows"),
    ({"preview_rows": 2, "scan_rows": 1}, "exceed"),
    ({"max_columns": 257}, "max_columns"), ({"max_columns": 0}, "max_columns"),
    ({"sheet": "Data"}, "only to xlsx"), ({"delimiter": "::"}, "one character"),
    ({"format": "xls"}, "csv.*xlsx"),
])
def test_invalid_inspection_options_fail(tmp_path, options, message):
    path = tmp_path / "source.csv"
    path.write_text("ID\n001\n", encoding="utf-8")
    with pytest.raises(InspectionError, match=message):
        inspect_source(path, **options)


def test_missing_empty_and_malformed_csv_are_explained(tmp_path):
    path = tmp_path / "source.csv"
    with pytest.raises(InspectionError, match="not found"):
        inspect_source(path)
    path.write_text("", encoding="utf-8")
    with pytest.raises(InspectionError, match="No header"):
        inspect_source(path)
    path.write_text("ID\n", encoding="utf-8")
    with pytest.raises(InspectionError, match="before header_row"):
        inspect_source(path, header_row=3)
    path.write_text('ID,Name\n1,"unclosed\n', encoding="utf-8")
    with pytest.raises(InspectionError, match="CSV could not be parsed"):
        inspect_source(path)


@pytest.fixture
def workbook_path(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "example.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Records"
    ws.append(["Metadata"])
    ws.merge_cells("A1:C1")
    ws.append(["ID", "Recorded at", "Result", "Calculated", "Status"])
    ws.append(["0001", datetime(2024, 1, 2, 8, 30), 7.5, "=C3*2", True])
    ws["C3"].number_format = "0.00"
    ws.append(["0002", time(9, 15), None, "#DIV/0!", False])
    ws.append(["0003", datetime(2024, 1, 3), 9, "=C5*2", True])
    hidden = wb.create_sheet("Hidden records")
    hidden.sheet_state = "hidden"
    hidden.append(["Value", " value ", None, "Label"])
    hidden.append([4, 5, None, "not printed by default"])
    hidden.merge_cells("C1:D1")
    hidden.merge_cells("A2:B2")
    wb.save(path)
    wb.close()
    return path


def test_workbook_inventory_requires_explicit_sheet(workbook_path):
    original = workbook_path.read_bytes()
    result = inspect_source(workbook_path)
    assert [s["name"] for s in result["sheets"]] == ["Records", "Hidden records"]
    assert result["sheets"][1]["state"] == "hidden"
    assert result["header"] is result["scan"] is None
    assert result["preview"] == []
    assert result["selected_sheet"] is None
    assert result["workbook_epoch"] == "1899-12-30T00:00:00"
    assert workbook_path.read_bytes() == original
    with pytest.raises(InspectionError, match="Select a worksheet"):
        inspect_source(workbook_path, preview_rows=1)
    with pytest.raises(InspectionError, match="not found"):
        inspect_source(workbook_path, sheet="records")


def test_workbook_types_formulas_dates_and_bounded_scan(workbook_path):
    original = workbook_path.read_bytes()
    report = inspect_workbook(workbook_path, sheet="Records", header_row=2, preview_rows=2, scan_rows=2)
    assert report["header"]["columns"][0]["coordinate"] == "A2"
    assert [r["source_row"] for r in report["preview"]] == [3, 4]
    first, second = [r["cells"] for r in report["preview"]]
    assert first[0]["value"] == "0001"
    assert first[1]["type"] == "datetime"
    assert first[1]["value"] == "2024-01-02T08:30:00"
    assert first[2]["value"] == 7.5 and first[2]["number_format"] == "0.00"
    assert first[3]["type"] == "formula" and first[3]["value"] == "=C3*2"
    assert first[4]["value"] is True
    assert second[1]["type"] == "time"
    assert second[3]["type"] == "error"
    assert report["scan"]["formula_cells"] == 1  # the formula on row 5 is outside this scan
    assert report["scan"]["error_cells"] == 1
    assert report["scan"]["has_more_rows"] is True
    assert report["merged_ranges"]["count"] == 1
    assert report["merged_ranges"]["header_count"] == 0
    assert "merged_header_cells" not in {i["code"] for i in report["issues"]}
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report == inspect_workbook(workbook_path, sheet="Records", header_row=2, preview_rows=2, scan_rows=2)
    assert workbook_path.read_bytes() == original


def test_workbook_hidden_sheet_and_merged_headers_are_reported(workbook_path):
    report = inspect_source(workbook_path, sheet="Hidden records")
    codes = {i["code"] for i in report["issues"]}
    assert {"hidden_sheet", "duplicate_header", "merged_header_cells", "merged_data_cells"} <= codes
    assert report["merged_ranges"]["header_examples"] == ["C1:D1"]
    assert report["merged_ranges"]["data_examples"] == ["A2:B2"]
    assert report["preview"] == []
    assert "not printed by default" not in json.dumps(report)


def test_workbook_stale_dimensions_do_not_hide_rows(workbook_path, tmp_path):
    path = tmp_path / "stale.xlsx"
    with ZipFile(workbook_path) as source, ZipFile(path, "w", compression=ZIP_DEFLATED) as output:
        for entry in source.infolist():
            contents = source.read(entry.filename)
            if entry.filename == "xl/worksheets/sheet1.xml":
                assert b'<dimension ref="A1:E5"' in contents
                contents = contents.replace(b'<dimension ref="A1:E5"', b'<dimension ref="A1:A1"')
            output.writestr(entry, contents)
    report = inspect_workbook(path, sheet="Records", header_row=2, preview_rows=3)
    assert report["sheets"][0]["declared_max_row"] == 1
    assert [r["source_row"] for r in report["preview"]] == [3, 4, 5]
    assert report["scan"]["has_more_rows"] is False


def test_workbook_nontext_blank_headers_and_1904_epoch(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from openpyxl.utils.datetime import CALENDAR_MAC_1904

    path = tmp_path / "typed.xlsx"
    wb = openpyxl.Workbook()
    wb.epoch = CALENDAR_MAC_1904
    wb.active.append([42, None, "=1+1", "ID"])
    wb.active.append([datetime(2024, 1, 1), None, 2, "001"])
    wb.save(path)
    wb.close()
    report = inspect_workbook(path, sheet="Sheet", preview_rows=1)
    codes = {i["code"] for i in report["issues"]}
    assert {"nontext_header", "blank_header", "formula_or_error_header"} <= codes
    assert report["workbook_epoch"] == "1904-01-01T00:00:00"
    assert report["preview"][0]["cells"][0]["value"] == "2024-01-01T00:00:00"


def test_cli_json_and_errors_are_local(tmp_path, capsys):
    path = tmp_path / "source.csv"
    path.write_text("ID,Result\n001,6\n002,7\n", encoding="utf-8")
    assert main(["inspect", str(path), "--preview-rows", "1", "--json"]) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert len(result["preview"]) == 1
    assert result["preview"][0]["cells"][0]["value"] == "001"
    assert main(["inspect", str(path), "--header-row", "0"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "header_row" in captured.err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source.csv"]


def test_workbook_requires_optional_dependency(tmp_path, monkeypatch):
    path = tmp_path / "empty.xlsx"
    path.touch()
    monkeypatch.setitem(__import__("sys").modules, "openpyxl", None)
    with pytest.raises(InspectionError, match="pghd-ready\\[excel\\]"):
        inspect_workbook(path)
