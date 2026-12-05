"""Read-only, bounded inspection of delimited files and workbook worksheets.

This reports structure and sampled cell metadata, not validated analytical mappings.
Data values appear only in an explicitly requested preview. Headers are always reported.
"""

from __future__ import annotations

import csv
import json
import math
import posixpath
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .config import normalize_header

MAX_PREVIEW_ROWS = 100
MAX_SCAN_ROWS = 10_000
MAX_COLUMNS = 256
MAX_CELL_CHARS = 200


class InspectionError(ValueError):
    """A source or requested inspection cannot be read as specified."""


def _integer(name: str, value: int, low: int, high: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        bounds = f"{low} to {high}" if high is not None else f">= {low}"
        raise InspectionError(f"{name} must be an integer {bounds}.")


def _options(header_row: int, preview_rows: int, scan_rows: int, max_columns: int) -> None:
    _integer("header_row", header_row, 1)
    _integer("preview_rows", preview_rows, 0, MAX_PREVIEW_ROWS)
    _integer("scan_rows", scan_rows, 0, MAX_SCAN_ROWS)
    _integer("max_columns", max_columns, 1, MAX_COLUMNS)
    if preview_rows > scan_rows:
        raise InspectionError("preview_rows must not exceed scan_rows.")


def _issue(report: dict, code: str, message: str, coordinates: list[str] | None = None,
           coordinate_count: int | None = None) -> None:
    item = {"code": code, "message": message}
    if coordinates:
        item["coordinates"] = coordinates[:20]
        item["coordinates_truncated"] = (len(coordinates) if coordinate_count is None else coordinate_count) > 20
    report["issues"].append(item)


def _value(value: Any) -> tuple[Any, bool]:
    if isinstance(value, (datetime, date, time)):
        value = value.isoformat()
    elif isinstance(value, timedelta):
        value = value.total_seconds()
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        value = getattr(value, "text", None)  # array formulas can carry their expression in .text
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    truncated = isinstance(value, str) and len(value) > MAX_CELL_CHARS
    return (value[:MAX_CELL_CHARS] if truncated else value), truncated


def _cell(value: Any, coordinate: str, column: int, data_type: str | None = None,
          number_format: str | None = None) -> dict[str, Any]:
    if data_type == "f":
        kind = "formula"
    elif data_type == "e":
        kind = "error"
    elif value is None or value == "":
        kind = "blank"
    elif isinstance(value, bool):
        kind = "boolean"
    elif isinstance(value, datetime):
        kind = "datetime"
    elif isinstance(value, date):
        kind = "date"
    elif isinstance(value, time):
        kind = "time"
    elif isinstance(value, timedelta):
        kind = "duration_seconds"
    elif isinstance(value, (int, float)):
        kind = "number"
    else:
        kind = "string"
    serial, truncated = _value(value)
    return {"column": column, "coordinate": coordinate, "type": kind, "value": serial,
            "value_truncated": truncated, "number_format": number_format}


def _report(path: Path, format: str, sheet: str | None, preview_rows: int, scan_rows: int,
            max_columns: int) -> dict[str, Any]:
    return {
        "report_version": 1, "source_file": path.name, "format": format, "inspection_only": True,
        "selected_sheet": sheet, "header": None, "scan": None, "preview": [], "issues": [],
        "limits": {"preview_rows": preview_rows, "scan_rows": scan_rows, "max_columns": max_columns,
                   "max_cell_chars": MAX_CELL_CHARS},
        "notes": ["This is structural inspection, not ingestion or validation of configured mappings.",
                  "Units, timestamp formats, identifiers and timezone policy are not inferred.",
                  "Headers and explicitly requested previews may contain sensitive values; keep the report local."],
    }


def _header(report: dict, cells: list[dict], row: int, end_row: int) -> None:
    report["header"] = {"source_row": row, "source_end_row": end_row, "columns": cells}
    if not cells:
        _issue(report, "empty_header", "The selected header record is empty.")
    blanks, nontext, formulas, truncated = [], [], [], []
    by_name: dict[str, list[str]] = {}
    for cell in cells:
        value = cell["value"]
        name = normalize_header(value) if isinstance(value, str) and not cell["value_truncated"] else None
        cell["normalized_name"] = name
        if value is None or (isinstance(value, str) and not value.strip()):
            blanks.append(cell["coordinate"])
        elif cell["type"] != "string":
            nontext.append(cell["coordinate"])
        if cell["type"] in ("formula", "error"):
            formulas.append(cell["coordinate"])
        if cell["value_truncated"]:
            truncated.append(cell["coordinate"])
        if name:
            by_name.setdefault(name, []).append(cell["coordinate"])
    for code, message, coordinates in (
        ("blank_header", "Header columns have no name.", blanks),
        ("nontext_header", "Header columns contain non-text cells; no names were inferred.", nontext),
        ("formula_or_error_header", "Header columns contain formulas or errors.", formulas),
        ("header_value_truncated", "Long header values are truncated; name matching was not checked for them.", truncated),
        ("duplicate_header", "Header names are repeated after whitespace and case normalization.",
         [coord for coords in by_name.values() if len(coords) > 1 for coord in coords]),
    ):
        if coordinates:
            _issue(report, code, message, coordinates)


def _scan(report: dict, rows, width: int) -> None:
    """Consume at most the requested records plus one look-ahead; no values are retained by default."""
    limit = report["limits"]["scan_rows"]
    preview = report["limits"]["preview_rows"]
    counts: Counter = Counter()
    formula_coords, error_coords, width_coords = [], [], []
    n = blank = wider = 0
    first = last = None
    more = False
    for row, end_row, cells, actual_width in rows:
        if n == limit:
            more = True
            break
        n += 1
        first = row if first is None else first
        last = end_row
        counts.update(cell["type"] for cell in cells)
        blank += int(not cells or all(cell["type"] == "blank" for cell in cells))
        for cell in cells:
            if cell["type"] == "formula" and len(formula_coords) < 20:
                formula_coords.append(cell["coordinate"])
            if cell["type"] == "error" and len(error_coords) < 20:
                error_coords.append(cell["coordinate"])
        if actual_width > width:
            wider += 1
            if len(width_coords) < 20:
                width_coords.append(f"row {row}")
        if n <= preview:
            report["preview"].append({"source_row": row, "source_end_row": end_row, "cells": cells})
    report["scan"] = {
        "records_inspected": n, "first_source_row": first, "last_source_row": last,
        "has_more_rows": more, "blank_records": blank, "cell_types": dict(sorted(counts.items())),
        "formula_cells": counts["formula"], "error_cells": counts["error"],
        "counts_scope": "inspected data records and columns only; excludes the header",
    }
    if formula_coords:
        _issue(report, "formula_cells", "Inspected data contain formulas. Expressions were not evaluated or replaced by cached values.",
               formula_coords, counts["formula"])
    if error_coords:
        _issue(report, "error_cells", "Inspected data contain spreadsheet error cells.", error_coords, counts["error"])
    if width_coords:
        _issue(report, "data_beyond_header", "Inspected records contain fields beyond the selected header width.", width_coords, wider)


def _inspect_csv(path: Path, header_row: int, preview_rows: int, scan_rows: int, max_columns: int,
                 delimiter: str, encoding: str) -> dict[str, Any]:
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise InspectionError("delimiter must be one character.")
    report = _report(path, "csv", None, preview_rows, scan_rows, max_columns)
    report["row_coordinates"] = "1-based physical line where a CSV record begins; source_end_row includes quoted newlines"
    report["read"] = {"format": "csv", "header_row": header_row, "delimiter": delimiter, "encoding": encoding}
    with path.open(encoding=encoding, newline="") as fh:
        for _ in range(header_row - 1):
            if not fh.readline():
                raise InspectionError(f"File ends before header_row={header_row}.")
        reader = csv.reader(fh, delimiter=delimiter, strict=True)
        try:
            header = next(reader, None)
            if header is None:
                raise InspectionError(f"No header record at physical row {header_row}.")
            end = header_row - 1 + reader.line_num
            _header(report, [_cell(value, f"R{header_row}C{col}", col)
                             for col, value in enumerate(header[:max_columns], 1)], header_row, end)
            too_wide = len(header) > max_columns

            def records():
                nonlocal too_wide
                next_row = end + 1
                for record in reader:
                    row, next_row = next_row, header_row + reader.line_num
                    too_wide |= len(record) > max_columns
                    cells = [_cell(value, f"R{row}C{col}", col)
                             for col, value in enumerate(record[:max_columns], 1)]
                    yield row, next_row - 1, cells, len(record)

            _scan(report, records(), len(header))
        except csv.Error as exc:
            raise InspectionError(f"CSV could not be parsed near physical row {header_row - 1 + reader.line_num}: {exc}") from exc
    if too_wide:
        _issue(report, "columns_truncated", f"Only the first {max_columns} columns were inspected and displayed.")
    return report


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _merged_ranges(path: Path, sheet: str, header_row: int) -> dict[str, Any]:
    """Read merge metadata with bounded memory, without loading worksheet cell values into the report."""
    from openpyxl.utils.cell import range_boundaries

    with ZipFile(path) as archive:
        package_rels = ET.fromstring(archive.read("_rels/.rels"))
        workbook = next(rel.attrib["Target"].lstrip("/") for rel in package_rels
                        if rel.attrib.get("Type", "").endswith("/officeDocument"))
        directory, filename = posixpath.split(workbook)
        rels = ET.fromstring(archive.read(posixpath.join(directory, "_rels", filename + ".rels")))
        book = ET.fromstring(archive.read(workbook))
        node = next(el for el in book.iter() if _local_name(el.tag) == "sheet" and el.attrib.get("name") == sheet)
        rid = next(value for key, value in node.attrib.items() if _local_name(key) == "id")
        target = next(rel.attrib["Target"] for rel in rels if rel.attrib.get("Id") == rid)
        part = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(directory, target))
        merged = {"count": 0, "examples": [], "header_count": 0, "header_examples": [],
                  "data_count": 0, "data_examples": []}
        with archive.open(part) as stream:
            stack = []
            for event, element in ET.iterparse(stream, events=("start", "end")):
                if event == "start":
                    stack.append(element)
                    continue
                if _local_name(element.tag) == "mergeCell":
                    ref = element.attrib["ref"]
                    _, low, _, high = range_boundaries(ref)
                    merged["count"] += 1
                    if len(merged["examples"]) < 20:
                        merged["examples"].append(ref)
                    for key, applies in (("header", low <= header_row <= high), ("data", high > header_row)):
                        if applies:
                            merged[f"{key}_count"] += 1
                            if len(merged[f"{key}_examples"]) < 20:
                                merged[f"{key}_examples"].append(ref)
                stack.pop()
                if stack:
                    stack[-1].remove(element)
                element.clear()
        merged["examples_truncated"] = merged["count"] > len(merged["examples"])
        return merged


def inspect_workbook(path: str | Path, *, sheet: str | None = None, header_row: int = 1,
                     preview_rows: int = 0, scan_rows: int = 100, max_columns: int = 100) -> dict[str, Any]:
    """Inventory an .xlsx workbook; inspect data only when an exact worksheet name is supplied.

    Cell counts cover at most ``scan_rows`` data rows and ``max_columns`` columns. Merge metadata
    is read across the selected worksheet with bounded memory. No formulas are evaluated.
    """
    _options(header_row, preview_rows, scan_rows, max_columns)
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise InspectionError("Workbook inspection supports .xlsx files only.")
    if sheet is not None and (not isinstance(sheet, str) or not sheet):
        raise InspectionError("sheet must be an exact non-empty worksheet name.")
    if sheet is None and preview_rows:
        raise InspectionError("Select a worksheet with sheet before requesting a data preview.")
    try:
        from openpyxl import load_workbook
        from openpyxl.utils.cell import get_column_letter
    except ImportError as exc:
        raise InspectionError("Excel inspection requires the optional dependency: pip install 'pghd-ready[excel]'.") from exc

    report = _report(path, "xlsx", sheet, preview_rows, scan_rows, max_columns)
    report["row_coordinates"] = "1-based physical worksheet row; cell coordinates are worksheet addresses"
    report["read"] = {"format": "xlsx", "sheet": sheet, "header_row": header_row}
    workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
    try:
        report["workbook_epoch"] = workbook.epoch.isoformat()
        report["sheets"] = [{"name": ws.title, "state": ws.sheet_state,
                             "declared_max_row": ws.max_row, "declared_max_column": ws.max_column}
                            for ws in workbook.worksheets]
        report["notes"].append("Worksheet dimensions are producer-declared metadata, not verified data counts.")
        if sheet is None:
            return report
        if sheet not in [ws.title for ws in workbook.worksheets]:
            raise InspectionError(f"Worksheet {sheet!r} was not found; choose an exact name from the inventory.")
        ws = workbook[sheet]
        if ws.sheet_state != "visible":
            _issue(report, "hidden_sheet", "The selected worksheet is hidden; it was explicitly selected and included.")
        declared_width = ws.max_column
        ws.reset_dimensions()  # inspect actual rows even when producer dimensions are stale
        rows = ws.iter_rows(min_row=header_row, max_col=max_columns + 1)
        try:
            header = next(rows, None)
            if header is None:
                raise InspectionError(f"No worksheet header at row {header_row}.")
            width = max((i for i, cell in enumerate(header, 1) if cell.value is not None), default=0)

            def cells_at(values, row, count):
                return [_cell(cell.value, f"{get_column_letter(col)}{row}", col, cell.data_type, cell.number_format)
                        for col, cell in enumerate(values[:count], 1)]

            _header(report, cells_at(header, header_row, min(width, max_columns)), header_row, header_row)
            too_wide = width > max_columns or (declared_width is not None and declared_width > max_columns)

            def records():
                nonlocal too_wide
                for row, values in enumerate(rows, header_row + 1):
                    populated = max((i for i, cell in enumerate(values, 1) if cell.value is not None), default=0)
                    too_wide |= populated > max_columns
                    yield row, row, cells_at(values, row, min(max(width, populated), max_columns)), populated

            _scan(report, records(), width)
        finally:
            rows.close()
        if too_wide:
            _issue(report, "columns_truncated", f"The worksheet may extend beyond the first {max_columns} inspected columns.")
        report["merged_ranges"] = _merged_ranges(path, sheet, header_row)
        for key in ("header", "data"):
            if report["merged_ranges"][f"{key}_count"]:
                _issue(report, f"merged_{key}_cells", f"Merged ranges intersect the selected {key} rows; no values were filled.",
                       report["merged_ranges"][f"{key}_examples"], report["merged_ranges"][f"{key}_count"])
        report["notes"].append("Dates are typed values decoded using the workbook epoch; no timezone is assigned. Hidden rows and columns are included.")
    finally:
        workbook.close()
    return report


def inspect_source(path: str | Path, *, format: str | None = None, sheet: str | None = None,
                   header_row: int = 1, preview_rows: int = 0, scan_rows: int = 100,
                   max_columns: int = 100, delimiter: str = ",", encoding: str = "utf-8-sig") -> dict[str, Any]:
    """Inspect one local source. The result is deterministic, JSON-compatible and never changes the source.

    ``format`` is csv or xlsx; otherwise the file suffix selects it. CSV fields stay text.
    Workbook inventory does not select the first worksheet automatically. Preview defaults to zero.
    """
    _options(header_row, preview_rows, scan_rows, max_columns)
    path = Path(path)
    if not path.is_file():
        raise InspectionError(f"Source file not found: {path}")
    format = path.suffix.lower().lstrip(".") if format is None else format
    if format == "xlsx":
        return inspect_workbook(path, sheet=sheet, header_row=header_row, preview_rows=preview_rows,
                                scan_rows=scan_rows, max_columns=max_columns)
    if format != "csv":
        raise InspectionError("format must be 'csv' or 'xlsx'; specify format='csv' for other delimited-file extensions.")
    if sheet is not None:
        raise InspectionError("sheet applies only to xlsx sources.")
    return _inspect_csv(path, header_row, preview_rows, scan_rows, max_columns, delimiter, encoding)


def render_inspection(report: dict[str, Any]) -> str:
    """Human-readable rendering of the same bounded report returned by the public APIs."""
    lines = [f"Source: {report['source_file']} ({report['format']})", "Inspection only; mappings and semantics are not validated."]
    if "sheets" in report:
        lines.append("Worksheets (declared dimensions):")
        for sheet in report["sheets"]:
            lines.append(f"  {sheet['name']!r}: {sheet['state']}, {sheet['declared_max_row']} rows x {sheet['declared_max_column']} columns")
    if report["selected_sheet"] is not None:
        lines.append(f"Selected worksheet: {report['selected_sheet']!r}")
    if report["header"] is not None:
        lines.append(f"Header at source row {report['header']['source_row']}:")
        for cell in report["header"]["columns"]:
            suffix = " [truncated]" if cell["value_truncated"] else ""
            lines.append(f"  {cell['coordinate']}: {cell['value']!r} ({cell['type']}){suffix}")
    if report["scan"] is not None:
        scan = report["scan"]
        lines += [f"Inspected data records: {scan['records_inspected']} (limit {report['limits']['scan_rows']}; more rows: {scan['has_more_rows']})",
                  f"Cell types in inspected columns: {json.dumps(scan['cell_types'], sort_keys=True)}",
                  f"Formula cells: {scan['formula_cells']}; error cells: {scan['error_cells']}"]
    for issue in report["issues"]:
        coords = f" ({', '.join(issue['coordinates'])})" if issue.get("coordinates") else ""
        lines.append(f"Issue [{issue['code']}]: {issue['message']}{coords}")
    if report["preview"]:
        lines.append("Explicitly requested data preview:")
        lines.extend(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) for row in report["preview"])
    lines.extend(report["notes"])
    return "\n".join(lines) + "\n"
