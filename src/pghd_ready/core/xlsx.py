"""Explicit XLSX worksheet reading; optional dependency loaded only for this format.

Values are converted to canonical text for the existing ingestion pipeline. Display formatting is
not applied. Formula evaluation, cached formula values, merged-cell filling and timezone inference
are deliberately unsupported.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable

from .config import ReadSpec, normalize_header


class XlsxError(ValueError):
    pass


def _text(cell) -> str | None:
    value = cell.value
    if value is None:
        return None
    if cell.data_type == "f":
        # Array formulas in recent openpyxl versions have a structured value.
        return value if isinstance(value, str) else getattr(value, "text", None) or "[structured formula]"
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        # Keep a duration recognisable as a duration, never silently reinterpret it as a time or number.
        return str(value)
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def read_worksheet(path: Path, spec: ReadSpec, dedupe_header: Callable) -> dict:
    """Return canonical records and explicit rejected-cell audit details for one worksheet selection."""
    if path.suffix.lower() != ".xlsx":
        raise XlsxError("read.format: xlsx requires an .xlsx workbook; legacy .xls and .xlsm are not supported.")
    try:
        from openpyxl import __version__ as openpyxl_version, load_workbook
        from openpyxl.utils.cell import get_column_letter
    except ImportError as exc:
        raise XlsxError("XLSX ingestion requires the optional dependency: pip install 'pghd-ready[excel]'.") from exc
    workbook = load_workbook(path, read_only=False, data_only=False, keep_links=False)
    try:
        if spec.sheet not in workbook.sheetnames:
            raise XlsxError(f"Worksheet {spec.sheet!r} not found in {path.name}.")
        ws = workbook[spec.sheet]
        if not hasattr(ws, "iter_rows"):
            raise XlsxError(f"{spec.sheet!r} is not a data worksheet.")
        if spec.header_row > ws.max_row:
            raise XlsxError(f"Worksheet {spec.sheet!r} ends before header_row {spec.header_row}.")
        header = list(ws.iter_rows(min_row=spec.header_row, max_row=spec.header_row))[0]
        occupied = [i for i, cell in enumerate(header) if cell.value is not None]
        if not occupied:
            raise XlsxError(f"Worksheet {spec.sheet!r} has no header on row {spec.header_row}.")
        width = occupied[-1] + 1
        header = header[:width]
        if any(cell.data_type in ("f", "e") for cell in header):
            raise XlsxError("Worksheet headers must not contain formulas or Excel error cells.")
        if any(cell.value is None or not str(cell.value).strip() for cell in header):
            raise XlsxError("Worksheet headers must be nonempty through the last populated header column.")
        names = dedupe_header([_text(cell) for cell in header])
        ignored = {i for i, name in enumerate(names) if normalize_header(name) in
                   {normalize_header(alias) for alias in spec.drop_columns}}
        selected_columns = set(range(1, width + 1)) - {i + 1 for i in ignored}
        for merged in ws.merged_cells.ranges:
            if merged.max_row >= spec.header_row and any(merged.min_col <= c <= merged.max_col for c in selected_columns):
                raise XlsxError(f"Merged range {merged} intersects selected worksheet columns at/after the header; "
                                "merged values are not filled automatically.")
        records, row_numbers, rejected, overlong = [], [], [], []
        blank = n_records = 0
        types = Counter()
        for cells in ws.iter_rows(min_row=spec.header_row + 1):
            if all(cell.value is None for cell in cells):
                blank += 1
                continue
            n_records += 1
            row = cells[0].row
            values = [_text(cell) for cell in cells]
            last = max(i for i, cell in enumerate(cells) if cell.value is not None) + 1
            if last > width:
                overlong.append((row, values[:last]))
                continue
            issues = [cell for i, cell in enumerate(cells[:width]) if i not in ignored and cell.data_type in ("f", "e")]
            if issues:
                reason = "excel_formula_cell" if any(c.data_type == "f" for c in issues) else "excel_error_cell"
                raw = {cell.coordinate: {"value": _text(cell), "cell_type": cell.data_type,
                                         "number_format": cell.number_format} for cell in cells[:width]}
                rejected.append((row, reason, json.dumps({"cells": raw}, ensure_ascii=False),
                                 "Unsupported selected cells: " + ", ".join(c.coordinate for c in issues)))
                continue
            for i, cell in enumerate(cells[:width]):
                if i not in ignored:
                    types["missing" if cell.value is None else type(cell.value).__name__] += 1
            records.append(values[:width])
            row_numbers.append(row)
        hidden_columns = []
        for dimension in ws.column_dimensions.values():
            if dimension.hidden:
                start = dimension.min or 1
                end = dimension.max or start
                hidden_columns.extend(get_column_letter(c) for c in selected_columns if start <= c <= end)
        metadata = {
            "format": "xlsx", "reader_version": openpyxl_version, "source_sheet": spec.sheet, "worksheet_state": ws.sheet_state,
            "workbook_epoch": workbook.epoch.isoformat(), "header_row": spec.header_row,
            "selected_cell_python_types": dict(sorted(types.items())),
            "cell_type_count_scope": "selected columns in reader-accepted rows, before participant/timestamp validation",
            "formula_policy": "reject_selected_row",
            "error_cell_policy": "reject_selected_row", "merged_cell_policy": "reject_selected_range",
            "hidden_content_policy": "include", "hidden_selected_columns": sorted(set(hidden_columns)),
            "hidden_data_rows": sum(bool(d.hidden) for row, d in ws.row_dimensions.items()
                                    if spec.header_row < row <= ws.max_row),
            "typed_value_normalization": "text unchanged; numbers str; bool TRUE/FALSE; date/time ISO8601; duration text",
            "number_format_policy": "display formatting ignored; stored text identifiers preserved",
            "worksheet_rows": ws.max_row,
        }
        return {"names": names, "records": records, "lines": row_numbers, "n_lines": ws.max_row,
                "n_records": n_records, "blank": blank, "overlong": overlong, "rejected": rejected,
                "metadata": metadata}
    finally:
        workbook.close()
