# Excel worksheet ingestion

The existing `pghd-ready ingest` command supports explicitly selected `.xlsx` worksheets through an optional dependency. CSV remains the default. Install Excel support in the project's environment:

```bash
python -m pip install -e '.[excel]'
```

Configure one table per worksheet selection. File paths remain paths to real workbooks; sheet names are separate configuration fields. A sheet name is required and matched exactly. No first-sheet guessing occurs.

```yaml
source: example_workbook
version: "1"
temporal:
  output_timezone: null  # preserve naive source clock times; do not infer a timezone

tables:
  - name: readings
    files: {path: example.xlsx}
    read:
      format: xlsx
      sheet: Readings
      header_row: 2
      drop_columns: [Notes]
    participant_id: {from: column, column: Participant}
    timestamp: {column: Recorded, format: ISO8601}
    observations:
      - stream_id: pulse
        concept: heart_rate
        column: Pulse
        unit: /min
```

This illustrative workbook has headers on row 2 and `Participant`, `Recorded`, `Pulse` and `Notes` columns. Use the shared concept registry:

```bash
pghd-ready ingest --source source.yaml --concepts configs/concepts/shared.yaml \
  --data-root data/raw/example --out data/processed/example
```

`header_row` means a 1-based physical worksheet row for XLSX, and a physical text line for CSV. Metadata above that row is skipped without interpretation. Headers must be nonempty through the final populated header column. Duplicate labels are disambiguated as for CSV; aliases that remain ambiguous after normalization fail. Nonempty data beyond the header width are rejected with their contents. Missing cells remain missing; empty worksheet rows are counted and skipped.

## Values, dates and unsupported cells

| Stored cell | Ingestion text |
|---|---|
| Text | Unchanged, including leading zeros in identifiers |
| Number | Python numeric string; no display-format padding, currency decoration or percent rescaling |
| Boolean | `TRUE` or `FALSE`; not silently converted to numeric 1/0 |
| Date/datetime | ISO date/time text using the workbook's declared 1900/1904 epoch |
| Time of day | ISO time text, with no inferred calendar date |
| Duration | Explicit duration text, not silently reinterpreted as a timestamp or numeric measurement |
| Empty | Missing, even when custom missing-text markers are configured |

Excel date interpretation follows the installed `openpyxl` reader. The read step records its version, workbook epoch, canonicalization policy and selected-cell type counts. Display number formats do not create identifier padding: numeric `12` displayed as `0012` is ingested as `12`, while stored text `0012` stays `0012`. Original workbooks are retained unchanged and hashed. Text fields enter the ordinary configured missing-value, numeric, timestamp, unit and flag processing.

Use `timestamp.format: ISO8601` for genuine Excel datetime cells. Numeric cells without date formatting remain numeric text; no serial-date inference is attempted. Excel timestamps have no timezone. Existing `assume_timezone` requirements and documented/assumption-based justification apply when producing timezone-aware output. No timezone is inferred from workbook locale or number formats.

Formulas are never evaluated and cached results are never substituted. A data row containing a formula or Excel error in a selected column is rejected as `excel_formula_cell` or `excel_error_cell`. Its original cell coordinates, formula/error text, types and number formats remain in `rejected_records.parquet`. Formula/error cells in explicitly dropped data columns do not reject the selected row. Header formulas/errors fail configuration application.

Merged ranges intersecting selected columns at or below the header cause an explicit failure. No forward-fill is performed. Merges entirely above the header or within dropped data columns do not affect the selected data. Hidden worksheets, rows and columns are included normally; hidden-state counts and worksheet state are logged. Formatting, filters, charts, pivot caches and display styles do not select or transform records.

Ingestion loads the workbook into memory to inspect worksheet structure, merged ranges and hidden content; it is not a streaming reader or a bounded preview. Workbook size and formatting can therefore affect memory and processing time.

This version supports `.xlsx` only, with one named sheet and a header row per table. Legacy `.xls`, macro-enabled `.xlsm`, range selection, headerless sheets, formula caches and workbook editing are outside its scope.

## Lineage and compatibility

New observations, events and participant attributes contain nullable `source_sheet` and `source_table` fields. `source_sheet` is null for CSV; `source_table` is the configured table name. Rejections retain the sheet alongside their existing table field. Source rows are actual worksheet row numbers, and `source_file` stays the real workbook path. Column resolution, filter audits, file statistics and transform diagnostics also carry sheet identity.

XLSX event identifiers and transform row identities distinguish file, sheet and table selection. Reusing a workbook for several configured tables hashes the file once in the ingestion manifest. File statistics remain per selection, and quality-profile source-row denominators join the file, sheet and table so one sheet is not divided by another sheet's rows or by another table's selection of the same sheet. As with CSV, source-row completeness describes the selected source table and is not a device wear-time estimate.

Common-table schema version is `0.3`. The two new nullable lineage columns are optional when validating or reading existing version `0.2` Parquet files. Legacy tables remain readable without invented sheet/table values. CSV parsing, text row numbering and CSV event identifiers retain their previous behavior. Consumers that enforce their own exact column lists should allow the new fields.

Synthetic workbooks are generated in `tests/test_xlsx_ingest.py`; no real participant workbook is distributed.
