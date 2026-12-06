# Inspect a source before mapping it

`pghd-ready inspect` reads a local CSV or `.xlsx` workbook and reports its structure.
It does not modify the source, ingest records, evaluate formulas or decide units, identifiers,
timestamp formats or timezones. It does not validate a source configuration or prove that a
dataset is suitable for analysis.

## Inspect CSV headers

```bash
pghd-ready inspect data/raw/example/records.csv
pghd-ready inspect data/raw/example/records.csv --header-row 3 --json
```

The first command reports the header and cell-type counts from at most 100 data records.
It prints no data values by default. Header names are always shown; these can also contain
sensitive information, so keep inspection output local.

`--header-row` is the 1-based physical line where the header starts. Preamble lines are
skipped without parsing. A quoted CSV field can span several physical lines: each preview
record includes both `source_row` and `source_end_row`, and fields have `R<row>C<column>`
coordinates. CSV values remain strings, including identifiers such as `0001`.

For other delimited text extensions, select the CSV reader and delimiter explicitly:

```bash
pghd-ready inspect data/raw/example/records.tsv --format csv --delimiter $'\t'
```

The encoding defaults to `utf-8-sig` and can be set with `--encoding`. No delimiter or
encoding detection is performed.

## Inspect an Excel workbook

Install the optional reader in a repository checkout:

```bash
python -m pip install -e ".[excel]"
pghd-ready inspect data/raw/example/records.xlsx
pghd-ready inspect data/raw/example/records.xlsx --sheet "Records" --header-row 2
```

Without `--sheet`, the command lists worksheet names, visible/hidden state and producer-declared
dimensions only. Those dimensions are not verified data counts. An exact sheet name is required
to inspect its header and data; the first sheet is never selected automatically.

Selected worksheets report physical row numbers and cell addresses such as `B3`, typed cells,
the workbook date epoch, formula/error counts within the inspected region, and merged ranges.
Dates are serialized as ISO text without adding a timezone. Numeric identifiers are reported
as stored numbers; displayed leading zeros are not reconstructed. Cell number formats are
included in explicitly requested previews. Formulas remain expressions and are never evaluated
or substituted with cached results. Hidden rows and columns are included; merged cells are
not filled automatically.

Only `.xlsx` is supported. This command is independent of ingestion support: it reports reader
choices in `read`, but does not produce a complete or validated source YAML configuration.

## Request a bounded preview

```bash
pghd-ready inspect data/raw/example/records.xlsx --sheet "Records" --header-row 2 \
  --preview-rows 5 --scan-rows 100 --max-columns 20 --json
```

- `--preview-rows` defaults to 0 and is limited to 100. It cannot exceed `--scan-rows`.
- `--scan-rows` defaults to 100 and is limited to 10000. It counts CSV records or physical
  worksheet rows after the header, including blank rows. At most one additional record is
  read to determine `has_more_rows`.
- `--max-columns` defaults to 100 and is limited to 256. Wider sources receive a truncation
  issue. Cell-type and formula/error counts cover only inspected columns and data records,
  excluding the header; they are not whole-file totals.
- Displayed cell strings are limited to 200 characters and carry `value_truncated`.
  Truncated header values are excluded from duplicate-name matching.

Data previews may contain participant-level information. Output goes to the local terminal;
the command never uploads it or writes a report file. Do not commit or share previews of
research data. CSV headers and workbook cells are read without changing the input bytes.

Preview and data scanning are bounded. Workbook loading still reads shared workbook metadata,
and merged-range inspection streams the selected worksheet XML to its end with bounded memory.
These limits therefore bound displayed data and sampled counts, not total file-reading time.

## Python API

```python
from pghd_ready.core.source_inspection import inspect_source, inspect_workbook, render_inspection

inventory = inspect_workbook("records.xlsx")
report = inspect_source("records.xlsx", sheet="Records", header_row=2, preview_rows=5)
print(render_inspection(report))
```

Both APIs return deterministic, JSON-compatible dictionaries with `report_version: 1`.
The report contains a worksheet inventory where relevant, the selected header and cell
coordinates, scoped `scan` counts, an explicit `preview`, configured `limits`, and issues
with stable `code` values. Blank/duplicate/non-text headers, formulas, errors, merged ranges,
hidden sheet selection and truncation are reported for review rather than silently repaired.
Inspection succeeds with exit code 0 even when issues are found; unreadable input or invalid
options return exit code 1. A successful inspection is not successful ingestion validation.
