# Local import screen

The optional screen imports numeric observations from one local CSV file or one explicitly
selected worksheet in an `.xlsx` workbook. It reuses the source-inspection and ingestion
engines. It is an interface for creating explicit mappings, not an automatic interpretation
of a dataset or an assessment of research readiness.

## Start it

From a repository checkout:

```bash
python -m pip install -e ".[ui]"
pghd-ready ui
```

Open **http://127.0.0.1:8501** yourself. The launcher binds to `127.0.0.1`, keeps Streamlit's
CORS/XSRF protection enabled, disables automatic browser opening and usage telemetry, and
does not serve an arbitrary static directory. Use `pghd-ready ui --port 8765` if that port is
already occupied. Stop it with Ctrl+C in the terminal.

The `ui` extra installs Streamlit and the optional Excel reader. The installed wheel contains
the app, starter registries and fictional example, so the screen also works outside a checkout.

## Try the fictional example

Select **Fictional example**, then choose these mappings explicitly:

| Choice | Value |
|---|---|
| Participant ID column | `participant` |
| Timestamp column | `time` |
| Observation value column | `heart_rate` |
| Meaning of this value | `heart_rate` |
| Unit in the source | `/min` |
| Timestamp representation | `ISO8601` |
| Timezone policy | Keep naive timestamps |

Select **Validate and import**. The example produces four observations for two fictional
participants. The values are hand-written example data, not research observations.

## Import your file

1. Upload one CSV or `.xlsx` file. For a workbook, select an exact worksheet name. Set the
   physical header row and, for CSV, the delimiter and encoding.
2. Review the header and structural issues. Data rows are hidden unless you select **Show up
   to five data rows**. Inspection checks at most 100 data rows and 100 columns; displayed
   strings are limited to 200 characters. An unusable, duplicated or truncated header must be
   corrected before this screen can map it.
3. Choose the participant and timestamp columns, then one to eight observation columns. For
   each, select a supported concept, the unit actually used in the source, and a unique stream
   name. The screen displays the resulting unit and conversion multiplier. It does not guess
   meaning or units from column names.
4. Declare the timestamp representation and timezone policy. Native Excel date cells are
   decoded by the Excel reader into ISO text; choose `ISO8601` for these cells. A custom text
   format uses Python/pandas strptime notation, such as `%Y-%m-%d %H:%M:%S`.
5. Review or download the generated configuration, then validate and import. Download the
   result bundle and review its ingestion report and rejection reasons.

The timezone choices are explicit: preserve naive timestamps; convert source timestamps
that already contain offsets to UTC; or assign an IANA timezone to naive timestamps and
convert to UTC. The third choice requires a rationale, saved as assumption `A-UI-TZ-01`.
Ambiguous or nonexistent daylight-saving times follow the existing rejection policy.

Sampling origin remains unknown. The screen does not infer native/interpolated readings,
repair missing values, group events, infer units or add source-specific transforms. The normal
Excel policy still applies: formulas and error cells in retained source rows produce explained
rejections, and merged data/header ranges are unsupported. The screen does not offer column
dropping; use source YAML and the CLI when that control is needed.

Changing the upload, worksheet, header, delimiter or encoding clears mappings and previous
results. Changing any mapping or timestamp policy invalidates the previous result download.
The optional data preview resets when the source selection changes.

## Download and reproduce

The screen provides individual `source.yaml` and `concepts.yaml` downloads. A successful run
also provides `pghd-import.zip`, containing:

- `source.yaml` and the declarative starter `concepts.yaml` registry;
- `registry_provenance.json` with registry snapshot hashes, toolkit version and input hash;
- `results/` with the normal Parquet tables, ingestion report and provenance files;
- `REPRODUCE.txt` with the command needed to repeat the import.

Original uploaded bytes are excluded from the ZIP. The configuration uses the fixed basename
`source.csv` or `source.xlsx`. To reproduce after extraction, put the original file bytes at
`raw/source.csv` or `raw/source.xlsx`, respectively, then run:

```bash
pghd-ready ingest --source source.yaml --concepts concepts.yaml \
  --data-root raw --out rerun --base-dir .
```

Uploaded names cannot choose filesystem paths. Processing uses disposable temporary
directories, cleaned after each operation. Uploaded bytes, previews and result downloads
remain in the local browser/server session memory while the session is active; browser-saved
downloads remain where you saved them. No source or result is sent to an external service by
the screen. Do not host this local interface as a shared service for sensitive datasets.

## Scope and starter registry

This first version is for small files: uploads are limited to 20 MiB, and workbook ZIP entries
to 100 MiB combined uncompressed size. Ingestion reads the complete selected source after
the bounded inspection; it is not a streaming large-dataset interface. Use the CLI for larger
sources, event/attribute mappings, custom concepts, transforms, filters or column dropping.

The packaged starter snapshots copy the repository's `configs/concepts/shared.yaml` (v0.1)
and `configs/conditions/cardiometabolic.yaml` (v0.2) at commit
`2b1bed167b9f37b05c0420ef273b5e7833b1332b`. The screen offers only their numeric observation
concepts. Tests compare the shipped definitions with the repository originals, and the
download includes the actual declarative registry used. Updates to those definitions require
an intentional snapshot update; the app never fetches a remote registry or loads uploaded code.
