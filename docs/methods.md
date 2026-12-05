# Methods notes

Commands, definitions and caveats behind the [project overview](../README.md). All limitations apply to early-stage research software; nothing here is clinically validated.

## Data domains

Data streams can carry optional domain tags. The tags describe data; they are not separate modules. Only physiological and behavioural data have been ingested so far.

| Domain | Examples |
|---|---|
| **Physiological** | Continuous and intermittent glucose, heart rate, blood pressure, weight and body composition, device biomarkers |
| **Behavioural** | Meals and nutrition, physical activity, sleep |
| **Medication-related** | Prescribed regimens, patient-reported medication-taking, missed or delayed doses, reasons for non-adherence |
| **Patient-reported** | Symptoms, side effects, patient-reported outcomes, questionnaires, free-text journals |

## Integration

```bash
.venv/bin/pghd-ready ingest \
  --source    data/synthetic/wearable_demo/config/source.yaml \
  --concepts  configs/concepts/shared.yaml configs/conditions/cardiometabolic.yaml \
  --data-root data/synthetic/wearable_demo/raw \
  --out       data/processed/wearable_demo
```

The run writes standardised Parquet tables, audit files and `ingestion_report.md`, which explains in plain language what was read, mapped, transformed, flagged or rejected. A successful run does not mean the data are fit for any particular analysis.

### Source-table options

These options are declared in the source configuration. Rejected rows and assumptions stay in the audit trail; nothing is guessed or silently corrected.

**Metadata above the header.** Files with lines above the header (for example LibreView exports) are read with `read: {header_row: N}` (1-based physical line of the header). Lines above it are skipped without being parsed and are counted in the ingestion report; source rows and file hashes still refer to the original file. This has been tested on a synthetic LibreView-style file only.

**Headerless files.** When a delimited file has no header row, declare the column names:

```yaml
read:
  columns: ["Device Timestamp", "Record Type", "Historic Glucose mmol/L"]
  header_row: 1   # first data line (1-based); can skip a preamble
```

Names are normalised; duplicates after normalisation are rejected. `source_row` remains the physical line in the original file. Declared columns are logged only when used. A truncated file that is missing fields still cannot invent those columns; exclude the file if the layout is unknown.

**Excluding matched files.** A table may keep a broad glob and drop known-bad paths:

```yaml
files:
  glob: "**/Food_Log_*.csv"
  exclude: ["003/Food_Log_003.csv"]
```

`exclude` is a list of non-empty strings (not a single string). Patterns are case-sensitive `fnmatch` rules; a pattern without `/` also matches the basename. Exclusion applies to both `glob` and `path` resolution. If every match is excluded, ingest fails rather than writing an empty table. Excluded paths are named on the read step as `excluded_files` only when exclusion is configured.

**Multiple timestamp formats.** A timestamp spec may list ordered alternatives instead of a single `format`:

```yaml
timestamp:
  column: datetime
  formats: ["%Y-%m-%d %H:%M:%S", "%m/%d/%y %H:%M"]
```

Give exactly one of `format` or `formats`. The first format that parses the whole value wins; remaining formats are tried only for still-unparsed values. None match → `unparseable_timestamp` rejection (kept). Mixing offset and naive values in one table still errors. Ambiguous calendar text is not reinterpreted unless an alternative format is declared. One format is logged as `format`; several as `formats` joined with `|`.

## Data-quality profiling

`pghd-ready profile` describes a finished ingestion run. It never modifies, interpolates, resamples or imputes data, and it sets no thresholds.

```bash
.venv/bin/pghd-ready profile --m1 data/processed/cgmacros --out data/processed/cgmacros/quality
# optional, for a stream with no documented interval:  --expected-interval fitbit_hr=60   (and --gap-factor, default 1.5)
```

**Outputs:** an aggregate `profile_report.md`, a `profile_manifest.json` (input and output checksums, code commit, parameters), and participant-level tables that must stay local. Metric definitions are in `src/pghd_ready/core/profiling.py`.

**Key limitations:**
- **Observed span is not wear time.** It is the interval between the first and last timestamp. It does not show the device was worn.
- **Gaps are assessed only where the expected interval is documented** (in the source config or via `--expected-interval`). It is never inferred from the data. For CGMacros only Libre (900 s) and Dexcom (300 s) qualify, so Fitbit gaps are reported as "not assessed".
- **CGMacros CGM values were interpolated by the dataset authors to 1-minute rows.** Use slot coverage at the documented interval, not counts of 1-minute rows.
- **Dates are shifted** in CGMacros, so calendar days are not real dates.

The `--m1` option used by several commands is the output directory of an ingestion run.

## Event grouping

`pghd-ready group-events` derives grouped events from one configured event type in a finished ingestion run. It keeps a membership table and attribute-coverage counts; source events are unchanged. This is a preparation tool with explicit gap and labelling policies, not a validated definition of a real-world episode. Commands, boundary rules and outputs are in the [event-grouping notes](event_grouping.md). The [example configuration](../configs/grouping/example.yaml) uses fictional event names.

## Descriptive stream agreement

`pghd-ready agree` pairs two observation streams that share one concept and one unit, using exact timestamps or a declared nearest-match tolerance. It records exclusions, sampling-origin policy and pair lineage, and reports descriptive differences only. It does not establish clinical interchangeability. Commands, policies and outputs are in the [stream-agreement notes](stream_agreement.md). The [example configuration](../configs/agreement/example.yaml) compares the fictional wearable demo's two patch streams.

## Task preparation: breakfast glucose response

`pghd-ready prepare` runs a task definition on a finished ingestion run. It writes a per-candidate eligibility ledger, window readings and an analysis table (all participant-level, kept local), plus an aggregate `task_report.md` and manifest. No model is fitted and nothing is resampled or imputed.

```bash
.venv/bin/pghd-ready prepare --task configs/tasks/postprandial_breakfast.yaml \
  --m1 data/processed/cgmacros --out data/processed/cgmacros/tasks/postprandial_breakfast
```

Generic mechanics are in `core/alignment.py` and `core/eligibility.py`. The task-specific definitions (outcome, baseline, meal separation, predictors, calculability rules) are in the task config and `conditions/cardiometabolic/tasks/postprandial.py`.

**Meal anchor (`outcome.anchor`).** The default, `exact`, takes the baseline and outcome windows relative to the recorded meal time, so a reading must exist exactly at the meal time and 120 min later. That works on CGMacros's 1-minute interpolated readings but almost never on native CGM data. `nearest_reading` follows published practice: "Data were aligned to the nearest 15-minute (Abbott) or 5-minute (Dexcom) CGM reading for calculation of post-meal responses" (medRxiv preprint, doi:[10.1101/2023.06.14.23291406](https://doi.org/10.1101/2023.06.14.23291406), of Hengist A, Ong JA, McNeel K, Guo J, Hall KD. Imprecision nutrition? Intraindividual variability of glucose responses to duplicate presented meals in adults without diabetes. *Am J Clin Nutr.* 2025;121(1):74–82, doi:[10.1016/j.ajcnut.2024.10.007](https://doi.org/10.1016/j.ajcnut.2024.10.007)). Per device, it moves the anchor to the nearest admitted reading within half the documented native interval (from the source configuration's `native_interval_s`; inclusive, earlier reading on a tie). The preprint gives no tolerance or tie rule, so both are operational choices here, not clinically validated. Both windows are then taken relative to that reading, the signed shift is recorded as `anchor_shift_s`, and meals without such a reading are not calculable (`no_reading_near_anchor`). Meal separation still uses the recorded meal time, and the baseline and gap thresholds are unchanged. The shipped task config uses `exact`; `nearest_reading` has been tested on synthetic native-interval data only.

**Key limitations of the breakfast task:**
- **Thresholds are operational, not clinically validated.** They derive from the documented device sampling intervals (for example, a minimum of 1 baseline reading for Libre and 3 for Dexcom).
- **The data were interpolated before release,** so the thresholds cannot detect gaps filled in beforehand, and the iAUC may partly reflect that interpolation.
- **iAUC is signed** (area below baseline is not clamped) and reported per device. Devices are not compared.
- **The outcome is dataset-derived, not a measured physiological response.** Describe it as "calculable iAUC from CGMacros readings".
- **The baseline may contain post-meal information.** Linear interpolation towards the first reading after the meal can leak into the last 15 min (Libre) or 5 min (Dexcom) of the baseline window. Any use of the baseline as a predictor must account for this.
- **Non-calculable breakfasts are not missing at random.** They are excluded for device-specific reasons, so the calculable sets differ by device.

## Prediction experiment

See the [modelling report](modelling_report.md).

## Source caveats (CGMacros)

- **HbA1c units:** the toolkit stores HbA1c in the unit it was measured in (% or mmol/mol) with no conversion, because values in different units must not be pooled without an explicit, reviewed conversion. The CGMacros data dictionary labels HbA1c as mmol/mol, but the dataset paper (Das et al. 2025) reports %, so the label appears to be a documentation error. It is ingested as `%`, unchanged.
- **CGM interpolation:** the authors linearly interpolated Libre (15-min) and Dexcom (5-min) readings to 1-minute intervals before release (Das et al. 2025, *Scientific Data*, doi:10.1038/s41597-025-05851-7). The toolkit ingests values as released and cannot tell original from interpolated values, so 1-minute rows should not be treated as independent sensor measurements.

## Tests and using CGMacros locally

- Synthetic tests always run, using only the fictional dataset and data generated inside the tests.
- **Real-data reconciliation tests** (`tests/test_cgmacros_real.py`, marker `real_data`) run only where CGMacros is available locally, and are otherwise skipped. They compare the ingestion engine with an independent reference profiler, with aggregate-only assertions, and add about 40 seconds. Run only them with `pytest -m real_data`, or exclude them with `pytest -m "not real_data"`.

**The CGMacros dataset is not included and must never be committed.** To use it locally:

1. Download CGMacros v1.0.0 from [PhysioNet](https://doi.org/10.13026/3z8q-x658) (CC BY-NC-SA 4.0) and extract it to `data/raw/cgmacros/` (one `CGMacros-0XX/` folder per participant, plus `bio.csv`).
2. Download the `DataDictionary_*.csv` files from the same page into `data/raw/cgmacros_docs/`.
3. Run the ingestion:
   ```bash
   .venv/bin/pghd-ready ingest --source configs/sources/cgmacros.yaml \
     --concepts configs/concepts/shared.yaml configs/conditions/cardiometabolic.yaml \
     --data-root data/raw/cgmacros --out data/processed/cgmacros
   ```

The [demonstration](../demo/README.md#7-reproduce-the-example) lists the commands for every later step. `data/raw/`, `data/processed/` and `reports/local/` are git-ignored. Participant-level outputs stay local.
