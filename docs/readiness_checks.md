# Readiness checks with declared thresholds

`pghd-ready assess` applies a researcher's explicit rules to an existing
`stream_profile.parquet`. It produces a traceable ledger of `PASS`, `WARN`, `FAIL`
and `NOT_ASSESSED` outcomes without changing observations or profiling results.

There are no built-in acceptance thresholds. Passing the configured rules does not
establish that data are suitable for every analysis, validate a predictive model,
or establish clinical fitness. Choose and justify thresholds for the intended
research question before interpreting the results.

## Run

```bash
pghd-ready assess --profile data/processed/example/quality \
  --config configs/readiness/example.yaml \
  --out data/processed/example/readiness_run_1
```

The profile directory must contain `stream_profile.parquet` and
`profile_manifest.json` produced by `pghd-ready profile`. The assessor verifies the
table's checksum against that manifest. Use a fresh output directory: existing
output files are never replaced. All input and output paths must be inside
`--base-dir`, which defaults to the current working directory.

The [example configuration](../configs/readiness/example.yaml) contains fictional
stream names and illustrative thresholds for missing values, duplicate timestamps
and longest gaps. Replace these choices and document their rationale. They are not
recommended defaults or validated eligibility rules.

## Configuration

```yaml
readiness:
  required_streams: [example_signal]
  rules:
    - id: missing_values
      metric: value_missing_fraction
      warn: {op: ">", threshold: 0.05}
      fail: {op: ">", threshold: 0.20}
  note: "Illustrative policy; replace with a justified research-specific rule."
```

Declare a non-empty `required_streams` list and a non-empty list of rules. Each rule
has a unique `id`, a supported `metric`, and a `warn` condition, a `fail` condition,
or both. Each condition has exactly `op` and a finite numeric `threshold`.
Supported operators are `>`, `>=`, `<`, `<=`, `==` and `!=`. Equality behaves as
written; for example `> 0.20` does not match a value of exactly `0.20`.

A rule's fail condition is evaluated before its warn condition. If neither matches,
the result is `PASS`. All rules apply to every required stream. Use separate
configurations if different streams need different policies. Thresholds use the
units in the metric name; no unit conversion or threshold inference is performed.

## Participant and stream scope

Every participant who appears anywhere in the profile is assessed for every
required stream. A missing participant/stream row generates `NOT_ASSESSED` entries
with reason `missing_required_stream`. A required stream that is entirely absent
therefore cannot silently pass.

**The participant universe comes from the profile.** Someone wholly absent from
that profile cannot be detected without an external roster, which this command
does not accept. These checks make no completeness claim about such people.
An empty profile yields explicit `NOT_ASSESSED` placeholders for each required
stream and rule, with a null participant ID.

## Supported metrics

| Metric | Definition or units |
|---|---|
| `n_observations` | Number of ingested observation rows |
| `n_value_missing` | Observation rows whose standardized value is missing |
| `value_missing_fraction` | `n_value_missing / n_observations` |
| `n_timestamp_missing` | Observation rows without a timestamp |
| `timestamp_missing_fraction` | `n_timestamp_missing / n_observations` |
| `n_distinct_timestamps` | Number of distinct non-missing timestamps |
| `n_duplicate_timestamp_rows` | Rows beyond the first at already-seen timestamps |
| `duplicate_timestamp_fraction` | Duplicate rows divided by rows with a timestamp: `n_duplicate_timestamp_rows / (n_observations - n_timestamp_missing)` |
| `n_gaps` | Number of gaps under the original profile's expected interval and gap factor |
| `total_gap_hours` | Sum of those gap intervals, in hours |
| `longest_gap_hours` | Longest such interval, in hours |
| `slot_coverage` | Fraction of expected-interval slots occupied within the observed span |
| `observed_span_hours` | Time between first and last observed timestamps, in hours |
| `value_present_fraction` | Non-missing observation values divided by contributing source-file rows |

The two missingness fractions describe **ingested observations**. They do not count
source records rejected before ingestion or observations that were never recorded.
`value_present_fraction` uses the source-file denominator from profiling; it is
principally meaningful for wide files with one time point per row, and is not a
universal missingness measure. Timestamp coverage and observed span are not wear
time. Existing profile definitions and gap factors remain unchanged; profile
parameters are copied into the readiness manifest.

## Unavailable and inapplicable checks

Known metric names whose columns or values are missing become `NOT_ASSESSED`,
including missing supporting denominators. Unknown metric names in configuration
are errors, so a typo cannot silently disable a check. Invalid, negative or
nonfinite metric values also become `NOT_ASSESSED`; count metrics must be integers.

- Fractions with no observations are unavailable. An explicit `n_observations`
  rule can still assess a count of zero.
- Duplicate checks need at least one non-missing timestamp.
- Gap checks require a positive documented or explicitly configured expected
  interval and at least two distinct timestamps. A profile's zero-gap count from
  a single reading is not treated as evidence of passing a gap check.
- Slot coverage requires that expected interval and at least one distinct timestamp.
- Distinct-timestamp counts cannot exceed the observation rows with a timestamp, and cannot be zero when such rows exist. Gap and slot checks validate these supporting counts before assessing their metric. Gap counts cannot exceed the number of intervals between distinct timestamps.
- Source-file coverage requires a positive source-row denominator.

Every unavailable ledger entry includes a machine-readable reason. No unavailable
value is converted to zero or counted as a pass.

## Overall status and exit codes

Participant/stream and whole-run outcomes use this precedence:
`FAIL` → `NOT_ASSESSED` → `WARN` → `PASS`. A failure therefore remains visible when
other checks could not be assessed; those unavailable counts remain in the summary.

| Exit code | Meaning |
|---|---|
| `0` | Completed with only `PASS` and/or `WARN` outcomes |
| `1` | Configuration, argument, input, checksum or execution error |
| `2` | Completed and at least one fail condition matched |
| `3` | Completed with unavailable checks and no matched fail condition |

Codes 2 and 3 still produce the complete result bundle. Scripts should inspect the
exit code before continuing and can read the JSON summary for status counts.
Warnings deliberately return 0. Argument errors for `assess` return 1, so they
cannot be confused with a completed threshold failure.

## Outputs

| Output | Contents |
|---|---|
| `readiness_ledger.parquet` | Participant, required stream, rule, metric value, configured conditions, status and reason |
| `participant_stream_status.parquet` | Overall status per participant/required-stream pair |
| `readiness_summary.json` | Overall status and aggregate counts by stream and rule |
| `readiness_report.md` | Aggregate report including the exact configured conditions |
| `readiness_manifest.json` | Checksums for profile/config inputs and outputs, code version, configuration hash, profile parameters and exit-code definitions |

Both Parquet files contain participant-level information and must stay local. The
report and summary omit participant identifiers. Configuration notes appear in the
report, so keep participant-level information out of notes. This command does not
filter or modify a downstream analytical dataset automatically.

## Python API

```python
from pghd_ready.core.readiness import assess_profile, load_readiness

spec = load_readiness("configs/readiness/example.yaml")
result = assess_profile(stream_profile, spec)
# result.ledger, result.participant_stream_status, result.summary, result.exit_code
```

`assess_profile` requires unique participant/stream rows. `ReadinessSpec`, `Rule`
and `Threshold` apply the same validation when constructed directly. Use
`assess_profile_run` for the checksummed file workflow.
