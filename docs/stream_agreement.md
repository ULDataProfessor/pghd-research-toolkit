# Descriptive stream agreement

Compare two observation streams from one completed ingestion run. Both must represent one matching concept in one common, nonempty unit. The command uses standardised values from `observations.parquet`; it performs no unit conversion, resampling or imputation.

```bash
pghd-ready agree --config configs/agreement/example.yaml \
  --m1 data/processed/wearable_demo \
  --out data/processed/wearable_demo/agreement
```

Run the [fictional wearable example](../demo/README.md#7-reproduce-the-example) first. The [example configuration](../configs/agreement/example.yaml) compares its two patch streams. Use an absent or empty output directory; existing files are never overwritten. Inputs and outputs must be under `--base-dir` (the current directory by default).

## Configuration

```yaml
agreement:
  left_stream: patch_a
  right_stream: patch_b
  concept: glucose_interstitial
  pairing: nearest
  tolerance_s: 30
  inclusion_policy: native_only
```

`left_stream` and `right_stream` must differ. `concept` is optional: when omitted, all rows in the selected streams must share exactly one concept. When provided, other concepts are excluded and counted. All selected rows must use one identical, nonempty unit string. Missing or incompatible units fail rather than being guessed or converted.

`pairing` defaults to `exact_timestamp`; this requires identical participant and timestamp and a zero tolerance. `nearest` requires a finite, nonnegative `tolerance_s` and includes the boundary. Each left row, in timestamp order within its participant, takes the closest still-unused right row. An earlier right timestamp wins a distance tie. No right row is reused and participants are never crossed. This greedy rule is deterministic but need not maximize the number of pairs or minimize their total distance. Swapping the streams can change the pairs.

`inclusion_policy` is required and uses the ingestion table's three-state `is_interpolated` field:

| Policy | Native (`False`) | Unknown (`null`) | Interpolated (`True`) |
|---|---|---|---|
| `native_only` | Include | Exclude | Exclude |
| `native_and_unknown` | Include | Include | Exclude |
| `all` | Include | Include | Include |

An origin flag describes its recorded classification, not independent verification. The source ingestion manifest and transformation log retain how the classification was obtained. Comparing separate runs under different policies can help assess sensitivity to interpolation.

## Exclusions and interpretation

The summary accounts for each stream's input rows using sequential, disjoint exclusions: other concept, missing timestamp, duplicate timestamp, invalid value, and sampling policy. Every row at a repeated participant/timestamp key is excluded before value and origin filtering. Repeated values are never averaged or chosen arbitrarily. Missing, nonnumeric, boolean and nonfinite values are excluded and counted. Numeric text is not parsed by this command. Remaining eligible rows are counted as matched or unmatched.

Quality flags are preserved in the pair table but do not automatically exclude observations. Choose upstream preparation and the sampling policy to suit the research question. Timestamp strings are not parsed; inputs must already have a common datetime type and timezone policy.

Differences are **left minus right**. The report includes the pooled mean difference, sample standard deviation (`ddof=1`), and descriptive limits `mean ± 1.96 × SD`. Zero pairs produce null summaries; one pair produces a mean difference with null SD and limits.

These statistics pool repeated observations and weight participants by their number of pairs. They are descriptive summaries of the observed differences, not confidence intervals, an adjustment for within-participant dependence, or evidence of clinical interchangeability or future agreement. No independence or normality assessment is performed. This command does not provide inferential agreement analysis.

## Outputs and Python API

- `pairs.parquet`: matched participant-level values, timestamps, origin flags, available original source lineage (including optional `source_sheet_left/right` and `source_table_left/right`), raw values and quality flags. `observation_row_left/right` are 1-based positions in the input `observations.parquet`, independent of a DataFrame's index. `time_difference_s_right_minus_left` records the signed temporal separation in seconds. Keep this file local.
- `agreement_summary.json`: aggregate metrics, policy, concept/unit, origin counts and complete inclusion/exclusion accounting.
- `agreement_report.md`: aggregate counts, descriptive findings, interpretation limits and provenance hashes.
- `agreement_manifest.json`: input/config/output hashes, code version, policies and matched row count. Inputs include the source observations, ingestion manifest and agreement YAML.

```python
from pghd_ready.core.agreement import AgreementSpec, agree, agree_m1_run

spec = AgreementSpec(
    left_stream="patch_a", right_stream="patch_b", concept="glucose_interstitial",
    pairing="exact_timestamp", tolerance_s=0, inclusion_policy="native_only",
)
result = agree(observations, spec)
print(result.summary["n_pairs"])
```

The direct API requires participant, stream, concept, unit, timestamp, numeric value and sampling-origin columns. Original lineage fields are preserved when present; absent optional lineage fields remain null. A workbook path and row number may occur on both sides, so worksheet and table-selection fields are retained separately for each matched observation. Legacy inputs need neither field, and this preservation requires no Excel dependency. It validates the same policies as YAML configuration. `agree_m1_run(config_path, m1_dir, out_dir, base_dir)` writes all four artifacts.
