# Comparing recorded runs

`compare-runs` shows how recorded inputs, configuration, code and aggregate results
differ between two completed ingestion runs. It reads their ingestion summaries
and manifests, and optionally the aggregate tables of their quality profiles.
It never opens participant-level tables or original source files.

```bash
pghd-ready compare-runs \
  --before data/processed/baseline --after data/processed/revised \
  --out data/processed/comparisons/baseline_to_revised
```

To compare quality metrics as well, supply both profile directories:

```bash
pghd-ready compare-runs \
  --before data/processed/baseline --after data/processed/revised \
  --before-profile data/processed/baseline/quality \
  --after-profile data/processed/revised/quality \
  --out data/processed/comparisons/with_quality
```

Inputs and outputs must be inside `--base-dir` (the current directory by default).
The output directory must be absent or empty. Each ingestion directory needs
`ingest_summary.json` and `_provenance/manifest.json`. Each profile directory needs
`dataset_summary.parquet` and `profile_manifest.json`. Summary/table checksums must
match their manifests, and each profile must link to the corresponding ingestion
manifest. Recorded profile input hashes for observations, streams, file statistics
and the transformation log must also match that ingestion manifest's outputs. These
checks use recorded paths and hashes without opening participant tables and still
work when run directories have moved. An incomplete or modified run fails explicitly.

## What is compared

- Recorded input paths and SHA-256 hashes: additions, removals and changed files.
  Repeated entries for the same path/hash are deduplicated; conflicting hashes fail.
- Named configuration hashes, toolkit version and recorded code commit.
- Source name/version and temporal policy. Different source names are reported;
  comparing different cohorts is allowed but does not make their counts comparable.
- Aggregate row/participant counts, rejected reasons, observation streams, event
  types/subtypes, attribute concepts, quality flags, column resolution and sampling
  origin counts, where present in the ingestion summary.
- With profiles: the exported aggregate counts, observed-span/interval/coverage/gap
  metrics and sampling-origin counts for each stream, plus profile parameters and
  the profiling stage's recorded code commit and toolkit version.

Changes are keyed by named metrics, not row order. Added/removed metrics are distinct
from zero. Missing profile values stay missing. Numeric deltas are **after minus
before** and are only calculated when both values exist and are numeric. Generated
timestamps, output locations and participant-level records are not compared.

Matching aggregates do not prove that individual records are identical. Input
hashes are compared as recorded, without re-reading original source files. The
tool does not infer why a change happened, measure statistical significance, or
assess research suitability. Different profile parameters may explain metric
changes; they are reported alongside the metrics rather than automatically adjusted.

## Outputs

- `comparison.json`: complete difference ledger and counts. **Keep this local:**
  input filenames may contain participant identifiers, even though data rows are
  not included.
- `comparison_report.md`: aggregate difference table, limited to 200 entries,
  with input-file changes summarized by count. Source filenames are omitted.
- `comparison_manifest.json`: hashes of every artifact read/written, code version,
  run locations and comparison settings.

Exit code is 0 after a successful comparison, even when values differ, 1 on a
run/file validation error, and 2 on invalid command arguments. Add `--fail-on-change` to return 3 when differences are found, for scripted
regression checks. Differences are findings, not automatic evidence of a problem.

## Python API

```python
from pghd_ready.core.run_comparison import compare_runs, compare_run_outputs

result = compare_runs("data/processed/baseline", "data/processed/revised")
print(result.summary["n_changes"])
# result.changes contains named before/after values and numeric deltas.
```

`compare_run_outputs(before, after, out_dir, base_dir, before_profile=...,
after_profile=...)` writes the three outputs. The read-only `compare_runs` function
requires neither an output directory nor a common path root.
