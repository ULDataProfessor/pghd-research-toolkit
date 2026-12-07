# Grouping events by a declared gap

`group-events` derives events from the `events.parquet` table of a completed ingestion
run. It groups one configured event type separately for each participant and keeps
an explicit membership table linking every group back to its source events. Source
events are unchanged. Other event types are ignored.

This is a preparation tool, not a validated definition of a real-world episode.
Choose the gap, summed attributes and optional clock labels for the research
question and document their justification. The included
[configuration](../configs/grouping/example.yaml) uses fictional event names and
illustrative settings; it does not claim suitability for any dataset.

## Run

```bash
pghd-ready group-events --config configs/grouping/example.yaml \
  --m1 data/processed/example --out data/processed/example/grouping_run_1
```

The ingestion run must contain `events.parquet` and `_provenance/manifest.json`.
Use a fresh output directory for each run: existing output files are never replaced.
All input and output paths must be inside the manifest base directory (the current
working directory by default; set `--base-dir` to change it).

The example expects events named `logged_item` with a numeric `duration_s` attribute.
Change these names to match the input. The command returns exit code 1 and reports
the error if configuration, lineage or timestamp inputs are invalid. No matching
events is a valid empty result.

## Policy and boundary rules

- Events are sorted by participant, start time and event ID. Equal starts use event
  ID order, so input row order does not affect group identity or membership.
- A new group starts when the gap from the **previous event's start** is greater
  than `gap_s`. A gap equal to the threshold stays in the group. Chained groups can
  span longer than the threshold; the rule does not measure from the first start.
- The gap must be finite and positive. Source event IDs must be unique and each
  participant must refer to one source dataset.
- The group's start is the first member's start. Its end is the latest non-null
  member end, or null if none is supplied. Ends do not affect membership.
- Clock labels use the group's first start and the timestamp's own clock. No
  timezone conversion, midnight split or date reinterpretation occurs. Labels use
  inclusive starts and exclusive ends, may cross midnight, and must not overlap.
  Quote times as `"HH:MM"`; `"24:00"` is allowed only as an end. Outside configured
  windows, `unlabelled_subtype` applies (null by default).
- Only `sum_attributes` are summed. Event identity, timestamps and provenance
  columns cannot be summed, and duplicate attribute names are rejected. Other
  source attributes become null in the derived event; consult the member events
  for the original values.

## Missing values and quality

A total is computed only when **every member** supplies a finite numeric value.
Missing values, unparseable values, booleans and infinities make the group's total
null. Numeric text is accepted; no unit conversion is performed. Confirm that the
configured attribute has consistent units before grouping. Totals that overflow
fail the run rather than produce infinity.

Each attribute has member, valid, missing and invalid counts, a valid/member
coverage fraction, and a `total_computed` indicator. These are retained both in
`attribute_coverage.parquet` and the group's JSON `raw_attributes` metadata. Source
quality flags are preserved as a sorted union; flagged finite values remain in the
sum. No undocumented values are corrected and no partial sum is presented as a
complete total.

## Outputs and provenance

| Output | Contents |
|---|---|
| `grouped_events.parquet` | Derived events, totals, union of source flags and grouping/coverage metadata |
| `membership.parquet` | Group and source event IDs, participant, zero-based position, gap from preceding start, source file, optional sheet/table selection, and physical source row |
| `attribute_coverage.parquet` | One row per group and configured attribute, with counts and coverage |
| `group_summary.json` | Aggregate event/group counts, labels and attribute completeness |
| `group_report.md` | Human-readable aggregate policy and completeness report |
| `group_manifest.json` | Input/output checksums, configuration hash, code version, parameters and inherited source annotations |

A group ID is `output_event_type:first_member_event_id`. The group event's source
file/row and any `source_sheet`/`source_table` fields identify its first member; the membership table preserves each member's own sheet and table selection. Events on different sheets can therefore share a workbook path and row number without losing their lineage. The membership table is the complete lineage.
Group IDs identify anchors within a run, so use the manifest's configuration hash
to distinguish different policies. Generated IDs that collide with source event
IDs are rejected.

The three Parquet tables contain participant-level information and must stay local.
The report and summary contain aggregate counts. Configuration notes appear in the
report, so do not put participant data in notes. The derived table does not replace
the ingestion `events.parquet` or automatically alter a downstream task.

## Python API

```python
from pghd_ready.core.event_groups import group_events, load_grouping

spec = load_grouping("configs/grouping/example.yaml")
result = group_events(events, spec)
# result.events, result.membership, result.attribute_coverage, result.summary
```

Inputs use the common event representation: non-null participant/source/event
identities, datetime start times under one timezone policy, source file/row lineage,
quality-flag lists, and the configured attribute columns. The same configuration
validation applies when constructing `GroupingSpec` directly. `source_sheet` and `source_table` are optional: legacy inputs remain valid and their membership lineage is null for these fields. Neither field can be included in `sum_attributes`. This preservation works on ingested tables and requires no Excel dependency.
