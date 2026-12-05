# Documentation

Guides, methods notes and research reports for [PGHD-Ready](../README.md). All material describes early-stage research software; nothing here is clinically validated. Participant-level outputs stay local and must never be committed.

## Start here

| Document | What it covers |
|---|---|
| [Project overview](../README.md) | Problem, capabilities, tested datasets, getting started |
| [End-to-end demonstration](../demo/README.md) | Worked tour and reproduce commands |
| [Architecture](../demo/architecture.md) | Layers, lineage and implemented-vs-planned scope |
| [Methods notes](methods.md) | Commands, definitions and caveats for ingest, profile, prepare and related options |
| [Contributing](../CONTRIBUTING.md) | Local setup, synthetic tests and pull-request guidance |

## Features

| Feature | Document | Companion change |
|---|---|---|
| Exclude matched source files | [Methods · Integration](methods.md#integration) | Allow a source table to exclude matched files |
| Headerless delimited files | [Methods · Integration](methods.md#integration) | Read delimited files that have no header row |
| Multiple timestamp formats | [Methods · Integration](methods.md#integration) | Accept more than one timestamp format in a table |
| Event grouping by declared gap | [Event grouping](event_grouping.md) | Group events using explicit gap policies and traceable attribute totals |
| Descriptive stream agreement | [Stream agreement](stream_agreement.md) | Add descriptive agreement between observation streams |
| Synthetic CI and contribution notes | [Contributing](../CONTRIBUTING.md) | Run synthetic tests in CI and document contributions |

## Research reports

| Report | What it covers |
|---|---|
| [Portability report](portability_report.md) | Second-dataset test on BIG IDEAs Lab data: configuration-only integration, source defects and toolkit gaps |
| [Modelling report](modelling_report.md) | Breakfast glucose-response prediction experiment: methods, results and limitations |

## Design notes that apply everywhere

- Preserve source context; record transformations, exclusions and assumptions.
- Do not silently interpolate, impute or correct undocumented values.
- Aggregate figures only in shared documents; keep participant-level tables local.
- Configuration examples use fictional names and illustrative settings unless a report says otherwise.
