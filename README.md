# PGHD-Ready

**An open-source research toolkit for integrating patient-generated health data, assessing its quality, and working towards evaluating whether it is fit for predictive research.**

> **Status: Early-stage research software.** PGHD-Ready is not a clinical product and has not been clinically validated. It has been tested on two public research datasets. Feedback and contributions are welcome.

**New here?** Start with the [end-to-end demonstration](demo/README.md), explore the [architecture](demo/architecture.md), or browse the [documentation index](docs/README.md).

## The problem

Patient-generated health data (PGHD) are health-related data that people record or collect themselves, from sources such as wearables and connected sensors, health and medication-tracking apps, meal and activity logs, patient-reported symptoms and outcomes, questionnaires and free-text journals.

These sources offer valuable opportunities for research, but working with them presents recurring challenges:

- **Fragmented data:** Different formats, units, timestamps, time zones and sampling frequencies.
- **Incomplete documentation:** Unclear measurement semantics, undocumented transformations and inconsistent metadata.
- **Uncertain quality:** Data that can be successfully ingested may still be unsuitable for a particular research question.
- **Limited traceability:** Transformations, exclusions and assumptions are often difficult to reconstruct.

PGHD-Ready explores how to make these processes explicit, reviewable and reproducible, from raw data ingestion through task-specific analytical preparation.

## How it fits together

![PGHD-Ready components. Data sources, one configuration file each: CGMacros (built), BIG IDEAs Lab (tested), your dataset (planned). Shared core: integrate, check, profile, prepare, predict, with provenance. Condition modules: cardiometabolic (built), behavioural health (planned), medication adherence (planned).](assets/components.svg)

See the [architecture page](demo/architecture.md) for the detailed view.

## Who it is for

- Researchers and data analysts working with CGM, wearable and other patient-generated health data.
- Analytics and data engineers building reproducible health-data workflows.
- Anyone working with fragmented datasets who wants better visibility into data quality, provenance and analytical suitability.

## What it does

| Capability | Current implementation |
|---|---|
| **Data integration** | Configuration-driven CSV and XLSX worksheet ingestion into a common representation of observations, events, participant attributes and data streams. Supports file exclusion, headerless columns and multiple timestamp formats. Preserves source context, rejected records and assumptions. |
| **Data-quality assessment** | Participant-, stream- and day-level profiling of completeness, timestamp coverage, sampling intervals and gaps. |
| **Consistency checks** | Checks reported values against published definitions. Currently one check: non-HDL cholesterol (Python API). |
| **Analytical preparation** | [Configurable event grouping](docs/event_grouping.md) with membership lineage and attribute coverage; event-based temporal alignment, eligibility assessment and preparation of a breakfast glucose-response research task. |
| **Stream comparison** | Descriptive [agreement between observation streams](docs/stream_agreement.md) that share a concept and unit, with exclusion accounting and sampling-origin policy. |
| **Predictive evaluation** | A bounded modelling experiment using participant-level validation to evaluate prediction of breakfast glucose-response measures. |
| **Provenance and reproducibility** | Run manifests, input/output checksums, configuration tracking and code-version metadata. |

The toolkit is configuration-driven, with shared processing components and condition-specific research definitions. Commands, definitions and caveats are in the [methods notes](docs/methods.md). A full list of guides and reports is in the [documentation index](docs/README.md).

[Readiness checks](docs/readiness_checks.md) apply explicitly configured thresholds to quality profiles and distinguish passing checks, warnings, failures and unavailable assessments.

## Tested on

| Dataset | Work performed |
|---|---|
| Fictional wearable dataset | Integration and automated testing |
| [CGMacros v1.0.0](https://doi.org/10.13026/3z8q-x658) | Full workflow, including integration, profiling, analytical preparation and predictive evaluation |
| [BIG IDEAs Lab Glycemic Variability and Wearable Device Data v1.1.3](https://doi.org/10.13026/aw6y-fc44) | Integration and data-quality profiling |

Testing on two independently structured research datasets has provided an initial assessment of source-level portability. The second dataset was integrated and profiled through a new configuration file, with no source-specific Python code. The test also exposed a bug in the completeness metric, now fixed.

**Example result:** on CGMacros, linear regression reduced participant-level error by about a quarter to a third compared with predicting the average (internal validation only).

**Important research caveat:** The predictive experiment uses CGMacros-derived breakfast glucose-response measures. The dataset contains CGM readings interpolated by the original authors to one-minute intervals. Results are based on a small cohort, internal validation and a derived analytical outcome. They are not clinical findings and have not been externally validated.

See the [modelling report](docs/modelling_report.md) and [portability report](docs/portability_report.md) for methodology, results and limitations.

## Comparing observation streams

The [`agree` command](docs/stream_agreement.md) pairs two streams measuring the same concept in the same unit, using exact timestamps or a declared nearest-match tolerance. It records exclusions, sampling-origin policy and pair lineage, and reports descriptive differences. These summaries do not establish clinical interchangeability or external validity.

## Current scope and limitations

PGHD-Ready is an evolving research toolkit, not a general-purpose healthcare data platform.

Current limitations include:

- CSV and explicitly selected XLSX worksheets; see [Excel ingestion](docs/excel_ingestion.md) for installation and handling policies.
- Limited consistency rules.
- One implemented analytical task: breakfast glucose response.
- One predictive modelling experiment, with a follow-up refinement.
- No external validation of predictive models.
- No implemented medication or patient-reported data representations.

## Future directions

These are planned areas of exploration, not current capabilities:

- **Standards:** apply [Open mHealth](https://www.openmhealth.org/) principles, draw on [OHDSI](https://www.ohdsi.org/) data-quality checks, and assess mapping to the OMOP Common Data Model.
- **Broader data:** behavioural health (including free text), medication adherence and patient-reported measures.
- **Further work:** additional data formats and more analytical tasks.

## Getting started

Requires Python 3.11 or later.

```bash
git clone https://github.com/lkaleis/pghd-research-toolkit.git
cd pghd-research-toolkit

python -m venv .venv
.venv/bin/pip install -r requirements.txt -e ".[dev,experiment]"

env -u PYTHONPATH .venv/bin/python -m pytest
```

To try ingestion without downloading anything, run the [fictional-data example](demo/README.md#7-reproduce-the-example). The full worked example uses CGMacros.

Before mapping a new CSV or Excel workbook, [inspect its sheets, headers and a bounded preview](docs/source_inspection.md) locally with `pghd-ready inspect`.

For a guided import of numeric observations, [start the optional local import screen](docs/local_import_ui.md) with `pghd-ready ui`.

Real research datasets must be downloaded separately and used in accordance with their respective licences. Raw and participant-level data are not distributed in this repository.

## Design principles

- Preserve source context and measurement semantics.
- Record transformations, exclusions and assumptions.
- Do not silently interpolate, impute or correct undocumented data.
- Distinguish data availability and quality from suitability for a specific research task.
- Make analytical decisions and outputs traceable and reproducible.

## Feedback and contributing

To audit a dataset or configuration update, [compare two ingestion runs](docs/run_comparison.md) using their recorded input hashes, configurations and aggregate results.

This project is actively evolving, and feedback from practitioners and researchers is particularly valuable.

I'd welcome input on:

- Data formats and source-specific challenges the toolkit should support.
- Quality checks that are important in real-world PGHD research.
- Approaches to assessing analytical suitability before modelling.
- Existing tools or approaches that address parts of this problem.
- Opportunities to test the toolkit against additional public datasets.

Please open a [GitHub issue](https://github.com/lkaleis/pghd-research-toolkit/issues) to share feedback or discuss contributions.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, synthetic test commands and pull-request guidance.

**Please never include participant-level or other personal health data in issues, pull requests, tests or examples.**

## Licence and data

The PGHD-Ready software is licensed under the [Apache License 2.0](LICENSE).

Third-party datasets retain their own licences and attribution requirements. No third-party research datasets are distributed in this repository.

- **CGMacros:** CC BY-NC-SA 4.0.
- **BIG IDEAs Lab:** Open Data Commons Attribution License v1.0.

The fictional demonstration dataset was created for this repository and is covered by the software licence.
