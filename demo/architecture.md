# PGHD-Ready architecture

This page shows how the toolkit is actually built today. The [implemented-vs-planned table](#what-is-and-is-not-implemented) at the end says what the diagrams do *not* show. For the worked example, see [the demo README](README.md).

## End-to-end workflow

Colours mark the three layers:
- **blue:** reusable toolkit code and shared configuration;
- **green:** cardiometabolic rules and concepts;
- **orange:** configuration and code specific to CGMacros or to the breakfast task;
- **grey:** files and outputs.

```mermaid
flowchart TB
    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef cond fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef study fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef data fill:#f1f5f9,stroke:#64748b,color:#0f172a

    subgraph IN["Heterogeneous PGHD inputs"]
        RAW["Delimited-text source files<br/>(CGMacros: 45 per-participant CSVs + bio.csv)"]:::data
        SRC["Source configuration<br/>configs/sources/cgmacros.yaml"]:::study
        CON["Concept registries<br/>configs/concepts/shared.yaml<br/>configs/conditions/cardiometabolic.yaml"]:::cond
    end

    subgraph INTEG["Integration (pghd-ready ingest)"]
        ING["core.ingest · core.transforms · core.units<br/>core.concepts · core.annotations · core.sampling"]:::core
        PROV["core.provenance<br/>manifest, file hashes, transform log"]:::core
    end

    REP[("Common representation<br/>observations · events · participant_attributes · streams<br/>+ rejected records, flags, raw values, source row references")]:::data

    subgraph QUAL["Standalone quality assessment"]
        CONS["core.consistency<br/>definition-based rules with approval gates"]:::core
        RULE["Rule + verified reference<br/>configs/quality/rules/cardiometabolic.yaml<br/>configs/quality/references.yaml"]:::cond
        APP["Per-dataset application + run authorisation<br/>configs/quality/applications/cgmacros.yaml"]:::study
        PROF["core.profiling (pghd-ready profile)<br/>completeness, coverage, intervals, gaps, sampling origin"]:::core
        AGREE["core.agreement (pghd-ready agree)<br/>descriptive paired differences between streams"]:::core
    end

    subgraph PREP["Task-specific analytical preparation"]
        GROUP["core.event_groups (pghd-ready group-events)<br/>gap policies, membership, attribute totals"]:::core
        ALIGN["core.alignment · core.eligibility<br/>event windows, neighbouring events,<br/>attribute joins, eligibility ledger and funnel<br/>(pghd-ready prepare)"]:::core
        TASK["Breakfast glucose-response task<br/>configs/tasks/postprandial_breakfast.yaml<br/>conditions/cardiometabolic/tasks/postprandial.py"]:::study
    end

    AT[("Analysis table per device<br/>signed iAUC + predictors")]:::data

    subgraph PRED["Predictive research demonstration (python -m)"]
        EXP["Reference experiment<br/>configs/experiments/breakfast_iauc.yaml<br/>conditions/cardiometabolic/experiments/breakfast_iauc.py"]:::study
        REF["Refinement experiment<br/>configs/experiments/breakfast_iauc_refinement.yaml<br/>…/experiments/breakfast_iauc_refinement.py"]:::study
    end

    OUT[("Research outputs<br/>aggregate reports, metrics, model metadata, manifests<br/>(participant-level files stay local)")]:::data

    RAW --> ING
    SRC --> ING
    CON --> ING
    ING --> REP
    ING --> PROV
    REP --> CONS
    RULE --> CONS
    APP --> CONS
    REP --> PROF
    REP --> AGREE
    REP --> GROUP
    REP --> ALIGN
    TASK --> ALIGN
    ALIGN --> AT
    AT --> EXP
    EXP --> REF
    REP -. "fasting glucose (refinement only)" .-> REF
    CONS --> OUT
    PROF --> OUT
    AGREE --> OUT
    GROUP --> OUT
    AT --> OUT
    EXP --> OUT
    REF --> OUT
```

Reading the diagram:
- **Integration is configuration-first.** CGMacros is ingested through YAML alone, with no CGMacros-specific Python code. The engine's built-in declarative transforms cover column mapping, units, documented limits and error codes. A transform registry exists for sources that need custom code.
- **Quality assessment is standalone.** It needs no task, model or labels, and it does not change the data. Stream agreement is descriptive only.
- **Research logic sits at the edges.**
  - Event grouping and the core alignment/eligibility modules know nothing about glucose or meals; research-specific definitions stay in configuration and condition modules.
  - The prediction experiments are single-purpose modules, not a model framework.
  - A test (`tests/test_core_independence.py`) fails if dataset or condition terms appear in `core/`.

## Layers in the package

```mermaid
flowchart LR
    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef cond fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef study fill:#ffedd5,stroke:#c2410c,color:#0f172a

    subgraph G["Reusable toolkit · src/pghd_ready/core + cli.py"]
        direction TB
        g1["ingest, config, transforms, units, concepts"]:::core
        g2["schemas, annotations, sampling, provenance, io, report"]:::core
        g3["consistency, profiling, agreement"]:::core
        g4["event_groups, alignment, eligibility"]:::core
    end
    subgraph C["Cardiometabolic · src/pghd_ready/conditions/cardiometabolic + configs"]
        direction TB
        c1["meal event schema"]:::cond
        c2["cardiometabolic concepts and units"]:::cond
        c3["non-HDL derivation rule (NCEP ATP III)"]:::cond
    end
    subgraph S["CGMacros study and breakfast task"]
        direction TB
        s1["CGMacros source mapping and quality application"]:::study
        s2["postprandial breakfast task"]:::study
        s3["breakfast iAUC experiments"]:::study
    end
    S --> C --> G
    S --> G
```

Arrows point from what *uses* to what is *used*. Study and condition code depends on the core, and the core depends on neither.

## Provenance and lineage

Each stage writes a manifest recording the SHA-256 hashes of its inputs and outputs, its configuration hash and the code commit. Task preparation records the hashes of the ingestion files it read. The prediction experiments go further and refuse to run if their inputs do not match the hashes recorded by the earlier stage.

```mermaid
flowchart LR
    classDef data fill:#f1f5f9,stroke:#64748b,color:#0f172a
    R["Raw source files"]:::data -->|hashed in| ING["Ingestion manifest<br/>_provenance/manifest.json"]:::data
    ING -->|hash recorded in| TASK["Task manifest<br/>task_manifest.json"]:::data
    TASK -->|analysis-table hash checked by| EXP["Experiment manifest<br/>experiment_manifest.json"]:::data
    EXP -->|predictions hash checked,<br/>model A must reproduce them| RF["Refinement manifest<br/>refinement_manifest.json"]:::data
    ING -->|participant-attributes hash checked by| RF
```

The quality profile has its own manifest (`profile_manifest.json`) that hashes the ingestion outputs it read. The consistency check writes no files; it runs in memory and is gated by content hashes of the approved rule and of the dataset application.

## What is and is not implemented

| Area | Implemented | Not implemented (yet) |
|---|---|---|
| Inputs | Delimited text (CSV) via YAML configuration; file exclusion, headerless columns, multiple timestamp formats; a transform registry for custom code | JSON, FHIR, Open mHealth, free text |
| Representation | Observations, events, participant attributes and streams; three-state sampling origin; flags and annotations | Medication and patient-reported representations |
| Consistency checks | One rule type (linear derivation); one rule (non-HDL); review-mode run | File writers, a CLI, plausibility rules |
| Data-quality profiling | Descriptive profiling per participant, stream and day; descriptive stream agreement | Inferential agreement analysis, event and attribute profiling, figures |
| Task preparation | Configurable event grouping; generic windows and eligibility; one task (breakfast iAUC) | Lunch and dinner, use of the quality profile in eligibility |
| Prediction | Two bounded experiments on one dataset | A general modelling framework, external validation |
| Sources tested | CGMacros; BIG IDEAs Lab (integration and profiling); one fictional synthetic dataset | Additional public datasets |
