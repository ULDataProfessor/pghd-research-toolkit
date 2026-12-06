"""Small, explicit mapping service shared by the local screen and tests.

Only bundled numeric observation concepts can be mapped. No uploaded configuration,
plugins, schemas, paths or executable expressions are accepted.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, MutableMapping
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from pghd_ready import __version__
from pghd_ready.core.concepts import ConceptError, ConceptKind, ConceptRegistry, ValueType
from pghd_ready.core.config import SourceConfig
from pghd_ready.core.ingest import ingest_and_write
from pghd_ready.core.source_inspection import inspect_source
from pghd_ready.core.units import UNITS

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_WORKBOOK_XML_BYTES = 100 * 1024 * 1024
MAX_OBSERVATIONS = 8
TIMEZONE_MODES = ("Keep naive timestamps", "Source timestamps include UTC offsets", "Assign a timezone to naive timestamps")
_RESOURCE_PACKAGE = "pghd_ready.local_ui.resources"
_SNAPSHOTS = {"shared.yaml": "configs/concepts/shared.yaml",
              "cardiometabolic.yaml": "configs/conditions/cardiometabolic.yaml"}
_SNAPSHOT_COMMIT = "2b1bed167b9f37b05c0420ef273b5e7833b1332b"
_BLOCKING_ISSUES = {"empty_header", "blank_header", "nontext_header", "formula_or_error_header",
                    "header_value_truncated", "duplicate_header", "columns_truncated",
                    "merged_header_cells", "merged_data_cells"}


class MappingError(ValueError):
    """The bounded local-import workflow cannot apply the selected mapping."""


@dataclass(frozen=True)
class UploadedSource:
    filename: str
    format: str
    content: bytes

    def __post_init__(self) -> None:
        if self.format not in ("csv", "xlsx") or self.filename != f"source.{self.format}":
            raise MappingError("Uploaded sources must use the fixed local basename source.csv or source.xlsx.")
        _validate_content(self.format, self.content)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


def uploaded_source(name: str, content: bytes) -> UploadedSource:
    """Discard all uploaded path/name components and use a fixed local basename."""
    suffix = Path(str(name).replace("\\", "/")).suffix.lower()
    if suffix not in (".csv", ".xlsx"):
        raise MappingError("Choose one .csv or .xlsx file.")
    return UploadedSource("source" + suffix, suffix[1:], content)


def _validate_content(format: str, content: bytes) -> None:
    if not isinstance(content, bytes) or not content:
        raise MappingError("The selected file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise MappingError("This local screen accepts files up to 20 MiB. Use the CLI for larger sources.")
    if format == "xlsx":
        try:
            with ZipFile(io.BytesIO(content)) as archive:
                if sum(entry.file_size for entry in archive.infolist()) > MAX_WORKBOOK_XML_BYTES:
                    raise MappingError("The expanded workbook exceeds this screen's 100 MiB limit; use the CLI.")
        except BadZipFile as exc:
            raise MappingError("The selected file is not a readable .xlsx workbook.") from exc


def example_source() -> UploadedSource:
    return uploaded_source("example.csv", files(_RESOURCE_PACKAGE).joinpath("example.csv").read_bytes())


def starter_registry_data() -> dict[str, Any]:
    concepts = {}
    for name in _SNAPSHOTS:
        data = yaml.safe_load(files(_RESOURCE_PACKAGE).joinpath(name).read_text(encoding="utf-8"))
        for key, value in data["concepts"].items():
            if key in concepts and concepts[key] != value:
                raise MappingError(f"Conflicting packaged starter concept: {key}.")
            concepts[key] = value
    return {"registry": "local_ui_starter", "version": "1", "concepts": concepts}


def starter_registry() -> ConceptRegistry:
    return ConceptRegistry.from_mapping(starter_registry_data())


def observation_concepts() -> list[str]:
    return sorted(key for key, concept in starter_registry().concepts.items()
                  if concept.kind is ConceptKind.OBSERVATION and concept.value_type is ValueType.NUMERIC)


def source_units(concept_id: str) -> list[str]:
    concept = starter_registry().get(concept_id)
    units = []
    for code in UNITS:
        try:
            concept.factor_to_canonical(code)
        except ConceptError:
            continue
        units.append(code)
    return sorted(units)


def registry_provenance() -> dict[str, Any]:
    return {"toolkit_version": __version__, "snapshot_commit": _SNAPSHOT_COMMIT,
            "snapshots": [{"resource": name, "repository_path": source,
                           "sha256": hashlib.sha256(files(_RESOURCE_PACKAGE).joinpath(name).read_bytes()).hexdigest()}
                          for name, source in _SNAPSHOTS.items()]}


def inspect_upload(source: UploadedSource, *, sheet: str | None = None, header_row: int = 1,
                   preview_rows: int = 0, delimiter: str = ",", encoding: str = "utf-8-sig") -> dict[str, Any]:
    with TemporaryDirectory(prefix="pghd-inspect-") as directory:
        path = Path(directory) / source.filename
        path.write_bytes(source.content)
        return inspect_source(path, sheet=sheet, header_row=header_row, preview_rows=preview_rows,
                              scan_rows=100, max_columns=100, delimiter=delimiter, encoding=encoding)


def mapping_headers(report: dict[str, Any]) -> list[str]:
    problems = [item["message"] for item in report["issues"] if item["code"] in _BLOCKING_ISSUES]
    if problems:
        raise MappingError("Select a usable header or prepare the source with the CLI. " + " ".join(problems))
    if report["header"] is None:
        raise MappingError("Choose a worksheet before mapping columns.")
    return [cell["value"] for cell in report["header"]["columns"]]


@dataclass(frozen=True)
class ObservationMapping:
    column: str
    concept: str
    unit: str
    stream_id: str


@dataclass(frozen=True)
class ImportMapping:
    participant_column: str
    timestamp_column: str
    observations: tuple[ObservationMapping, ...]
    timestamp_format: str
    timezone_mode: str
    source_name: str = "local_import"
    sheet: str | None = None
    header_row: int = 1
    delimiter: str = ","
    encoding: str = "utf-8-sig"
    timezone: str | None = None
    timezone_rationale: str | None = None


def _name(value: str, label: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[a-z][a-z0-9_]*", value) is None:
        raise MappingError(f"{label} must use lowercase letters, numbers and underscores, starting with a letter.")


def build_source_config(source: UploadedSource, mapping: ImportMapping) -> dict[str, Any]:
    _name(mapping.source_name, "Source name")
    if not mapping.participant_column or not mapping.timestamp_column:
        raise MappingError("Choose participant and timestamp columns.")
    if not 1 <= len(mapping.observations) <= MAX_OBSERVATIONS:
        raise MappingError(f"Map between 1 and {MAX_OBSERVATIONS} observation columns.")
    columns = [mapping.participant_column, mapping.timestamp_column] + [item.column for item in mapping.observations]
    if len(set(columns)) != len(columns):
        raise MappingError("Participant, timestamp and observation columns must be distinct.")
    if mapping.timezone_mode not in TIMEZONE_MODES:
        raise MappingError("Choose an explicit timestamp timezone policy.")
    fmt = mapping.timestamp_format
    if not isinstance(fmt, str) or not fmt.strip() or (fmt != "ISO8601" and "%" not in fmt):
        raise MappingError("Choose ISO8601 or declare a strptime format such as %Y-%m-%d %H:%M:%S.")
    read: dict[str, Any] = {"format": source.format, "header_row": mapping.header_row}
    if source.format == "xlsx":
        if not mapping.sheet:
            raise MappingError("Select an exact worksheet name.")
        read["sheet"] = mapping.sheet
    else:
        if mapping.sheet is not None:
            raise MappingError("A worksheet applies only to Excel sources.")
        read.update(delimiter=mapping.delimiter, encoding=mapping.encoding)
    registry = starter_registry()
    observations = []
    for item in mapping.observations:
        _name(item.stream_id, "Stream name")
        if item.concept not in observation_concepts() or item.unit not in source_units(item.concept):
            raise MappingError(f"Choose a supported numeric observation concept and source unit for {item.column!r}.")
        registry.get(item.concept).factor_to_canonical(item.unit)
        observations.append({"stream_id": item.stream_id, "concept": item.concept, "column": [item.column],
                             "unit": item.unit, "required": True})
    timestamp: dict[str, Any] = {"column": [mapping.timestamp_column], "format": fmt}
    config = {
        "source": mapping.source_name, "version": "1", "description": "Explicit observation mapping created in the local import screen.",
        "temporal": {"output_timezone": None if mapping.timezone_mode == TIMEZONE_MODES[0] else "UTC"},
        "tables": [{"name": "uploaded_observations", "files": {"path": source.filename}, "read": read,
                    "participant_id": {"from": "column", "column": [mapping.participant_column]},
                    "timestamp": timestamp, "observations": observations}],
    }
    if mapping.timezone_mode == TIMEZONE_MODES[2]:
        if not mapping.timezone or not mapping.timezone_rationale or not mapping.timezone_rationale.strip():
            raise MappingError("Provide the source IANA timezone and a rationale for assigning it.")
        try:
            ZoneInfo(mapping.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise MappingError("The source timezone must be a recognized IANA name, such as America/Edmonton.") from exc
        timestamp.update(assume_timezone=mapping.timezone, basis="assumption", assumption_ids=["A-UI-TZ-01"])
        config["annotations"] = {"assumptions": {"A-UI-TZ-01": {
            "statement": f"Naive source timestamps represent local times in {mapping.timezone}.",
            "rationale": mapping.timezone_rationale.strip(),
        }}}
    SourceConfig.from_mapping(config)
    return config


def config_yaml(source: UploadedSource, mapping: ImportMapping) -> str:
    return yaml.safe_dump(build_source_config(source, mapping), sort_keys=False, allow_unicode=True)


def concepts_yaml() -> str:
    return yaml.safe_dump(starter_registry_data(), sort_keys=False, allow_unicode=True)


@dataclass(frozen=True)
class ImportOutput:
    status: str
    summary: dict[str, Any]
    archive: bytes


def run_import(source: UploadedSource, mapping: ImportMapping) -> ImportOutput:
    """Run the existing engine in a disposable directory; return only the downloadable result bundle."""
    config_text = config_yaml(source, mapping)
    report = inspect_upload(source, sheet=mapping.sheet, header_row=mapping.header_row,
                            delimiter=mapping.delimiter, encoding=mapping.encoding)
    headers = set(mapping_headers(report))
    selected = {mapping.participant_column, mapping.timestamp_column} | {item.column for item in mapping.observations}
    if not selected <= headers:
        raise MappingError("The selected columns are not present in the current file/header. Map the source again.")
    with TemporaryDirectory(prefix="pghd-import-") as directory:
        root = Path(directory)
        raw = root / "raw"
        raw.mkdir()
        (raw / source.filename).write_bytes(source.content)
        config_path, concepts_path = root / "source.yaml", root / "concepts.yaml"
        config_path.write_text(config_text, encoding="utf-8")
        registry_text = concepts_yaml()
        concepts_path.write_text(registry_text, encoding="utf-8")
        provenance = {**registry_provenance(), "input_sha256": source.digest, "input_name": source.filename,
                      "concepts_yaml_sha256": hashlib.sha256(registry_text.encode("utf-8")).hexdigest()}
        (root / "registry_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        outcome = ingest_and_write(config_path, concepts_path, raw, root / "results", root, record_git=False)
        (root / "REPRODUCE.txt").write_text(
            f"This bundle contains participant-level outputs. Keep it local.\n\n"
            f"The uploaded source is not included. Put the original bytes in raw/{source.filename}.\n"
            "Then, from this extracted directory, run:\n\n"
            "pghd-ready ingest --source source.yaml --concepts concepts.yaml --data-root raw --out rerun --base-dir .\n\n"
            "The starter registries and their hashes are recorded in registry_provenance.json.\n"
            "Successful ingestion does not establish analytical suitability. Sampling origin remains unknown.\n",
            encoding="utf-8")
        archive = io.BytesIO()
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
            paths = [root / name for name in ("source.yaml", "concepts.yaml", "registry_provenance.json", "REPRODUCE.txt")]
            paths += sorted((root / "results").rglob("*"))
            for path in paths:
                if path.is_file():
                    output.write(path, path.relative_to(root).as_posix())
        return ImportOutput(outcome.status, outcome.result.summary(), archive.getvalue())


def reset_mapping_state(state: MutableMapping[str, Any]) -> None:
    """Changing a source or its structural selection invalidates all mappings and results."""
    for key in list(state):
        if key.startswith("map_") or key in {"result", "result_signature"}:
            del state[key]
