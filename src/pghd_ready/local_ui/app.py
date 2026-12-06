"""Streamlit entry point; launch through ``pghd-ready ui``."""

import hashlib

import pandas as pd
import streamlit as st

from pghd_ready.local_ui.service import (
    ImportMapping, MappingError, MAX_OBSERVATIONS, ObservationMapping, TIMEZONE_MODES,
    concepts_yaml, config_yaml, example_source, inspect_upload, mapping_headers,
    observation_concepts, reset_mapping_state, run_import, source_units, starter_registry,
    uploaded_source,
)


def _choice(label, options, key):
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    return st.selectbox(label, options, index=None, placeholder="Choose an option", key=key)


def _inspect(source, **options):
    key = (source.digest, tuple(sorted(options.items())))
    cache = st.session_state.setdefault("_inspection_cache", {})
    if key not in cache:
        # Session-local only: uploaded data and previews never enter a shared Streamlit cache.
        if len(cache) >= 3:
            cache.clear()
        cache[key] = inspect_upload(source, **options)
    return cache[key]


def main():
    st.set_page_config(page_title="PGHD-Ready · Local import", layout="centered")
    st.title("Import a data source")
    st.caption("Inspect a local file, declare what its columns mean, and download a reproducible import.")
    st.info("This screen runs on your computer. Uploads and temporary processing stay local. Downloaded results can contain participant-level data.")

    mode = st.radio("Source", ["Upload a file", "Fictional example"], horizontal=True, key="source_mode")
    source = None
    try:
        if mode == "Fictional example":
            source = example_source()
            st.caption("Fictional example: participant is an ID, time is naive ISO text, and heart_rate is measured in /min. Choose those mappings below.")
        else:
            upload = st.file_uploader("CSV or Excel workbook", type=["csv", "xlsx"], max_upload_size=20, key="source_upload")
            if upload is not None:
                source = uploaded_source(upload.name, upload.getvalue())
    except MappingError as exc:
        reset_mapping_state(st.session_state)
        st.error(str(exc))
        return
    identity = (mode, source.digest if source is not None else None, source.format if source is not None else None)
    if st.session_state.get("_source_identity") != identity:
        reset_mapping_state(st.session_state)
        for key in list(st.session_state):
            if key.startswith("layout_"):
                del st.session_state[key]
        st.session_state["_inspection_cache"] = {}
        st.session_state["_structure"] = None
        st.session_state["_source_identity"] = identity
    if source is None:
        st.write("Choose a file or try the fictional example to begin.")
        return

    st.subheader("1. Select and inspect")
    sheet = None
    try:
        if source.format == "xlsx":
            inventory = _inspect(source)
            sheet = _choice("Worksheet", [item["name"] for item in inventory["sheets"]], "layout_sheet")
        header = int(st.number_input("Header row", min_value=1, max_value=1_048_576, value=1, key="layout_header"))
        delimiter, encoding = ",", "utf-8-sig"
        if source.format == "csv":
            left, right = st.columns(2)
            with left:
                separators = {"Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|"}
                delimiter = separators[st.selectbox("Delimiter", list(separators), key="layout_delimiter")]
            with right:
                encoding = st.selectbox("Text encoding", ["utf-8-sig", "utf-8", "latin-1"], key="layout_encoding")
        structure = (identity, sheet, header, delimiter, encoding)
        if st.session_state.get("_structure") != structure:
            reset_mapping_state(st.session_state)
            st.session_state["layout_preview"] = False
            st.session_state["_structure"] = structure
        if source.format == "xlsx" and sheet is None:
            st.write("Choose the worksheet to inspect and import.")
            return
        preview = st.checkbox("Show up to five data rows", key="layout_preview")
        report = _inspect(source, sheet=sheet, header_row=header, preview_rows=5 if preview else 0,
                          delimiter=delimiter, encoding=encoding)
        for issue in report["issues"]:
            st.warning(issue["message"])
        headers = mapping_headers(report)
        st.write("Columns: " + ", ".join(headers))
        st.caption(f"Inspected {report['scan']['records_inspected']} data rows; counts describe this sample only.")
        if preview:
            # A compact table has stable source-column labels across physical rows.
            rows = [{"Source row": row["source_row"], **{f"{cell['column']}: {headers[cell['column'] - 1]}"
                     if cell["column"] <= len(headers) else f"Column {cell['column']}": cell["value"] for cell in row["cells"]}}
                    for row in report["preview"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Preview strings are limited to 200 characters per cell.")
    except Exception as exc:
        reset_mapping_state(st.session_state)
        st.error(f"Could not inspect the selected source: {exc}")
        return

    st.subheader("2. Map observations")
    st.caption("This first version imports numeric observations. Events, participant attributes and custom transformations use the CLI.")
    source_name = st.text_input("Source name", value="local_import", key="map_source_name")
    left, right = st.columns(2)
    with left:
        participant = _choice("Participant ID column", headers, "map_participant")
    with right:
        timestamp = _choice("Timestamp column", headers, "map_timestamp")
    available = [column for column in headers if column not in (participant, timestamp)]
    if "map_columns" in st.session_state:
        st.session_state["map_columns"] = [c for c in st.session_state["map_columns"] if c in available]
    columns = st.multiselect("Observation value columns", available, max_selections=MAX_OBSERVATIONS, key="map_columns")
    observations = []
    complete = bool(participant and timestamp and columns)
    registry = starter_registry()
    for index, column in enumerate(columns, 1):
        token = hashlib.sha256(column.encode()).hexdigest()[:12]
        with st.container(border=True):
            st.write(column)
            concept = _choice("Meaning of this value", observation_concepts(), f"map_concept_{token}")
            unit = _choice("Unit in the source", source_units(concept) if concept else [], f"map_unit_{token}")
            stream = st.text_input("Stream name", value=f"measurement_{index}", key=f"map_stream_{token}")
            if concept:
                definition = registry.get(concept)
                st.caption(definition.description)
                if unit:
                    factor = definition.factor_to_canonical(unit)
                    st.caption(f"Stored in {definition.stored_unit(unit)}; conversion multiplier: {factor:g}.")
            complete &= bool(concept and unit and stream)
            observations.append(ObservationMapping(column, concept, unit, stream))

    st.subheader("3. Declare timestamp handling")
    format_choice = _choice("Timestamp representation", ["ISO8601", "Custom text format"], "map_format_choice")
    timestamp_format = format_choice
    if format_choice == "Custom text format":
        timestamp_format = st.text_input("strptime format", placeholder="%Y-%m-%d %H:%M:%S", key="map_timestamp_format")
    st.caption("Choose ISO8601 for native Excel date cells. Text timestamps must match the declared format.")
    timezone_mode = _choice("Timezone policy", list(TIMEZONE_MODES), "map_timezone_mode")
    timezone = rationale = None
    if timezone_mode == TIMEZONE_MODES[2]:
        timezone = st.text_input("Source IANA timezone", placeholder="America/Edmonton", key="map_timezone")
        rationale = st.text_area("Why this timezone applies", key="map_timezone_rationale")
        st.caption("This declaration is recorded as an assumption. Unresolvable daylight-saving times are rejected.")
    complete &= bool(timestamp_format and timezone_mode)
    mapping = ImportMapping(participant, timestamp, tuple(observations), timestamp_format, timezone_mode,
                            source_name, sheet, header, delimiter, encoding, timezone, rationale)
    generated = None
    if complete:
        try:
            generated = config_yaml(source, mapping)
        except Exception as exc:
            st.warning(str(exc))
    if generated is None:
        st.session_state.pop("result", None)
        st.session_state.pop("result_signature", None)
        st.write("Choose every mapping, source unit and timestamp policy to continue.")
        st.button("Validate and import", disabled=True, key="run_import")
        return

    signature = hashlib.sha256((source.digest + generated).encode()).hexdigest()
    if st.session_state.get("result_signature") != signature:
        st.session_state.pop("result", None)
    with st.expander("Review and download the configuration"):
        st.code(generated, language="yaml")
        st.download_button("Download source YAML", generated, "source.yaml", "text/yaml", key="download_config")
        st.download_button("Download concepts YAML", concepts_yaml(), "concepts.yaml", "text/yaml", key="download_concepts")
    st.caption("Sampling origin stays unknown. The import preserves source values, lineage and rejection reasons; it does not establish research readiness.")
    if st.button("Validate and import", type="primary", key="run_import"):
        try:
            with st.spinner("Importing locally…"):
                st.session_state["result"] = run_import(source, mapping)
                st.session_state["result_signature"] = signature
        except Exception as exc:
            st.session_state.pop("result", None)
            st.error(f"Import failed: {exc}")
    result = st.session_state.get("result")
    if result is not None:
        if result.status == "warnings":
            st.warning("Imported with warnings. Review the report and rejected records in the download.")
        else:
            st.success("Import completed.")
        rows = result.summary["rows"]
        left, right = st.columns(2)
        left.metric("Observations", rows["observations"])
        right.metric("Rejected source records", rows["rejected_records"])
        st.download_button("Download results and configuration", result.archive, "pghd-import.zip", "application/zip", key="download_results")
        st.caption("The download contains participant-level outputs, source/registry configuration and provenance. Original upload bytes are excluded.")


main()
