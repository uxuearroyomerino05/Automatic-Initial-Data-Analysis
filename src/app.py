"""Streamlit app of the Automatic Initial Data Analysis (version 1.0).

Run it from the root folder of the project:

    streamlit run src/app.py

There is one panel per phase. The phases are shown at the top: a finished
phase can be opened again, but the next one is only reached with the
'Continue' button (or after filling the required fields). If a phase is
applied again, the phases after it are removed and have to be done again.
"""

import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import zipfile

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

import fields  # noqa: E402
import interpretation as interp  # noqa: E402
from analysis import initial_analysis, statistical_analysis  # noqa: E402
from cleaning import COMMON_NA_VALUES, clean_data, mark_null_values, suggest_data_types  # noqa: E402
from clustering import check_clustering_tendency, run_clustering_models  # noqa: E402
from console import DATA_TYPES  # noqa: E402
from i18n import ENCODING_NAMES, LANGUAGES, TASK_KEYS, class_label, method_name, number, text  # noqa: E402
from imputation import handle_null_values  # noqa: E402
from interpretability import interpret_model  # noqa: E402
from models import create_and_compare_models  # noqa: E402
from preprocessing import (  # noqa: E402
    build_encoded_copy,
    define_target_and_discard,
    get_valid_targets,
    prepare_data_for_models,
    remove_outliers,
)
from selection import save_selected_data, select_predictors  # noqa: E402
from serving import save_best_model  # noqa: E402

N_PHASES = 10
DEFAULT_PORT = 3000
SERVICE_TIMEOUT = 90
PALETTE = {
    "dark": "#424874",
    "lavender": "#DCD6F7",
    "periwinkle": "#A6B1E1",
    "gray": "#CACFD6",
    "mint": "#D6E5E3",
}

CSS = """
<style>
.block-container {padding-top: 3.6rem; max-width: 1400px;}
.st-key-topbar {background: #424874; border-radius: 14px; padding: 18px 24px 12px 24px; margin-bottom: 8px;}
.st-key-topbar p, .st-key-topbar span, .st-key-topbar label {color: #FFFFFF;}
.st-key-topbar button {background: transparent; border: none; color: #A6B1E1; min-height: 52px; padding: 4px 6px;}
.st-key-topbar button p {font-size: 12.5px; line-height: 1.25;}
.st-key-topbar button:disabled {color: #7C81A8; border: none; background: transparent;}
.st-key-topbar button[kind="primary"] {background: #DCD6F7; color: #424874; font-weight: 700;}
.st-key-topbar button[kind="primary"] p {color: #424874;}
.st-key-topbar button:not([kind="primary"]):not(:disabled) p {color: #DCD6F7;}
.st-key-topbar button:disabled p {color: #7C81A8;}
.st-key-topbar button[kind="segmented_controlActive"] {background: #DCD6F7; border: none;}
.st-key-topbar button[kind="segmented_controlActive"] p {color: #424874; font-weight: 700;}
.st-key-topbar button[kind="segmented_control"] p {color: #DCD6F7;}
.brand {font-size: 24px; font-weight: 700; color: #FFFFFF; margin: 0;}
.brand small {display: block; font-size: 12px; font-weight: 400; color: #DCD6F7;}
.runinfo {font-size: 12px; color: #DCD6F7; text-align: right; margin-top: 6px;}
.interp {background: #D6E5E3; border-left: 4px solid #424874; border-radius: 8px; padding: 12px 16px; margin: 10px 0 14px 0; font-size: 14px; line-height: 1.55; color: #2B2F4A;}
.interp b {color: #424874;}
.chip {display: inline-block; background: #DCD6F7; color: #424874; border-radius: 14px; padding: 3px 10px; font-size: 12.5px; margin: 0 6px 6px 0; font-weight: 500;}
.chip.g {background: #E9EBF0; color: #5E6385;}
.note {font-size: 12px; color: #7C81A8; margin: 4px 0 10px 0;}
.result {background: #424874; color: #FFFFFF; border-radius: 12px; padding: 18px 20px; margin-bottom: 12px;}
.result .lbl {font-size: 12px; color: #DCD6F7;}
.result .big {font-size: 30px; font-weight: 700; margin: 4px 0;}
.result .small {font-size: 12px; color: #DCD6F7;}
div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #CACFD6; border-radius: 12px; padding: 12px 16px;}
h1 {color: #424874;}
h3 {color: #424874;}
</style>
"""


# ----------------------------------------------------------------------
# State
# ----------------------------------------------------------------------
def init_state():
    """Creates the values kept between interactions."""

    defaults = {
        "lang": "ES",
        "phase": 1,
        "reached": 1,
        "results": {},
        "logs": {},
        "phase_files": {},
        "header": None,
        "dataset": None,
        "na_values": {},
        "backward_step": 0,
        "server": None,
        "api_answer": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state.get("run_folder") is not None:
        fields.set_output_paths(st.session_state["run_folder"])


def lang():
    """Returns the language chosen by the user.

    Returns:
        str: 'ES' or 'EN'.
    """

    return st.session_state["lang"]


def t(key, **values):
    """Returns a text of the app in the chosen language.

    Args:
        key (str): Key of the text.
        **values: Values of the placeholders.

    Returns:
        str: Translated text.
    """

    return text(key, lang(), **values)


def result(phase):
    """Returns the stored result of a phase.

    Args:
        phase (int): Number of the panel.

    Returns:
        dict or None: Result of the phase.
    """

    return st.session_state["results"].get(phase)


def clear_from(phase):
    """Removes the results of a phase and of every later phase.

    The files those phases created are removed too, so the results folder
    only keeps what is valid.

    Args:
        phase (int): First panel to remove.
    """

    if phase <= 8:
        stop_server()
        st.session_state["api_answer"] = None
    for number_phase in list(st.session_state["results"].keys()):
        if number_phase >= phase:
            fields.remove_files(st.session_state["phase_files"].get(number_phase, []))
            st.session_state["results"].pop(number_phase, None)
            st.session_state["logs"].pop(number_phase, None)
            st.session_state["phase_files"].pop(number_phase, None)
    if st.session_state["reached"] > phase:
        st.session_state["reached"] = phase


def update_report():
    """Rewrites Report.txt with the messages of every finished phase."""

    if st.session_state["header"] is None:
        return
    sections = []
    for number_phase in sorted(st.session_state["logs"].keys()):
        sections.append(st.session_state["logs"][number_phase])
    fields.rewrite_report(st.session_state["header"], sections)


def run_phase(phase, function, *arguments, keep=False):
    """Runs the calculation of a phase and stores what it produced.

    Args:
        phase (int): Number of the panel.
        function (function): Calculation of the phase.
        *arguments: Arguments of the function.
        keep (bool): True to add to the current result of the phase (second
            part of a phase) instead of starting it again.

    Returns:
        Any: What the function returned.
    """

    if keep:
        clear_from(phase + 1)
    else:
        clear_from(phase)
    progress = ProgressBox()
    fields.start_capture(progress.add)
    try:
        output = function(*arguments)
    finally:
        lines, files = fields.stop_capture()
        progress.close()
    if keep:
        st.session_state["logs"][phase] = st.session_state["logs"].get(phase, []) + lines
        st.session_state["phase_files"][phase] = st.session_state["phase_files"].get(phase, []) + files
    else:
        st.session_state["logs"][phase] = lines
        st.session_state["phase_files"][phase] = files
    update_report()
    return output


class ProgressBox:
    """Box that shows the messages of a phase while it is being calculated.

    The calculation of a phase can take a while (for example MissForest),
    so the last messages written in the report are shown live together
    and the total time is shown when it finishes.

    Attributes:
        status: Streamlit status container.
        placeholder: Place where the messages are written.
        lines (list[str]): Messages received.
        start (float): Time when the calculation started.
    """

    MAX_LINES = 12

    def __init__(self):
        """Creates the status box."""

        self.status = st.status(t("running"), expanded=True)
        self.placeholder = self.status.empty()
        self.lines = []
        self.start = time.time()

    def add(self, line):
        """Shows a new message.

        Args:
            line (str): Message written in the report.
        """

        if line.strip() == "" or line.startswith(fields.SEPARATOR):
            return
        self.lines.append(line)
        self.status.update(label=f"{t('running')} · {line[:90]}")
        self.placeholder.code("\n".join(self.lines[-self.MAX_LINES:]), language=None)

    def close(self):
        """Marks the calculation as finished and folds the box."""

        elapsed = int(time.time() - self.start)
        self.status.update(label=f"✓ {t('done_in', s=elapsed)}", state="complete", expanded=False)


def quiet(function, *arguments):
    """Runs a function without writing its messages in the report.

    Args:
        function (function): Function to run.
        *arguments: Arguments of the function.

    Returns:
        Any: What the function returned.
    """

    fields.start_capture()
    try:
        return function(*arguments)
    finally:
        fields.stop_capture()


def go_to(phase):
    """Opens a panel.

    Args:
        phase (int): Number of the panel.
    """

    st.session_state["phase"] = phase


def go_next():
    """Moves to the next panel and unlocks it."""

    next_phase = st.session_state["phase"] + 1
    if next_phase > st.session_state["reached"]:
        st.session_state["reached"] = next_phase
    st.session_state["phase"] = next_phase


def new_analysis():
    """Starts a new analysis keeping only the language."""

    stop_server()
    chosen_lang = lang()
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    fields.CURRENT_RUN["folder_path"] = None
    fields.CURRENT_RUN["report_file"] = None
    st.session_state["lang"] = chosen_lang


# ----------------------------------------------------------------------
# Small display helpers
# ----------------------------------------------------------------------
def markdown_to_html(value):
    """Converts the **bold** marks of a text to HTML.

    Args:
        value (str): Text with markdown bold marks.

    Returns:
        str: Text with <b> tags.
    """

    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)


def show_interpretation(value):
    """Shows an interpretation box.

    Args:
        value (str): Interpretation (it can have **bold** marks).
    """

    if not value:
        return
    body = markdown_to_html(value)
    st.markdown(f'<div class="interp"><b>💡 {t("interpretation")}.</b> {body}</div>', unsafe_allow_html=True)


def show_note(value):
    """Shows a small grey note.

    Args:
        value (str): Text of the note.
    """

    st.markdown(f'<div class="note">{value}</div>', unsafe_allow_html=True)


def show_future(value):
    """Shows a note about a future improvement.

    Args:
        value (str): Description of the improvement.
    """

    show_note(f"🔭 {t('future')}: {value}")


def show_chips(values, grey=False):
    """Shows a list of values as chips.

    Args:
        values (list): Values to show.
        grey (bool): Grey chips instead of lavender ones.
    """

    css_class = "chip"
    if grey:
        css_class = "chip g"
    html = ""
    for value in values:
        html = html + f'<span class="{css_class}">{value}</span>'
    st.markdown(html, unsafe_allow_html=True)


def show_images(items):
    """Shows images in a grid of two columns.

    Every image can be enlarged with the full screen button of Streamlit.

    Args:
        items (list[tuple]): (caption, file name) pairs. Missing files are
            skipped.
    """

    existing = []
    for caption, file_name in items:
        if file_name is None:
            continue
        path = fields.output_file(file_name)
        if path is not None:
            existing.append((caption, path))
    for start in range(0, len(existing), 2):
        columns = st.columns(2)
        for offset in range(2):
            if start + offset < len(existing):
                caption, path = existing[start + offset]
                with columns[offset]:
                    with st.container(border=True):
                        st.markdown(f"**{caption}**")
                        st.image(path, width="stretch")


def show_report_text(phase):
    """Shows the text that the phase wrote in the report.

    Args:
        phase (int): Number of the panel.
    """

    lines = st.session_state["logs"].get(phase)
    if lines:
        with st.expander(f"📄 {t('report_text')}"):
            st.code("\n".join(lines), language=None)


def round_table(table, decimals=4):
    """Rounds the numeric columns of a table.

    Args:
        table (pd.DataFrame): Table to round.
        decimals (int): Number of decimals.

    Returns:
        pd.DataFrame: Rounded table.
    """

    return table.round(decimals)


def highlight_first_row(row):
    """Style function that highlights the first row of a table.

    Args:
        row (pd.Series): Row of the table.

    Returns:
        list[str]: CSS of every cell.
    """

    styles = []
    for _ in row:
        if row.name == HIGHLIGHT["row"]:
            styles.append("background-color: #D6E5E3; font-weight: 600")
        else:
            styles.append("")
    return styles


HIGHLIGHT = {"row": None}


def table_with_highlight(table, row_name):
    """Returns a table with one row highlighted.

    Args:
        table (pd.DataFrame): Table to show.
        row_name: Index of the row to highlight.

    Returns:
        pandas Styler: Styled table.
    """

    HIGHLIGHT["row"] = row_name
    return table.style.apply(highlight_first_row, axis=1).format(precision=4)


def navigation(ready, extra=None):
    """Shows the buttons to go back and to continue.

    Args:
        ready (bool): True if the phase is finished and the next one can
            be opened.
        extra (str, optional): Label of the continue button.
    """

    st.write("")
    left, middle, right = st.columns([2, 5, 2])
    phase = st.session_state["phase"]
    with left:
        if phase > 1:
            st.button(t("back"), on_click=go_to, args=(phase - 1,), key=f"back_{phase}", width="stretch")
    with right:
        if phase < N_PHASES:
            label = t("continue")
            if extra is not None:
                label = extra
            st.button(label, type="primary", disabled=not ready, on_click=go_next, key=f"next_{phase}",
                      width="stretch")


# ----------------------------------------------------------------------
# Header and phases bar
# ----------------------------------------------------------------------
def render_header():
    """Shows the name of the project, the language selector and the phases."""

    with st.container(key="topbar"):
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f'<p class="brand">{t("app_title")}<small>{t("app_subtitle")}</small></p>',
                        unsafe_allow_html=True)
        with right:
            info_column, lang_column = st.columns([3, 1])
            with info_column:
                if st.session_state["dataset"] is not None:
                    run_name = os.path.basename(st.session_state.get("run_folder") or "")
                    st.markdown(
                        f'<div class="runinfo">{t("dataset")}: <b>{st.session_state["dataset"]}</b><br>'
                        f'{t("run")}: {run_name}</div>',
                        unsafe_allow_html=True,
                    )
            with lang_column:
                chosen = st.segmented_control("lang", LANGUAGES, default=lang(), key="lang_selector",
                                              label_visibility="collapsed")
                if chosen is not None and chosen != lang():
                    st.session_state["lang"] = chosen
                    st.rerun()

        columns = st.columns(N_PHASES)
        current = st.session_state["phase"]
        reached = st.session_state["reached"]
        for index in range(N_PHASES):
            phase = index + 1
            mark = str(phase)
            if phase < reached and phase != current:
                mark = "✓"
            button_type = "secondary"
            if phase == current:
                button_type = "primary"
            with columns[index]:
                st.button(f"{mark} · {t('phase_' + str(phase))}", key=f"step_{phase}", type=button_type,
                          disabled=phase > reached, on_click=go_to, args=(phase,), width="stretch", wrap=True)


# ----------------------------------------------------------------------
# Phase 1: loading and initial analysis
# ----------------------------------------------------------------------
def compute_loading(dataset_name):
    """Reads the dataset, creates the run folder and runs the initial analysis.

    Args:
        dataset_name (str): Name of the CSV file.

    Returns:
        dict: Data and results of the initial analysis.

    Raises:
        ValueError: If the dataset cannot be read.
    """

    path = os.path.join(fields.DATASETS_FOLDER, dataset_name)
    data = fields.read_csv(path)
    if data is None:
        raise ValueError(t("read_error"))
    folder_path, _ = fields.setup_output_folder(path)
    st.session_state["run_folder"] = folder_path
    st.session_state["dataset"] = dataset_name
    st.session_state["header"] = fields.build_report_header(dataset_name, os.path.basename(folder_path))
    st.session_state["na_values"] = {}
    fields.log(f"The dataset was read: {data.shape[0]} rows and {data.shape[1]} columns.")
    _, _, data_types, missing = initial_analysis(data)
    return {"data": data, "dtypes": data_types, "missing": missing, "duplicates": int(data.duplicated().sum())}


def phase_1():
    """Panel 1: choose the CSV and look at its structure."""

    datasets = fields.list_datasets()
    if len(datasets) == 0:
        st.error(t("no_datasets"))
        return

    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        default = 0
        if st.session_state["dataset"] in datasets:
            default = datasets.index(st.session_state["dataset"])
        with left:
            chosen = st.selectbox(t("choose_dataset"), datasets, index=default, key="dataset_choice")
        with right:
            load = st.button(t("load_dataset"), type="primary", width="stretch")
        show_future(t("future_upload"))

    if load:
        st.session_state["results"] = {}
        st.session_state["logs"] = {}
        st.session_state["phase_files"] = {}
        stop_server()
        with st.container():
            try:
                st.session_state["results"][1] = run_phase(1, compute_loading, chosen)
            except ValueError as error:
                st.error(str(error))
        st.session_state["reached"] = 1

    output = result(1)
    if output is None:
        return

    data = output["data"]
    missing = output["missing"]
    with_nulls = missing[missing > 0]
    total_cells = max(data.shape[0] * data.shape[1], 1)
    columns = st.columns(4)
    columns[0].metric(t("sample_size"), data.shape[0], help=t("observations"))
    columns[1].metric(t("n_variables"), data.shape[1])
    columns[2].metric(t("null_values"), int(missing.sum()),
                      help=t("in_variables", n=len(with_nulls), p=number(100 * missing.sum() / total_cells, 1, lang())))
    columns[3].metric(t("duplicated_rows"), output["duplicates"], help=t("checked_cleaning"))

    with st.container(border=True):
        st.subheader(t("preview"))
        st.dataframe(data.head(10), width="stretch")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("formats_nulls"))
            table = pd.DataFrame({
                t("format"): output["dtypes"],
                t("nulls"): missing,
                t("pct_nulls"): (100 * missing / max(data.shape[0], 1)).round(2),
            })
            st.dataframe(table, width="stretch")
    with right:
        show_images([(t("missing_map"), "missing_data_heatmap.png")])
        show_interpretation(interp.initial_analysis(missing, data.shape[0], lang()))
    show_report_text(1)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 2: cleaning
# ----------------------------------------------------------------------
def add_na_value(variable, value):
    """Adds a null marker to a variable.

    Args:
        variable (str): Name of the variable.
        value (str): Value that means null.
    """

    values = st.session_state["na_values"].setdefault(variable, [])
    if value not in values:
        values.append(value)


def remove_na_value(variable, value):
    """Removes a null marker of a variable.

    Args:
        variable (str): Name of the variable.
        value (str): Value to remove.
    """

    values = st.session_state["na_values"].get(variable, [])
    if value in values:
        values.remove(value)
    if len(values) == 0:
        st.session_state["na_values"].pop(variable, None)


def phase_2():
    """Panel 2: mark the null values and choose the type of each variable."""

    raw = result(1)["data"]
    with st.container(border=True):
        st.subheader(t("full_data"))
        st.dataframe(raw, width="stretch", height=280)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("special_na"))
            st.markdown(f"**{t('general_na')}**")
            show_chips(COMMON_NA_VALUES, grey=True)
            show_future(t("future_general"))

            variable_column, value_column, button_column = st.columns([2, 2, 1], vertical_alignment="bottom")
            with variable_column:
                variable = st.selectbox(t("variable"), list(raw.columns), key="na_variable")
            options = []
            for value in raw[variable].dropna().unique():
                options.append(str(value))
            options = sorted(set(options))
            with value_column:
                value = st.selectbox(t("value_search"), options, key=f"na_value_{variable}", index=None,
                                     placeholder="⌕")
            with button_column:
                if st.button(t("add"), type="primary", disabled=value is None):
                    add_na_value(variable, value)
                    st.rerun()

            st.markdown(f"**{t('added_per_variable')}**")
            if len(st.session_state["na_values"]) == 0:
                show_note(t("none_added"))
            for name in list(st.session_state["na_values"].keys()):
                for marker in list(st.session_state["na_values"][name]):
                    chip_column, remove_column = st.columns([4, 1], vertical_alignment="center")
                    with chip_column:
                        show_chips([f'{name} = "{marker}"'])
                    with remove_column:
                        st.button("✕", key=f"remove_{name}_{marker}", on_click=remove_na_value,
                                  args=(name, marker), help=t("remove"))

    marked = quiet(mark_null_values, raw, COMMON_NA_VALUES, st.session_state["na_values"])
    suggested = suggest_data_types(marked)
    previous = result(2)
    with right:
        with st.container(border=True):
            st.subheader(t("data_types"))
            rows = []
            for column in raw.columns:
                chosen_type = suggested[column]
                if previous is not None:
                    chosen_type = previous["inputs"]["types"].get(column, chosen_type)
                row = {t("variable"): column, t("suggested_type"): suggested[column], t("chosen_type"): chosen_type}
                if previous is not None:
                    row[t("applied_type")] = previous["types"].get(column, "")
                rows.append(row)
            editor = st.data_editor(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                disabled=[t("variable"), t("suggested_type"), t("applied_type")],
                column_config={t("chosen_type"): st.column_config.SelectboxColumn(options=DATA_TYPES, required=True)},
                key="types_editor",
            )
            if previous is not None:
                for name, messages in previous["details"]["warnings"].items():
                    for message in messages:
                        st.error(f"**{name}**: {message}")

    chosen_types = {}
    for _, row in editor.iterrows():
        chosen_types[row[t("variable")]] = row[t("chosen_type")]

    if previous is not None:
        show_note(t("redo_warning"))
    if st.button(t("apply_cleaning"), type="primary"):
        with st.container():
            na_copy = {}
            for name, values in st.session_state["na_values"].items():
                na_copy[name] = list(values)
            data, types, details = run_phase(2, clean_data, raw, COMMON_NA_VALUES, na_copy, chosen_types)
            st.session_state["results"][2] = {
                "data": data,
                "types": types,
                "details": details,
                "inputs": {"types": chosen_types, "na": na_copy},
            }
        st.rerun()

    output = result(2)
    if output is not None:
        details = output["details"]
        with st.container(border=True):
            st.subheader(t("cleaning_result"))
            marked_total = 0
            for count in details["replaced"].values():
                marked_total = marked_total + count
            changed = 0
            for column in raw.columns:
                if str(raw[column].dtype) != str(output["data"][column].dtype):
                    changed = changed + 1
            columns = st.columns(3)
            columns[0].metric(t("duplicates_removed"), details["duplicates"])
            columns[1].metric(t("special_marked"), marked_total)
            columns[2].metric(t("types_changed"), changed)
            if len(details["replaced"]) > 0:
                st.markdown(f"**{t('marked_per_variable')}**")
                st.dataframe(pd.Series(details["replaced"], name=t("nulls")), width="stretch")
            show_interpretation(interp.cleaning(details, lang()))
        show_report_text(2)
    navigation(output is not None)


# ----------------------------------------------------------------------
# Phase 3: null values
# ----------------------------------------------------------------------
def phase_3():
    """Panel 3: imputation of the null values."""

    if result(3) is None:
        with st.container():
            previous = result(2)
            data, types, details = run_phase(3, handle_null_values, previous["data"], previous["types"])
            st.session_state["results"][3] = {"data": data, "types": types, "details": details}

    details = result(3)["details"]
    if len(details["dropped"]) > 0:
        st.warning(f"{t('dropped_empty')}: {', '.join(details['dropped'])}")
    if len(details["percentages"]) == 0:
        st.info(t("no_nulls"))
        show_report_text(3)
        navigation(True)
        return

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("nulls_method"))
            rows = []
            for column in details["percentages"].index:
                if column in details["univariate"]:
                    kind = t("univariate")
                    final = method_name(details["univariate"][column]["method"], lang())
                else:
                    kind = t("multivariate")
                    final = details["multivariate"]["best"] or "median/mode"
                rows.append({t("variable"): column, t("pct_nulls"): float(details["percentages"][column]),
                             t("imputation_type"): kind, t("final_method"): final})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with right:
        with st.container(border=True):
            st.subheader(t("methods_comparison"))
            if len(details["univariate"]) > 0:
                st.markdown(f"**{t('uni_comparison')}**")
                rows = []
                for column, info in details["univariate"].items():
                    row = {t("variable"): column}
                    for method, score in info["scores"].items():
                        row[method_name(method, lang())] = round(score, 5)
                    row[t("chosen")] = method_name(info["method"], lang())
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if len(details["multivariate"]["columns"]) > 0:
                st.markdown(f"**{t('multi_comparison')}**")
                rows = []
                for method, score in details["multivariate"]["scores"].items():
                    mark = ""
                    if method == details["multivariate"]["best"]:
                        mark = "✓"
                    shown = None
                    if score is not None:
                        shown = round(score, 4)
                    rows.append({t("configuration"): method, t("mean_error"): shown, t("chosen"): mark})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.container(border=True):
        st.subheader(t("logic"))
        first = True
        for column in details["percentages"].index:
            info = details["univariate"].get(column)
            kind = t("univariate")
            if info is None:
                kind = t("multivariate")
            percentage = float(details["percentages"][column])
            with st.expander(f"**{column}** · {number(percentage, 2, lang())} % → {kind}", expanded=first):
                st.markdown(interp.imputation_logic(column, percentage, info, details["multivariate"], lang()))
            first = False
        show_interpretation(interp.imputation(details, lang()))
    show_report_text(3)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 4: target
# ----------------------------------------------------------------------
def phase_4():
    """Panel 4: model type, target and variables to discard."""

    data = result(3)["data"]
    previous = result(4)
    model_types = ["classification", "regression", "clustering"]
    default_type = "classification"
    if previous is not None:
        default_type = previous["model_type"]

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("block_target"))
            type_labels = []
            for name in model_types:
                type_labels.append(t(name))
            chosen_label = st.radio(t("model_type"), type_labels, index=model_types.index(default_type),
                                    horizontal=True, key=f"model_type_{lang()}")
            model_type = model_types[type_labels.index(chosen_label)]
            valid = get_valid_targets(data, model_type)
            if model_type == "clustering":
                options = [None] + valid
                label = t("reference_variable")
            else:
                options = valid
                label = t("target_variable")
            default_index = 0
            if previous is not None and previous["target"] in options:
                default_index = options.index(previous["target"])
            if len(options) == 0:
                st.error(t("no_targets"))
                target = None
            else:
                option_labels = []
                for option in options:
                    option_labels.append(format_target(option))
                chosen_label = st.selectbox(label, option_labels, index=default_index, key=f"target_{model_type}")
                target = options[option_labels.index(chosen_label)]
    with right:
        with st.container(border=True):
            st.subheader(t("block_discard"))
            available = []
            for column in data.columns:
                if column != target:
                    available.append(column)
            default_discard = []
            if previous is not None:
                for column in previous["discarded"]:
                    if column in available:
                        default_discard.append(column)
            discarded = st.multiselect(t("discard_help"), available, default=default_discard, key="discarded")
            kept = []
            for column in data.columns:
                if column not in discarded and column != target:
                    kept.append({t("kept_variables"): column, t("type"): result(3)["types"].get(column, "")})
            st.dataframe(pd.DataFrame(kept), hide_index=True, width="stretch")

    can_apply = model_type == "clustering" or target is not None
    if previous is not None:
        show_note(t("redo_warning"))
    if st.button(t("apply"), type="primary", disabled=not can_apply):
        try:
            with st.container():
                new_data, chosen_type, chosen_target, removed = run_phase(
                    4, define_target_and_discard, data, model_type, target, list(discarded)
                )
            n_classes = None
            if chosen_target is not None and chosen_type != "regression":
                n_classes = int(new_data[chosen_target].nunique())
            st.session_state["results"][4] = {"data": new_data, "model_type": chosen_type, "target": chosen_target,
                                              "discarded": removed, "n_classes": n_classes}
            st.rerun()
        except ValueError as error:
            st.error(str(error))

    output = result(4)
    if output is not None:
        show_interpretation(interp.target(output["model_type"], output["target"], output["n_classes"], lang()))
        show_report_text(4)
    navigation(output is not None)


def format_target(value):
    """Shows 'None' for the empty option of the reference variable.

    Args:
        value (str or None): Option of the selector.

    Returns:
        str: Text of the option.
    """

    if value is None:
        return t("none")
    return str(value)


# ----------------------------------------------------------------------
# Phase 5: correlation and outliers
# ----------------------------------------------------------------------
def compute_correlation(data, model_type, target):
    """Runs the statistical analysis, the encoded copy and the outliers.

    Args:
        data (pd.DataFrame): Dataset of phase 4.
        model_type (str): Type of model.
        target (str or None): Target or reference variable.

    Returns:
        dict: Results of the phase.
    """

    chi_results, matrix = statistical_analysis(data, model_type, target)
    encoded, origins = build_encoded_copy(data, model_type, target)
    rows_before = len(data)
    clean, encoded, removed = remove_outliers(data, encoded)
    return {"chi": chi_results, "matrix": matrix, "data": clean, "encoded": encoded, "origins": origins,
            "removed": removed, "rows_before": rows_before}


def phase_5():
    """Panel 5: Chi-square, Cramer's V, correlation, graphs and outliers."""

    setup = result(4)
    if result(5) is None:
        with st.container():
            st.session_state["results"][5] = run_phase(5, compute_correlation, setup["data"], setup["model_type"],
                                                       setup["target"])
    output = result(5)
    target = setup["target"]

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("chi_square"))
            if len(output["chi"]) == 0:
                st.info(t("no_chi"))
            else:
                rows = []
                for (col1, col2), values in output["chi"].items():
                    significant = t("no")
                    if values["significant"]:
                        significant = t("yes")
                    rows.append({t("pair"): f"{col1} – {col2}", "χ²": round(values["chi2"], 3),
                                 "p-value": round(values["p_value"], 4), "dof": values["dof"],
                                 t("significant"): significant, "V": round(values["cramers_v"], 3)})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                show_interpretation(interp.chi_square(output["chi"], target, lang()))
    with right:
        with st.container(border=True):
            st.subheader(t("correlation_matrix"))
            if output["matrix"] is None:
                st.info(t("no_correlation"))
            else:
                st.dataframe(output["matrix"].round(3), width="stretch")
                show_interpretation(interp.correlation(output["matrix"], target, lang()))

    with st.container(border=True):
        st.subheader(t("graphs"))
        show_note(t("graphs_tag"))
        show_images([(t("cramers_heatmap"), "cramers_v_heatmap.png"),
                     (t("correlation_heatmap"), "correlation_heatmap.png"),
                     (t("pairplot"), "pairplot.png")])

    with st.container(border=True):
        st.subheader(t("outliers"))
        removed = len(output["removed"])
        columns = st.columns(3)
        columns[0].metric(t("rows_before"), output["rows_before"])
        columns[1].metric(t("outliers_removed"), removed,
                          help=t("pct_rows", p=number(100 * removed / max(output["rows_before"], 1), 1, lang())))
        columns[2].metric(t("rows_after"), len(output["data"]))
        st.markdown(f"**{t('removed_rows')}**")
        st.dataframe(output["removed"], hide_index=True, width="stretch")
        show_future(t("future_outliers"))
        show_interpretation(interp.outliers(removed, output["rows_before"], lang()))
    show_report_text(5)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 6: predictor selection
# ----------------------------------------------------------------------
def compute_selection(data, encoded, origins, model_type, target, method, mode, variables):
    """Selects the predictors and saves the CSV of the selected data.

    Args:
        data (pd.DataFrame): Dataset without outliers.
        encoded (pd.DataFrame): Encoded copy.
        origins (dict): Original variable of each encoded column.
        model_type (str): Type of model.
        target (str or None): Target or reference variable.
        method (str): 'backward' or 'manual'.
        mode (str): 'use' or 'remove'.
        variables (list[str]): Variables of the manual selection.

    Returns:
        dict: Predictors, details and the selected data.
    """

    predictors, details = select_predictors(data, encoded, origins, model_type, target, method, mode, variables)
    selected = save_selected_data(data, predictors, target)
    return {"predictors": predictors, "details": details, "data": data, "selected": selected,
            "inputs": {"method": method, "mode": mode, "variables": variables}}


def style_backward(row):
    """Style function that highlights the variable removed in a step.

    Args:
        row (pd.Series): Row of the step table.

    Returns:
        list[str]: CSS of every cell.
    """

    styles = []
    for _ in row:
        if row.name == HIGHLIGHT["row"]:
            styles.append("background-color: #A6B1E1; font-weight: 700; color: #262A4A")
        else:
            styles.append("")
    return styles


def change_backward_step(amount, total):
    """Moves the step shown in the backward elimination table.

    Args:
        amount (int): -1 or +1.
        total (int): Number of steps.
    """

    new_step = st.session_state["backward_step"] + amount
    if 0 <= new_step < total:
        st.session_state["backward_step"] = new_step


def phase_6():
    """Panel 6: backward elimination or manual selection."""

    setup = result(4)
    data = result(5)["data"]
    target = setup["target"]
    previous = result(6)
    variables = []
    for column in data.columns:
        if column != target:
            variables.append(column)

    with st.container(border=True):
        st.subheader(t("selection_method"))
        options = ["backward", "use", "remove"]
        if target is None:
            options = ["use", "remove"]
            show_note(t("backward_needs_target"))
        labels = {"backward": t("backward"), "use": t("manual_use"), "remove": t("manual_remove")}
        default = options[0]
        if previous is not None:
            saved = previous["inputs"]["method"]
            if saved == "manual":
                saved = previous["inputs"]["mode"]
            if saved in options:
                default = saved
        option_labels = []
        for option in options:
            option_labels.append(labels[option])
        chosen_label = st.radio(t("selection_method"), option_labels, index=options.index(default), horizontal=True,
                                label_visibility="collapsed", key=f"selection_choice_{lang()}")
        choice = options[option_labels.index(chosen_label)]
        chosen_variables = []
        if choice != "backward":
            default_variables = []
            if previous is not None:
                for variable in previous["inputs"]["variables"]:
                    if variable in variables:
                        default_variables.append(variable)
            chosen_variables = st.multiselect(t("manual_variables"), variables, default=default_variables,
                                              key=f"manual_{choice}")
        if previous is not None:
            show_note(t("redo_warning"))
        if st.button(t("apply_selection"), type="primary"):
            method = "backward"
            mode = "use"
            if choice != "backward":
                method = "manual"
                mode = choice
            with st.container():
                st.session_state["results"][6] = run_phase(
                    6, compute_selection, data, result(5)["encoded"], result(5)["origins"], setup["model_type"],
                    target, method, mode, list(chosen_variables)
                )
                st.session_state["backward_step"] = 0
            st.rerun()

    output = result(6)
    if output is not None:
        details = output["details"]
        if details["method"] == "backward" and len(details["history"]) > 0:
            left, right = st.columns([3, 2])
            history = details["history"]
            total = len(history)
            step = min(st.session_state["backward_step"], total - 1)
            with left:
                with st.container(border=True):
                    st.subheader(t("step_by_step"))
                    arrows = st.columns([1, 3, 1, 8], vertical_alignment="center")
                    arrows[0].button("◀", on_click=change_backward_step, args=(-1, total), disabled=step == 0)
                    arrows[1].markdown(f"**{t('step_of', i=step + 1, n=total)}**")
                    arrows[2].button("▶", on_click=change_backward_step, args=(1, total), disabled=step >= total - 1)
                    with arrows[3]:
                        show_note(t("highlight_help"))
                    p_values = history[step]["p_values"].sort_values()
                    removed_column = history[step]["removed"]
                    decisions = []
                    for column in p_values.index:
                        if column == removed_column:
                            decisions.append(t("removed_now"))
                        elif removed_column is None:
                            decisions.append(t("all_below"))
                        else:
                            decisions.append(t("stays") if p_values[column] <= 0.05 else "> 0,05")
                    table = pd.DataFrame({"p-value": p_values.round(4), t("decision"): decisions})
                    table.index.name = t("encoded_variable")
                    HIGHLIGHT["row"] = removed_column
                    st.dataframe(table.style.apply(style_backward, axis=1).format(precision=4), width="stretch")
            with right:
                with st.container(border=True):
                    st.subheader(t("removed_variables"))
                    if len(details["removed"]) == 0:
                        st.info(t("no_removed"))
                    else:
                        rows = []
                        for index in range(len(details["removed"])):
                            column, value = details["removed"][index]
                            rows.append({t("step"): index + 1, t("variable"): column, "p-value": round(value, 4)})
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                    show_predictors(output)
        else:
            with st.container(border=True):
                show_predictors(output)
        show_report_text(6)
    navigation(output is not None)


def show_predictors(output):
    """Shows the selected predictors, the download and the interpretation.

    Args:
        output (dict): Result of phase 6.
    """

    st.subheader(t("selected_predictors"))
    show_chips(output["predictors"])
    show_interpretation(interp.selection(output["details"], output["predictors"], lang()))
    path = fields.output_file("data_after_variable_selection.csv")
    if path is not None:
        with open(path, "rb") as csv_file:
            st.download_button(t("download_csv"), csv_file.read(), file_name="data_after_variable_selection.csv",
                               mime="text/csv")


# ----------------------------------------------------------------------
# Phase 7: preparation
# ----------------------------------------------------------------------
def describe_encoding(prepared):
    """Builds the table with the encoding and scaling of each variable.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        pd.DataFrame: One row per predictor.
    """

    rows = []
    for column in prepared["predictors"]:
        encoder = prepared["encoders"].get(column)
        encoding = "—"
        if encoder is not None:
            template = ENCODING_NAMES[encoder["method"]][lang()]
            if encoder["method"] == "one_hot":
                encoding = template.format(n=len(encoder["levels"]))
            else:
                encoding = template
        scaling = "—"
        if column in prepared["scaled_columns"] or prepared["model_type"] == "clustering":
            scaling = "RobustScaler"
        rows.append({t("variable"): column, t("encoding"): encoding, t("scaling"): scaling})
    if prepared["target_variable"] is not None and prepared["model_type"] == "classification":
        rows.append({t("variable"): prepared["target_variable"], t("encoding"): "Label encoding", t("scaling"): "—"})
    return pd.DataFrame(rows)


def phase_7():
    """Panel 7: split, encoding, scaling and balancing."""

    setup = result(4)
    if result(7) is None:
        with st.container():
            st.session_state["results"][7] = run_phase(7, prepare_data_for_models, result(6)["data"],
                                                       result(6)["predictors"], setup["target"], setup["model_type"])
    prepared = result(7)
    task = prepared["task"]

    columns = st.columns(4)
    columns[0].metric(t("task"), t(TASK_KEYS[task]))
    if task == "clustering":
        columns[1].metric(t("clustering_rows"), len(prepared["X_all"]))
        show_note(t("no_split"))
    else:
        columns[1].metric(t("train"), len(prepared["X_train"]))
        columns[2].metric(t("validation"), len(prepared["X_val"]))
        columns[3].metric(t("test"), len(prepared["X_test"]))

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            if task in ["binary", "multiclass"]:
                st.subheader(f"{t('class_distribution')} · {setup['target']}")
                st.bar_chart(prepared["class_counts"], color=PALETTE["dark"])
                st.markdown(f"{t('balance_ratio')}: **{number(prepared['balance_ratio'], 3, lang())}**")
                show_interpretation(interp.balance(prepared["balance_ratio"], prepared["imbalanced"],
                                                   prepared["balancing_best"], lang()))
            elif task == "regression":
                st.subheader(f"{t('target_distribution')} · {setup['target']}")
                figure, axis = plt.subplots(figsize=(6, 3))
                values = pd.concat([prepared["y_train"], prepared["y_val"], prepared["y_test"]])
                axis.hist(values, bins=30, color=PALETTE["dark"])
                axis.set_xlabel(setup["target"])
                st.pyplot(figure)
                plt.close(figure)
            else:
                st.subheader(t("clustering_rows"))
                st.dataframe(prepared["features"].describe().T.round(3), width="stretch")
    with right:
        with st.container(border=True):
            st.subheader(t("encoding_scaling"))
            st.dataframe(describe_encoding(prepared), hide_index=True, width="stretch")
            show_note(t("fitted_train"))

    if task in ["binary", "multiclass"]:
        with st.container(border=True):
            st.subheader(t("balancing"))
            if prepared["balancing"] is None:
                st.info(t("balancing_not_needed"))
            else:
                table = prepared["balancing"].copy()
                table.index.name = t("technique")
                st.dataframe(table_with_highlight(table, prepared["balancing_best"]), width="stretch")
    show_report_text(7)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 8: models
# ----------------------------------------------------------------------
def compute_models(prepared):
    """Trains and compares the models and saves the best one in BentoML.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: 'result' of the models and 'saved' BentoML information.
    """

    model_result = create_and_compare_models(prepared)
    saved = None
    if model_result is not None:
        saved = save_best_model(st.session_state["dataset"], prepared, model_result)
    return {"result": model_result, "saved": saved}


def compute_clustering_models(prepared):
    """Second part of the clustering phase (after the Hopkins test).

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: Result of the clustering models and BentoML information.
    """

    model_result = run_clustering_models(prepared)
    saved = None
    if model_result["best_model"] is not None:
        fields.log(f"Best model: {model_result['best_name']}")
        saved = save_best_model(st.session_state["dataset"], prepared, model_result)
    else:
        model_result = None
    return {"result": model_result, "saved": saved}


def start_clustering():
    """Runs the clustering models after pressing 'Continue'."""

    prepared = result(7)
    with st.container():
        output = run_phase(8, compute_clustering_models, prepared, keep=True)
    st.session_state["results"][8]["result"] = output["result"]
    st.session_state["results"][8]["saved"] = output["saved"]


def show_saved(saved):
    """Shows where the best model was saved in BentoML.

    Args:
        saved (dict or None): BentoML information.
    """

    if saved is None:
        st.warning(t("bento_failed"))
    else:
        show_note(f"✓ {t('saved_bento')} <b>{saved['tag']}</b>")


def phase_8():
    """Panel 8: models, comparison and the best model."""

    prepared = result(7)
    setup = result(4)
    if prepared["task"] == "clustering":
        phase_8_clustering(prepared, setup)
        return

    if result(8) is None:
        with st.container():
            st.session_state["results"][8] = run_phase(8, compute_models, prepared)
    output = result(8)
    model_result = output["result"]
    if model_result is None:
        st.error(t("no_model"))
        navigation(False)
        return

    with st.container(border=True):
        st.subheader(t("comparison"))
        show_note(t("validation_tag"))
        table = model_result["metrics"].copy()
        table.index.name = t("model")
        st.dataframe(table_with_highlight(table, model_result["best_name"]), width="stretch")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader(t("best_model_test", m=model_result["best_name"]))
            metrics = model_result["test_metrics"]
            names = list(metrics.keys())
            for start in range(0, len(names), 3):
                columns = st.columns(3)
                for offset in range(3):
                    if start + offset < len(names):
                        name = names[start + offset]
                        columns[offset].metric(name, number(float(metrics[name]), 3, lang()))
            validation = model_result["metrics"].loc[model_result["best_name"]].to_dict()
            if prepared["task"] == "regression":
                show_interpretation(interp.regression(validation, metrics, lang()))
            else:
                show_interpretation(interp.classification(validation, metrics, lang()))
            show_saved(output["saved"])
    with right:
        if prepared["task"] in ["binary", "multiclass"]:
            with st.container(border=True):
                st.subheader(t("class_report"))
                show_note(t("validation_set"))
                first = True
                for name in model_result["metrics"].index:
                    report = model_result["reports"].get(name)
                    if report is None:
                        continue
                    with st.expander(f"**{name}**", expanded=first):
                        st.code(report, language=None)
                    first = False
    show_report_text(8)
    navigation(True)


def phase_8_clustering(prepared, setup):
    """Panel 8 for clustering: Hopkins first, then the models.

    Args:
        prepared (dict): Data prepared in step 9.
        setup (dict): Result of phase 4.
    """

    if result(8) is None:
        with st.container():
            tendency = run_phase(8, check_clustering_tendency, prepared)
            st.session_state["results"][8] = {"tendency": tendency, "result": None, "saved": None}
    output = result(8)
    tendency = output["tendency"]

    with st.container(border=True):
        st.subheader(t("hopkins_title"))
        left, right = st.columns([1, 2], vertical_alignment="center")
        left.metric("Hopkins", number(tendency["hopkins"], 3, lang()), help=t("hopkins_threshold"))
        level, message = interp.hopkins(tendency["hopkins"], lang())
        with right:
            if level == "ok":
                st.success(message)
            elif level == "weak":
                st.warning(message)
            else:
                st.error(message)
        if output["result"] is None:
            buttons = st.columns([3, 1, 1])
            buttons[1].button(t("back_selection"), on_click=go_to, args=(6,))
            if buttons[2].button(t("continue_clustering"), type="primary"):
                start_clustering()
                st.rerun()

    model_result = output["result"]
    if model_result is None:
        show_report_text(8)
        navigation(False)
        return

    with st.container(border=True):
        st.subheader(t("n_clusters"))
        show_images([(t("elbow", k=model_result["n_kmeans"]), "kmeans_elbow.png"),
                     (t("bic", k=model_result["n_gmm"]), "gmm_bic.png")])
        show_interpretation(interp.clusters_number(model_result["n_kmeans"], model_result["n_gmm"], lang()))
        show_note(t("dbscan_params", e=number(model_result["eps"], 3, lang()), m=model_result["min_samples"]))

    with st.container(border=True):
        st.subheader(t("clustering_comparison"))
        if setup["target"] is not None:
            show_note(t("reference_tag", v=setup["target"]))
        metrics = model_result["metrics"]
        internal = ["Clusters", "Noise points", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin"]
        st.markdown(f"**{t('internal_metrics')}**")
        table = metrics[internal].copy()
        table.index.name = t("model")
        st.dataframe(table_with_highlight(table, model_result["best_name"]), width="stretch")
        if setup["target"] is not None:
            st.markdown(f"**{t('external_metrics')}**")
            external = metrics[["Adjusted Rand Index", "Normalized Mutual Info"]].copy()
            external.index.name = t("model")
            st.dataframe(table_with_highlight(external, model_result["best_name"]), width="stretch")
        show_interpretation(interp.clustering(metrics, model_result["best_name"], setup["target"], lang()))
        show_saved(output["saved"])
    show_report_text(8)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 9: interpretability
# ----------------------------------------------------------------------
def show_shap_output(item, task):
    """Shows the SHAP graphs of one class or output.

    Args:
        item (dict): Output of interpret_model.
        task (str): Task of the problem.
    """

    label = ""
    if item["class"] is not None:
        label = class_label(item["class"], lang())
    show_interpretation(interp.shap_output(item["importance"], label, lang()))
    files = item["files"]
    images = [(t("beeswarm"), files["beeswarm"]), (t("bar"), files["bar"])]
    for name, file_name in files["scatter"]:
        images.append((t("scatter", v=name), file_name))
    show_images(images)
    if files["force_html"] is not None:
        path = fields.output_file(files["force_html"])
        if path is not None:
            with st.container(border=True):
                st.markdown(f"**{t('force')}**")
                with open(path, "r", encoding="utf-8") as html_file:
                    components.html(html_file.read(), height=420, scrolling=True)
    show_images([(t("force_example"), files["force"])])


def phase_9():
    """Panel 9: SHAP interpretation of the best model."""

    prepared = result(7)
    model_result = result(8)["result"]
    if result(9) is None:
        with st.container():
            summary = run_phase(9, interpret_model, prepared, model_result)
            st.session_state["results"][9] = {"summary": summary}
    summary = result(9)["summary"]
    if summary is None:
        st.error(t("shap_failed"))
        show_report_text(9)
        navigation(True)
        return

    show_note(f"{t('explained_model')}: <b>{summary['model']}</b> · {summary['rows']} {t('rows').lower()}")
    if summary["fidelity"] is not None:
        show_interpretation(interp.surrogate(summary["fidelity"], lang()))

    outputs = summary["outputs"]
    if len(outputs) > 1:
        labels = []
        for item in outputs:
            labels.append(class_label(item["class"], lang()))
        tabs = st.tabs(labels)
        for index in range(len(outputs)):
            with tabs[index]:
                show_shap_output(outputs[index], prepared["task"])
    elif len(outputs) == 1:
        show_shap_output(outputs[0], prepared["task"])

    with st.container(border=True):
        rows = []
        for example in summary["examples"]:
            rows.append(str(example["row"]))
        st.subheader(t("waterfalls"))
        show_note(t("random_rows", r=", ".join(rows)))
        images = []
        for example in summary["examples"]:
            caption = f"{t('row')} {example['row']}"
            if example["class"] is not None:
                caption = caption + " → " + class_label(example["class"], lang())
            images.append((caption, example["file"]))
        show_images(images)
        show_interpretation(interp.waterfall(lang()))
    show_report_text(9)
    navigation(True)


# ----------------------------------------------------------------------
# Phase 10: downloads and API
# ----------------------------------------------------------------------
def build_images_zip():
    """Builds a zip with the graphs (PNG and HTML) of the run.

    Returns:
        tuple: (bytes of the zip, number of PNG files, number of HTML files).
    """

    folder_path, _ = fields.get_output_paths()
    buffer = io.BytesIO()
    png_files = 0
    html_files = 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file_name in sorted(os.listdir(folder_path)):
            lower = file_name.lower()
            if lower.endswith(".png"):
                png_files = png_files + 1
                archive.write(os.path.join(folder_path, file_name), file_name)
            elif lower.endswith(".html"):
                html_files = html_files + 1
                archive.write(os.path.join(folder_path, file_name), file_name)
    return buffer.getvalue(), png_files, html_files


def find_free_port(first_port):
    """Finds a free local port.

    Args:
        first_port (int): First port to try.

    Returns:
        int: A free port.
    """

    port = first_port
    while port < first_port + 50:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as test_socket:
            if test_socket.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port = port + 1
    return first_port


def server_ready(url):
    """Tells whether the BentoML service answers.

    Args:
        url (str): Base URL of the service.

    Returns:
        bool: True if the service is ready.
    """

    try:
        answer = requests.get(url + "/readyz", timeout=2)
        return answer.status_code == 200
    except requests.RequestException:
        return False


def start_server(tag):
    """Starts the BentoML service with the saved model.

    Args:
        tag (str): Tag of the model in BentoML.

    Returns:
        bool: True if the service is ready.
    """

    stop_server()
    port = find_free_port(DEFAULT_PORT)
    environment = dict(os.environ)
    environment["AIDA_MODEL_TAG"] = tag
    folder_path, _ = fields.get_output_paths()
    log_file = open(os.path.join(folder_path, "bentoml_service.log"), "w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "bentoml", "serve", "service:AIDAService", "--port", str(port)],
        cwd=SRC_DIR, env=environment, stdout=log_file, stderr=subprocess.STDOUT,
    )
    url = f"http://localhost:{port}"
    st.session_state["server"] = {"process": process, "url": url, "tag": tag, "log": log_file}
    waited = 0
    while waited < SERVICE_TIMEOUT:
        if process.poll() is not None:
            return False
        if server_ready(url):
            return True
        time.sleep(1)
        waited = waited + 1
    return False


def stop_server():
    """Stops the BentoML service if it is running."""

    server = st.session_state.get("server")
    if server is None:
        return
    process = server["process"]
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    server["log"].close()
    st.session_state["server"] = None


def sync_value(source, target):
    """Copies the value of one widget to its linked widget.

    Args:
        source (str): Key of the widget that changed.
        target (str): Key of the linked widget.
    """

    st.session_state[target] = st.session_state[source]


def numeric_field(item):
    """Shows a slider linked to a number box for a numeric variable.

    Args:
        item (dict): Description of the variable.

    Returns:
        float: Chosen value.
    """

    name = item["name"]
    slider_key = f"api_{name}_slider"
    box_key = f"api_{name}_box"
    minimum = item["min"]
    maximum = item["max"]
    default = item["default"]
    if item["integer"]:
        minimum = int(minimum)
        maximum = int(maximum)
        default = int(default)
        step = 1
    else:
        step = (maximum - minimum) / 100
        if step <= 0:
            step = 0.01
    if slider_key not in st.session_state:
        st.session_state[slider_key] = default
        st.session_state[box_key] = default
    range_text = f"{t('range')} {number(minimum, 2, lang())} – {number(maximum, 2, lang())}"
    st.markdown(f"**{name}** <span class='note'>{range_text}</span>", unsafe_allow_html=True)
    if minimum == maximum:
        return st.number_input(name, value=default, key=box_key, label_visibility="collapsed")
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        st.slider(name, min_value=minimum, max_value=maximum, step=step, key=slider_key,
                  on_change=sync_value, args=(slider_key, box_key), label_visibility="collapsed")
    with right:
        st.number_input(name, min_value=minimum, max_value=maximum, step=step, key=box_key,
                        on_change=sync_value, args=(box_key, slider_key), label_visibility="collapsed")
    return st.session_state[box_key]


def api_form(schema):
    """Shows the form with one field per predictive variable.

    Args:
        schema (list[dict]): Description of the variables.

    Returns:
        dict: Value of each variable.
    """

    values = {}
    categorical = []
    others = []
    for item in schema:
        if item["kind"] == "numeric":
            others.append(item)
        else:
            categorical.append(item)
    for start in range(0, len(categorical), 2):
        columns = st.columns(2)
        for offset in range(2):
            if start + offset < len(categorical):
                item = categorical[start + offset]
                with columns[offset]:
                    values[item["name"]] = categorical_field(item)
    for item in others:
        values[item["name"]] = numeric_field(item)
    show_note(t("sync_help"))
    return values


def categorical_field(item):
    """Shows the field of a categorical, boolean or date variable.

    Args:
        item (dict): Description of the variable.

    Returns:
        Any: Chosen value.
    """

    name = item["name"]
    if item["kind"] == "bool":
        return st.checkbox(name, value=item["default"], key=f"api_{name}")
    if item["kind"] == "datetime":
        chosen = st.date_input(name, value=pd.to_datetime(item["default"]).date(), key=f"api_{name}")
        return str(chosen)
    options = item["options"]
    index = 0
    if item["default"] in options:
        index = options.index(item["default"])
    return st.selectbox(name, options, index=index, key=f"api_{name}")


def call_api(url, values):
    """Sends the values to the BentoML service.

    Args:
        url (str): Base URL of the service.
        values (dict): Value of each variable.

    Returns:
        dict: 'ok', 'answer' or 'error' and the time in milliseconds.
    """

    payload = {"inputs": values}
    start = time.time()
    try:
        answer = requests.post(url + "/predict", json=payload, timeout=60)
    except requests.RequestException as error:
        return {"ok": False, "error": str(error), "payload": payload, "time": 0}
    elapsed = int(1000 * (time.time() - start))
    if answer.status_code != 200:
        return {"ok": False, "error": answer.text, "payload": payload, "time": elapsed}
    return {"ok": True, "answer": answer.json(), "payload": payload, "time": elapsed}


def phase_10():
    """Panel 10: downloads and the test of the model through the API."""

    folder_path, report_file = fields.get_output_paths()
    saved = result(8)["saved"]
    model_name = result(8)["result"]["best_name"]

    with st.container(border=True):
        st.subheader(t("downloads"))
        columns = st.columns(4)
        with columns[0]:
            st.markdown(f"**📄 {t('report')}**")
            show_note(t("report_desc"))
            with open(report_file, "rb") as report:
                st.download_button(t("download"), report.read(), file_name="Report.txt", mime="text/plain",
                                   key="download_report")
        with columns[1]:
            st.markdown(f"**📊 {t('selected_data')}**")
            selected = result(6)["selected"]
            show_note(f"data_after_variable_selection.csv · {selected.shape[0]} × {selected.shape[1]}")
            path = fields.output_file("data_after_variable_selection.csv")
            if path is not None:
                with open(path, "rb") as csv_file:
                    st.download_button(t("download"), csv_file.read(), file_name="data_after_variable_selection.csv",
                                       mime="text/csv", key="download_csv_final")
        with columns[2]:
            st.markdown(f"**🖼️ {t('images')}**")
            archive, png_files, html_files = build_images_zip()
            show_note(t("images_desc", p=png_files, h=html_files))
            st.download_button(t("download"), archive, file_name="images.zip", mime="application/zip",
                               key="download_images")
        with columns[3]:
            st.markdown(f"**🧠 {t('model_file')}**")
            show_note(t("model_desc", m=model_name))
            if saved is not None:
                model_path = fields.output_file(saved["file"])
                if model_path is not None:
                    with open(model_path, "rb") as model_file:
                        st.download_button(t("download"), model_file.read(), file_name=saved["file"],
                                           mime="application/octet-stream", key="download_model")
        relative = os.path.relpath(folder_path, fields.BASE_DIR)
        show_note(f"{t('saved_in')} <b>{relative}</b>")

    if saved is None:
        st.warning(t("no_model_saved"))
        navigation(False)
        return

    server = st.session_state.get("server")
    running = server is not None and server["process"].poll() is None and server["tag"] == saved["tag"]
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader(t("api_test"))
            show_note(f"BentoML: <b>{saved['tag']}</b>")
            if running:
                show_note(f"✓ {t('service_running')} <b>{server['url']}/predict</b>")
                st.button(t("stop_service"), on_click=stop_server)
            else:
                if st.button(t("start_service"), type="primary"):
                    with st.spinner(t("service_starting")):
                        ready = start_server(saved["tag"])
                    if not ready:
                        st.error(t("service_failed"))
                    st.rerun()
            values = api_form(saved["schema"])
            if result(4)["model_type"] == "clustering":
                show_note(t("cluster_form"))
            if st.button(t("predict"), type="primary", disabled=not running):
                st.session_state["api_answer"] = call_api(server["url"], values)
    with right:
        answer = st.session_state.get("api_answer")
        if answer is not None:
            if answer["ok"]:
                show_prediction(answer)
            else:
                st.error(f"{t('api_error')}: {answer['error']}")
                st.code(json.dumps(answer["payload"], indent=1, ensure_ascii=False), language="json")
    st.write("")
    st.button(t("new_analysis"), on_click=new_analysis, type="primary")
    show_report_text(10)


def show_prediction(answer):
    """Shows the answer of the API.

    Args:
        answer (dict): Result of call_api.
    """

    body = answer["answer"]
    prediction = body["prediction"]
    if isinstance(prediction, float):
        shown = number(prediction, 3, lang())
    else:
        shown = class_label(prediction, lang())
    st.markdown(
        f'<div class="result"><div class="lbl">{t("prediction")}</div><div class="big">{shown}</div>'
        f'<div class="small">{t("response_time", t=answer["time"])} · POST /predict · 200 OK</div></div>',
        unsafe_allow_html=True,
    )
    probabilities = body.get("probabilities")
    if probabilities:
        value = float(probabilities.get(prediction, 0.0))
        st.markdown(f"{t('probability')}: **{number(value, 2, lang())}**")
        st.progress(min(max(value, 0.0), 1.0))
    with st.container(border=True):
        st.subheader(t("request_response"))
        st.code(json.dumps(answer["payload"], indent=1, ensure_ascii=False), language="json")
        st.code("→ " + json.dumps(body, indent=1, ensure_ascii=False), language="json")
        show_interpretation(interp.prediction(body, lang()))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
PHASES = {
    1: phase_1,
    2: phase_2,
    3: phase_3,
    4: phase_4,
    5: phase_5,
    6: phase_6,
    7: phase_7,
    8: phase_8,
    9: phase_9,
    10: phase_10,
}


def main():
    """Shows the header and the panel of the current phase."""

    st.set_page_config(page_title="Automatic Initial Data Analysis", page_icon="📊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    render_header()
    phase = st.session_state["phase"]
    st.title(f"{phase}. {t('phase_' + str(phase))}")
    st.caption(t("sub_" + str(phase)))
    PHASES[phase]()


main()
