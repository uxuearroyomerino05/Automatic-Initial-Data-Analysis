import configparser
import os
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(BASE_DIR, "config.ini")
DATASETS_FOLDER = os.path.join(BASE_DIR, "datasets")
SEPARATOR = "*" * 44
REPORT_NAME = "Report.txt"
RUN_FOLDER_FORMAT = "%Y-%m-%d_%H-%M-%S"

# State of the current run. The console program and the Streamlit app work
# with one run at a time, so the paths are kept in the module.
CURRENT_RUN = {
    "folder_path": None,
    "report_file": None,
}

# When the capture is active (Streamlit app) the messages are kept in memory
# instead of being written directly in the report. The app keeps the
# messages of every phase and rewrites the report, so going back to a phase
# does not duplicate its text.
CAPTURE = {
    "active": False,
    "lines": [],
    "files": [],
    "listener": None,
}


# ----------------------------------------------------------------------
# Reading and output paths
# ----------------------------------------------------------------------
def list_datasets():
    """Lists the CSV files available in the datasets folder.

    Returns:
        list[str]: Names of the CSV files (with the extension), sorted.
            Empty if the folder does not exist.
    """

    datasets = []
    if not os.path.exists(DATASETS_FOLDER):
        return datasets
    for file_name in sorted(os.listdir(DATASETS_FOLDER)):
        if file_name.lower().endswith(".csv"):
            datasets.append(file_name)
    return datasets


def read_csv(file_name):
    """Reads a CSV file and returns it as a DataFrame.

    Args:
        file_name (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Contents of the CSV file, or None if an error occurs.
    """

    try:
        df = pd.read_csv(file_name)
        return df
    except FileNotFoundError:
        print(f"The file {file_name} was not found.")
        return None
    except pd.errors.EmptyDataError:
        print(f"The file {file_name} is empty.")
        return None
    except pd.errors.ParserError:
        print(f"An error occurred while parsing the file {file_name}.")
        return None
    except Exception as error:
        print(f"An error occurred while reading the file {file_name}: {error}")
        return None


def create_folder(folder_name):
    """Creates a folder at the given path if it does not already exist.

    Args:
        folder_name (str): Path of the folder to create.
    """

    try:
        os.makedirs(folder_name, exist_ok=True)
        print(f"Folder '{folder_name}' created or already exists.")
    except Exception as error:
        print(f"An error occurred while creating the folder '{folder_name}': {error}")


def get_output_paths():
    """Returns the output paths of the current run.

    If no run was started in this process the paths saved in config.ini
    are used.

    Returns:
        tuple: (folder_path, report_file) as absolute paths.
    """

    if CURRENT_RUN["folder_path"] is not None:
        return CURRENT_RUN["folder_path"], CURRENT_RUN["report_file"]

    config = configparser.ConfigParser()
    config.read(CONFIG_FILE, encoding="utf-8")
    folder_path = os.path.join(BASE_DIR, config.get("PATHS", "path_folder"))
    report_file = os.path.join(BASE_DIR, config.get("PATHS", "path_report"))
    return folder_path, report_file


def set_output_paths(folder_path):
    """Sets the folder of the current run (used to restore a run).

    Args:
        folder_path (str): Absolute path of the run folder.
    """

    CURRENT_RUN["folder_path"] = folder_path
    CURRENT_RUN["report_file"] = os.path.join(folder_path, REPORT_NAME)


def build_report_header(dataset_name, run_name):
    """Builds the first lines of the report of a run.

    Args:
        dataset_name (str): Name of the CSV file.
        run_name (str): Name of the run folder (date and time).

    Returns:
        str: Header of the report.
    """

    lines = []
    lines.append("=" * 44)
    lines.append("AUTOMATIC INITIAL DATA ANALYSIS - NEW RUN")
    lines.append(f"Dataset: {dataset_name}")
    lines.append(f"Run: {run_name}")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return "\n".join(lines)


def setup_output_folder(dataset_path):
    """Creates the results folder of the run and starts its report.

    The results are saved in outputs/<dataset name>/<date and time>/. The
    folder of the dataset is created if it does not exist and every run has
    its own subfolder, so no previous result is overwritten. The paths of
    the current run are also written in config.ini.

    Args:
        dataset_path (str): Path of the CSV file being analyzed.

    Returns:
        tuple: (folder_path, report_file) as absolute paths.
    """

    config = configparser.ConfigParser()
    config.read(CONFIG_FILE, encoding="utf-8")
    output_folder = config.get("PATHS", "path_output")
    dataset_folder = os.path.splitext(os.path.basename(dataset_path))[0]
    run_name = datetime.now().strftime(RUN_FOLDER_FORMAT)

    relative_folder = output_folder + "/" + dataset_folder + "/" + run_name
    counter = 2
    while os.path.exists(os.path.join(BASE_DIR, relative_folder)):
        relative_folder = output_folder + "/" + dataset_folder + "/" + run_name + f"_{counter}"
        counter = counter + 1
    relative_report = relative_folder + "/" + REPORT_NAME

    config.set("PATHS", "path_folder", relative_folder)
    config.set("PATHS", "path_report", relative_report)
    with open(CONFIG_FILE, "w", encoding="utf-8") as config_file:
        config.write(config_file)

    folder_path = os.path.join(BASE_DIR, relative_folder)
    set_output_paths(folder_path)
    create_folder(folder_path)

    header = build_report_header(os.path.basename(dataset_path), os.path.basename(folder_path))
    with open(CURRENT_RUN["report_file"], "w", encoding="utf-8") as report:
        report.write(header + "\n")
    return CURRENT_RUN["folder_path"], CURRENT_RUN["report_file"]


# ----------------------------------------------------------------------
# Capture of the messages (Streamlit app)
# ----------------------------------------------------------------------
def start_capture(listener=None):
    """Starts keeping the messages and created files in memory.

    Args:
        listener (function, optional): Function called with every message
            as soon as it is written, so the app can show the progress.
    """

    CAPTURE["active"] = True
    CAPTURE["lines"] = []
    CAPTURE["files"] = []
    CAPTURE["listener"] = listener


def stop_capture():
    """Stops the capture and returns what was captured.

    Returns:
        tuple: (list of messages, list of created file names).
    """

    lines = list(CAPTURE["lines"])
    files = list(CAPTURE["files"])
    CAPTURE["active"] = False
    CAPTURE["lines"] = []
    CAPTURE["files"] = []
    CAPTURE["listener"] = None
    return lines, files


def rewrite_report(header, sections):
    """Rewrites the whole report of the run.

    Args:
        header (str): Header of the report.
        sections (list[list[str]]): Messages of every finished phase, in
            order.
    """

    _, report_file = get_output_paths()
    with open(report_file, "w", encoding="utf-8") as report:
        report.write(header + "\n")
        for lines in sections:
            for line in lines:
                report.write(line + "\n")


def remove_files(file_names):
    """Removes files of the results folder (results of an old phase).

    Args:
        file_names (list[str]): Names of the files inside the run folder.
    """

    folder_path, _ = get_output_paths()
    for file_name in file_names:
        path = os.path.join(folder_path, file_name)
        if os.path.exists(path):
            os.remove(path)


def register_file(file_name):
    """Remembers that a file was created by the current phase.

    Args:
        file_name (str): Name of the file inside the run folder.
    """

    if CAPTURE["active"]:
        CAPTURE["files"].append(file_name)


# ----------------------------------------------------------------------
# Writing the report and saving results
# ----------------------------------------------------------------------
def write_document(document_name, text):
    """Appends text to a document file, creating it if it does not exist.

    Args:
        document_name (str): Path to the document file.
        text (str): Text to append.
    """

    with open(document_name, "a", encoding="utf-8") as document:
        document.write(text + "\n")


def write_report(text):
    """Appends text to the report of the current run.

    While the capture is active the text is kept in memory.

    Args:
        text (str): Text to append.
    """

    if CAPTURE["active"]:
        CAPTURE["lines"].append(text)
        if CAPTURE["listener"] is not None:
            CAPTURE["listener"](text)
        return
    _, report_file = get_output_paths()
    write_document(report_file, text)


def log(text):
    """Prints a message on the console and writes it in the report.

    Args:
        text (str): Message to print and write.
    """

    print(text)
    write_report(text)


def write_section(title):
    """Writes a separator and a title in the report and on the console.

    Args:
        title (str): Title of the section.
    """

    log("")
    log(SEPARATOR)
    log(title)
    log(SEPARATOR)


def log_table(title, table):
    """Prints and writes a titled table (DataFrame or Series).

    Args:
        title (str): Title shown before the table.
        table (pd.DataFrame or pd.Series): Table to show.
    """

    log(title)
    log(table.to_string())


def save_csv(df, file_name, index=False):
    """Saves a DataFrame to a CSV file.

    Args:
        df (pd.DataFrame): DataFrame to save.
        file_name (str): Path where the CSV file will be saved.
        index (bool): Whether the index is written. Defaults to False.
    """

    try:
        df.to_csv(file_name, index=index)
        register_file(os.path.basename(file_name))
        print(f"File saved as {file_name}")
    except Exception as error:
        print(f"An error occurred while saving the file {file_name}: {error}")


def save_image(image, file_name, folder_path=None):
    """Saves a matplotlib figure to a file inside the results folder.

    Creates the folder if it does not exist.

    Args:
        image (matplotlib.figure.Figure): Figure to save.
        file_name (str): Name of the output file including extension.
        folder_path (str, optional): Folder where the image is saved. If it
            is None the results folder of the current run is used.
    """

    try:
        if folder_path is None:
            folder_path, _ = get_output_paths()
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        image_path = os.path.join(folder_path, file_name)
        image.savefig(image_path, bbox_inches="tight")
        register_file(file_name)
        print(f"Image saved in {image_path}")
    except Exception as error:
        print(f"An error occurred while saving the image: {error}")


def output_file(file_name):
    """Returns the full path of a file of the results folder.

    Args:
        file_name (str): Name of the file.

    Returns:
        str or None: Path of the file, or None if it does not exist.
    """

    folder_path, _ = get_output_paths()
    path = os.path.join(folder_path, file_name)
    if os.path.exists(path):
        return path
    return None


# ----------------------------------------------------------------------
# Variable type helpers
# ----------------------------------------------------------------------
def is_numeric_variable(series):
    """Tells whether a variable is numeric (booleans are not numeric).

    Args:
        series (pd.Series): Variable to check.

    Returns:
        bool: True if the variable is numeric.
    """

    if pd.api.types.is_bool_dtype(series):
        return False
    return pd.api.types.is_numeric_dtype(series)


def is_categorical_variable(series):
    """Tells whether a variable is categorical (text, objects or categories).

    Args:
        series (pd.Series): Variable to check.

    Returns:
        bool: True if the variable is not numeric, boolean or datetime.
    """

    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    return True


def get_numeric_columns(df):
    """Returns the names of the numeric variables of a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame to inspect.

    Returns:
        list[str]: Names of the numeric variables.
    """

    columns = []
    for column in df.columns:
        if is_numeric_variable(df[column]):
            columns.append(column)
    return columns


def get_categorical_columns(df):
    """Returns the names of the categorical variables of a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame to inspect.

    Returns:
        list[str]: Names of the categorical variables.
    """

    columns = []
    for column in df.columns:
        if is_categorical_variable(df[column]):
            columns.append(column)
    return columns
