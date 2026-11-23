import numpy as np
import pandas as pd

from console import ask_special_na_values, ask_variable_data_type
from fields import is_numeric_variable, log, log_table, write_section

COMMON_NA_VALUES = [
    "?",
    "-",
    "--",
    "...",
    "missing",
    "unknown",
    "undefined",
    "not available",
    "not applicable",
    "no data",
    "blank",
    "N/D",
    "NR",
    "SD",
    "SIN DATO",
    "-999",
    "-9999",
    "999",
    "9999",
    "99999",
]

BOOLEAN_MAP = {
    "true": True,
    "t": True,
    "yes": True,
    "y": True,
    "1": True,
    "1.0": True,
    "false": False,
    "f": False,
    "no": False,
    "n": False,
    "0": False,
    "0.0": False,
}


# ----------------------------------------------------------------------
# Null values marking
# ----------------------------------------------------------------------
def replace_null_values(data, na_values):
    """Replaces the given null markers with real null values (NaN).

    The comparison ignores upper/lower case and surrounding spaces. Empty
    strings are always considered null values. Numeric variables are
    compared by value (for example -999) and the others as text.

    Args:
        data (pd.DataFrame): Dataset to correct.
        na_values (list[str]): Strings that mark a null value.

    Returns:
        pd.DataFrame: Dataset with the null markers replaced by NaN.
    """

    markers = [""]
    for value in na_values:
        markers.append(str(value).strip().lower())

    numeric_markers = []
    for marker in markers:
        try:
            numeric_markers.append(float(marker))
        except ValueError:
            continue

    data = data.copy()
    for column in data.columns:
        series = data[column]
        if is_numeric_variable(series):
            mask = series.isin(numeric_markers).to_numpy(dtype=bool)
        elif pd.api.types.is_bool_dtype(series):
            continue
        else:
            text = series.astype("string").str.strip().str.lower()
            mask = text.isin(markers).fillna(False).to_numpy(dtype=bool)

        replaced = int(mask.sum())
        if replaced > 0:
            data[column] = series.mask(mask)
            log(f"Variable '{column}': {replaced} values replaced with NaN.")
    return data


# ----------------------------------------------------------------------
# Data types
# ----------------------------------------------------------------------
def suggest_data_type(series):
    """Detects the most likely data type of a variable.

    Args:
        series (pd.Series): Variable to inspect.

    Returns:
        str: One of 'int', 'float', 'str', 'bool' or 'datetime'.
    """

    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if is_numeric_variable(series):
        if series.dtype.kind in "iu":
            return "int"
        return "float"

    numbers = pd.to_numeric(series, errors="coerce")
    if numbers.notna().sum() == series.notna().sum() and series.notna().sum() > 0:
        values = numbers.dropna()
        if (values % 1 != 0).any():
            return "float"
        return "int"
    return "str"


def convert_to_numeric(series, name):
    """Converts a variable to float64, turning invalid values into NaN.

    Args:
        series (pd.Series): Variable to convert.
        name (str): Name of the variable, used in the warnings.

    Returns:
        pd.Series: Numeric variable.
    """

    converted = pd.to_numeric(series, errors="coerce")
    new_nulls = int(converted.isna().sum() - series.isna().sum())
    if new_nulls > 0:
        log(f"Warning: '{name}' has {new_nulls} values that are not numbers. They are now NaN.")
    return converted.astype("float64")


def convert_variable(series, data_type, name):
    """Converts a variable to the data type chosen by the user.

    Null values are always kept as null values. Integer variables with null
    values are stored as float64 until the nulls are imputed.

    Args:
        series (pd.Series): Variable to convert.
        data_type (str): One of 'int', 'float', 'str', 'bool' or 'datetime'.
        name (str): Name of the variable, used in the warnings.

    Returns:
        tuple: (converted series, data type really applied).
    """

    if data_type == "float":
        return convert_to_numeric(series, name), "float"

    if data_type == "int":
        numbers = convert_to_numeric(series, name)
        values = numbers.dropna()
        if (values % 1 != 0).any():
            log(f"Warning: '{name}' has decimal values and cannot be an integer. It is kept as float.")
            return numbers, "float"
        if numbers.isna().any():
            return numbers, "int"
        return numbers.astype("int64"), "int"

    if data_type == "bool":
        text = series.astype("string").str.strip().str.lower()
        mapped = text.map(BOOLEAN_MAP)
        new_nulls = int(mapped.isna().sum() - series.isna().sum())
        if new_nulls > 0:
            log(f"Warning: '{name}' has {new_nulls} values that are not booleans. They are now NaN.")
        if mapped.isna().any():
            return mapped.astype(object), "bool"
        return mapped.astype(bool), "bool"

    if data_type == "datetime":
        converted = pd.to_datetime(series, errors="coerce")
        new_nulls = int(converted.isna().sum() - series.isna().sum())
        if new_nulls > 0:
            log(f"Warning: '{name}' has {new_nulls} values that are not dates. They are now NaT.")
        return converted, "datetime"

    # str: the null values must not become the text 'nan'
    texts = series.where(series.isna(), series.astype(str))
    return texts.astype(object), "str"


def restore_variable_types(data, variable_types):
    """Restores integer and boolean types after the imputation of nulls.

    Args:
        data (pd.DataFrame): Dataset without null values.
        variable_types (dict): Type chosen by the user for each variable.

    Returns:
        pd.DataFrame: Dataset with the integer and boolean variables restored.
    """

    data = data.copy()
    for column in data.columns:
        data_type = variable_types.get(column)
        if data_type == "int":
            data[column] = data[column].round().astype("int64")
        elif data_type == "bool":
            data[column] = data[column].astype(bool)
    return data


# ----------------------------------------------------------------------
# Step 4
# ----------------------------------------------------------------------
def clean_data(data):
    """Step 4: cleans the data.

    First the null values are marked correctly (the user can give the
    names used in the dataset, otherwise the most common ones are used),
    then the duplicated rows are removed and finally the type of each
    variable is asked on the console and applied.

    Args:
        data (pd.DataFrame): Dataset as it was read from the CSV.

    Returns:
        tuple: (cleaned DataFrame, dict with the data type of each variable).
    """

    write_section("Step 4: data cleaning")

    # --- Null values
    log("--- Marking the null values...")
    special_values = ask_special_na_values(data)
    if len(special_values) > 0:
        na_values = special_values
        log(f"Null values given by the user: {na_values}")
    else:
        na_values = COMMON_NA_VALUES
        log(f"No null values given. The most common ones are used: {na_values}")
    data = replace_null_values(data, na_values)

    # --- Duplicated rows
    rows_before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    log(f"--- Duplicated rows removed: {rows_before - len(data)}. New shape: {data.shape}")

    # --- Data types
    log("--- Updating the data types of the variables...")
    variable_types = {}
    for column in data.columns:
        suggested_type = suggest_data_type(data[column])
        chosen_type = ask_variable_data_type(column, suggested_type)
        data[column], applied_type = convert_variable(data[column], chosen_type, column)
        variable_types[column] = applied_type

    new_types = pd.Series(variable_types, name="data type")
    log_table("New data types of the variables:", new_types)
    log_table("Variable formats in memory:", data.dtypes.astype(str))
    return data, variable_types


def convert_datetimes_to_numbers(data, variable_types):
    """Converts the datetime variables to float days since 1970-01-01.

    Args:
        data (pd.DataFrame): Dataset.
        variable_types (dict): Data type of each variable.

    Returns:
        tuple: (DataFrame with numeric dates, list of converted variables).
    """

    data = data.copy()
    converted = []
    origin = pd.Timestamp("1970-01-01")
    for column in data.columns:
        if variable_types.get(column) == "datetime":
            data[column] = (data[column] - origin) / pd.Timedelta(days=1)
            converted.append(column)
    return data, converted


def convert_numbers_to_datetimes(data, datetime_columns):
    """Converts float days since 1970-01-01 back to datetime variables.

    Args:
        data (pd.DataFrame): Dataset with numeric dates.
        datetime_columns (list[str]): Variables to convert back.

    Returns:
        pd.DataFrame: Dataset with the datetime variables restored.
    """

    data = data.copy()
    origin = pd.Timestamp("1970-01-01")
    for column in datetime_columns:
        data[column] = origin + pd.to_timedelta(np.asarray(data[column], dtype=float), unit="D")
    return data
