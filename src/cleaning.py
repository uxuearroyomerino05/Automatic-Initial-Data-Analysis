import numpy as np
import pandas as pd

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
def replace_null_values(data, na_values, counts=None):
    """Replaces the given null markers with real null values (NaN).

    The comparison ignores upper/lower case and surrounding spaces. Empty
    strings are always considered null values. Numeric variables are
    compared by value (for example -999) and the others as text.

    Args:
        data (pd.DataFrame): Dataset to correct.
        na_values (list[str]): Strings that mark a null value.
        counts (dict, optional): Number of replaced values per variable. It
            is updated if it is given.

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
            if counts is not None:
                counts[column] = counts.get(column, 0) + replaced
    return data


def replace_variable_null_values(data, variable_na_values, counts=None):
    """Replaces the null markers chosen for a single variable.

    The values are chosen from the values that each variable contains, so
    they are compared exactly as text.

    Args:
        data (pd.DataFrame): Dataset to correct.
        variable_na_values (dict): For each variable, the list of values
            (as text) that mean a null value in that variable.
        counts (dict, optional): Number of replaced values per variable. It
            is updated if it is given.

    Returns:
        pd.DataFrame: Dataset with the null markers replaced by NaN.
    """

    data = data.copy()
    for column, values in variable_na_values.items():
        if column not in data.columns or len(values) == 0:
            continue
        markers = []
        for value in values:
            markers.append(str(value))
        series = data[column]
        text = series.astype("string")
        mask = text.isin(markers).fillna(False).to_numpy(dtype=bool)
        replaced = int(mask.sum())
        if replaced > 0:
            data[column] = series.mask(mask)
            log(f"Variable '{column}': {replaced} values {markers} replaced with NaN.")
            if counts is not None:
                counts[column] = counts.get(column, 0) + replaced
    return data


def mark_null_values(data, general_na_values, variable_na_values, counts=None):
    """Marks the general null markers and the ones of each variable.

    Args:
        data (pd.DataFrame): Dataset to correct.
        general_na_values (list[str]): Markers applied to every variable.
        variable_na_values (dict): Markers of each variable.
        counts (dict, optional): Number of replaced values per variable.

    Returns:
        pd.DataFrame: Dataset with the null markers replaced by NaN.
    """

    data = replace_null_values(data, general_na_values, counts)
    data = replace_variable_null_values(data, variable_na_values, counts)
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


def warn(name, message, messages):
    """Writes a warning of a variable and keeps it in a list.

    Args:
        name (str): Name of the variable.
        message (str): Text of the warning.
        messages (list or None): List where the warning is added.
    """

    log(f"Warning: '{name}' {message}")
    if messages is not None:
        messages.append(message)


def convert_to_numeric(series, name, messages=None):
    """Converts a variable to float64, turning invalid values into NaN.

    Args:
        series (pd.Series): Variable to convert.
        name (str): Name of the variable, used in the warnings.
        messages (list, optional): List where the warnings are added.

    Returns:
        pd.Series: Numeric variable.
    """

    converted = pd.to_numeric(series, errors="coerce")
    new_nulls = int(converted.isna().sum() - series.isna().sum())
    if new_nulls > 0:
        warn(name, f"has {new_nulls} values that are not numbers. They are now NaN.", messages)
    return converted.astype("float64")


def convert_variable(series, data_type, name, messages=None):
    """Converts a variable to the data type chosen by the user.

    Null values are always kept as null values. Integer variables with null
    values are stored as float64 until the nulls are imputed.

    Args:
        series (pd.Series): Variable to convert.
        data_type (str): One of 'int', 'float', 'str', 'bool' or 'datetime'.
        name (str): Name of the variable, used in the warnings.
        messages (list, optional): List where the warnings are added.

    Returns:
        tuple: (converted series, data type really applied).
    """

    if data_type == "float":
        return convert_to_numeric(series, name, messages), "float"

    if data_type == "int":
        numbers = convert_to_numeric(series, name, messages)
        values = numbers.dropna()
        if (values % 1 != 0).any():
            warn(name, "has decimal values and cannot be an integer. It is kept as float.", messages)
            return numbers, "float"
        if numbers.isna().any():
            return numbers, "int"
        return numbers.astype("int64"), "int"

    if data_type == "bool":
        text = series.astype("string").str.strip().str.lower()
        mapped = text.map(BOOLEAN_MAP)
        new_nulls = int(mapped.isna().sum() - series.isna().sum())
        if new_nulls > 0:
            warn(name, f"has {new_nulls} values that are not booleans. They are now NaN.", messages)
        if mapped.isna().any():
            return mapped.astype(object), "bool"
        return mapped.astype(bool), "bool"

    if data_type == "datetime":
        converted = pd.to_datetime(series, errors="coerce")
        new_nulls = int(converted.isna().sum() - series.isna().sum())
        if new_nulls > 0:
            warn(name, f"has {new_nulls} values that are not dates. They are now NaT.", messages)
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
def suggest_data_types(data):
    """Detects the most likely data type of every variable.

    Args:
        data (pd.DataFrame): Dataset with the null values already marked.

    Returns:
        dict: Suggested type of each variable.
    """

    suggestions = {}
    for column in data.columns:
        suggestions[column] = suggest_data_type(data[column])
    return suggestions


def clean_data(data, general_na_values, variable_na_values, chosen_types):
    """Step 4: cleans the data.

    First the null values are marked correctly (the general markers are
    applied to every variable and the ones chosen for a variable only to
    it), then the duplicated rows are removed and finally the type chosen
    for each variable is applied. If a type cannot be applied (for example
    an integer with decimals) the error is handled and written as a warning.

    Args:
        data (pd.DataFrame): Dataset as it was read from the CSV.
        general_na_values (list[str]): Null markers of all the variables.
        variable_na_values (dict): Null markers of each variable.
        chosen_types (dict): Type chosen for each variable. Variables not
            in the dict keep the suggested type.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: Cleaned dataset.
            - dict: Data type really applied to each variable.
            - dict: Details of the cleaning: 'replaced' (null values marked
              per variable), 'duplicates' (rows removed), 'suggested'
              (suggested types) and 'warnings' (messages per variable).
    """

    write_section("Step 4: data cleaning")

    # --- Null values
    log("--- Marking the null values...")
    log(f"General null values (all the variables): {general_na_values}")
    if len(variable_na_values) > 0:
        log(f"Null values of each variable: {variable_na_values}")
    replaced = {}
    data = mark_null_values(data, general_na_values, variable_na_values, replaced)

    # --- Duplicated rows
    rows_before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    duplicates = rows_before - len(data)
    log(f"--- Duplicated rows removed: {duplicates}. New shape: {data.shape}")

    # --- Data types
    log("--- Updating the data types of the variables...")
    suggested = suggest_data_types(data)
    variable_types = {}
    warnings_by_variable = {}
    for column in data.columns:
        chosen_type = chosen_types.get(column, suggested[column])
        messages = []
        data[column], applied_type = convert_variable(data[column], chosen_type, column, messages)
        variable_types[column] = applied_type
        if len(messages) > 0:
            warnings_by_variable[column] = messages

    new_types = pd.Series(variable_types, name="data type")
    log_table("New data types of the variables:", new_types)
    log_table("Variable formats in memory:", data.dtypes.astype(str))
    details = {
        "replaced": replaced,
        "duplicates": duplicates,
        "suggested": suggested,
        "warnings": warnings_by_variable,
        "shape": data.shape,
    }
    return data, variable_types, details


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
