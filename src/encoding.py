import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from fields import is_categorical_variable

ONE_HOT_MAX_CATEGORIES = 3
TARGET_ENCODING_SMOOTHING = 10


def encode_labels(y):
    """Label encoding of the target (or reference) variable.

    Args:
        y (pd.Series): Variable to encode.

    Returns:
        tuple: (pd.Series with the integer codes and the same index,
            list[str] with the name of each class in code order).
    """

    encoder = LabelEncoder()
    codes = encoder.fit_transform(y)
    class_names = []
    for name in encoder.classes_:
        class_names.append(str(name))
    return pd.Series(codes, index=y.index, name=y.name), class_names


def get_encoder_target_kind(model_type, n_classes=None):
    """Tells how the target can be used by the categorical encoders.

    Args:
        model_type (str): 'classification', 'regression' or 'clustering'.
        n_classes (int, optional): Number of classes of the target.

    Returns:
        str: 'regression' or 'binary' (target encoding can be used),
            'multiclass' or 'none' (frequency encoding is used).
    """

    if model_type == "regression":
        return "regression"
    if model_type == "classification":
        if n_classes == 2:
            return "binary"
        return "multiclass"
    return "none"


def fit_encoders(X, y=None, target_kind="none"):
    """Learns how to encode the categorical variables.

    The criterion is:
    - Less than 4 categories: one-hot encoding (the first category is the
      reference and has no column).
    - 4 or more categories: target encoding when the target is numeric or
      binary, otherwise frequency encoding.

    Args:
        X (pd.DataFrame): Features used to learn the encoding.
        y (pd.Series, optional): Numeric target with the same index as X.
        target_kind (str): 'regression', 'binary', 'multiclass' or 'none'.

    Returns:
        dict: For each categorical variable the encoding method and the
            values needed to apply it.
    """

    use_target = target_kind in ["regression", "binary"] and y is not None
    encoders = {}
    for column in X.columns:
        if not is_categorical_variable(X[column]):
            continue

        categories = X[column].dropna().unique()
        if len(categories) <= ONE_HOT_MAX_CATEGORIES:
            ordered = sorted(categories, key=str)
            encoders[column] = {"method": "one_hot", "levels": ordered[1:]}
        elif use_target:
            encoders[column] = fit_target_encoder(X[column], y)
        else:
            frequencies = X[column].value_counts(normalize=True)
            encoders[column] = {
                "method": "frequency",
                "mapping": frequencies.to_dict(),
                "default": 0.0,
            }
    return encoders


def fit_target_encoder(series, y):
    """Learns a smoothed target encoding for one variable.

    Each category is replaced by the mean of the target in that category,
    shrunk towards the global mean when the category has few rows.

    Args:
        series (pd.Series): Categorical variable.
        y (pd.Series): Numeric target with the same index.

    Returns:
        dict: Encoder with the mapping and the default value.
    """

    target = y.astype(float)
    global_mean = float(target.mean())
    grouped = target.groupby(series).agg(["mean", "count"])
    smoothed = (grouped["count"] * grouped["mean"] + TARGET_ENCODING_SMOOTHING * global_mean) / (
        grouped["count"] + TARGET_ENCODING_SMOOTHING
    )
    return {"method": "target", "mapping": smoothed.to_dict(), "default": global_mean}


def transform_with_encoders(X, encoders):
    """Applies the encoders so all the variables become numeric.

    Booleans become 0/1 and dates become days since 1970-01-01. Categories
    not seen when the encoders were fitted receive the default value (all
    zeros for one-hot encoding).

    Args:
        X (pd.DataFrame): Features to encode.
        encoders (dict): Encoders returned by fit_encoders.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: Numeric features.
            - dict: Original variable of each encoded column.
            - list[str]: Encoded columns that are one-hot (0/1) columns.
    """

    columns = {}
    origins = {}
    dummy_columns = []
    origin_date = pd.Timestamp("1970-01-01")

    for column in X.columns:
        series = X[column]
        if column in encoders:
            encoder = encoders[column]
            if encoder["method"] == "one_hot":
                for level in encoder["levels"]:
                    name = f"{column}_{level}"
                    columns[name] = (series == level).astype(int)
                    origins[name] = column
                    dummy_columns.append(name)
            else:
                values = series.map(encoder["mapping"])
                columns[column] = values.fillna(encoder["default"]).astype(float)
                origins[column] = column
        elif pd.api.types.is_bool_dtype(series):
            columns[column] = series.astype(int)
            origins[column] = column
            dummy_columns.append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            columns[column] = ((series - origin_date) / pd.Timedelta(days=1)).astype(float)
            origins[column] = column
        else:
            columns[column] = series.astype(float)
            origins[column] = column

    encoded = pd.DataFrame(columns, index=X.index)
    return encoded, origins, dummy_columns


def describe_encoders(encoders):
    """Builds a text that explains how each variable was encoded.

    Args:
        encoders (dict): Encoders returned by fit_encoders.

    Returns:
        str: One line per encoded variable.
    """

    lines = []
    for column, encoder in encoders.items():
        if encoder["method"] == "one_hot":
            lines.append(f"  {column}: one-hot encoding ({len(encoder['levels'])} columns)")
        elif encoder["method"] == "target":
            lines.append(f"  {column}: target encoding")
        else:
            lines.append(f"  {column}: frequency encoding")
    if len(lines) == 0:
        return "  No categorical variables to encode."
    return "\n".join(lines)
