import warnings

import numpy as np
import pandas as pd
from missforest import MissForest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from analysis import compute_association
from cleaning import (
    convert_datetimes_to_numbers,
    convert_numbers_to_datetimes,
    restore_variable_types,
)
from fields import (
    get_categorical_columns,
    get_numeric_columns,
    log,
    log_table,
    write_section,
)

UNIVARIATE_LIMIT = 5.0
NUMERIC_METHODS = ["median", "mean", "mode"]
CATEGORICAL_METHODS = ["mode", "random"]
MAX_CATEGORIES_ASSOCIATION = 50
MISSFOREST_METHODS = ["MissForest (LightGBM)", "MissForest (Random Forest)"]
EVALUATION_FRACTION = 0.1
MAX_EVALUATION_ROWS = 3000
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# Step 5
# ----------------------------------------------------------------------
def handle_null_values(data, variable_types):
    """Step 5: imputes the null values of the dataset.

    The percentage of null values of every variable is calculated:
    - Less or equal to 5%: univariate imputation. The methods of the
      univariate imputation are compared and the one that best keeps the
      correlation of the variable with the rest is used.
    - More than 5%: multivariate imputation with MissForest. Different
      MissForest configurations are compared and the one with the lowest
      imputation error is used.
    The multivariate imputation is done after the univariate one.
    Variables that are completely null are removed.

    Args:
        data (pd.DataFrame): Cleaned dataset.
        variable_types (dict): Data type of each variable.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: Dataset without null values.
            - dict: Updated data types.
            - dict: Details of the imputation: 'percentages' (null values
              per variable), 'dropped' (empty variables removed),
              'univariate' (method and scores per variable), 'multivariate'
              (variables, scores and best configuration) and 'remaining'
              (variables filled by the safety net).
    """

    write_section("Step 5: null values handling")

    details = {
        "percentages": pd.Series(dtype=float),
        "dropped": [],
        "univariate": {},
        "multivariate": {"columns": [], "scores": {}, "best": None},
        "remaining": [],
    }

    data = data.reset_index(drop=True)
    variable_types = dict(variable_types)
    data, datetime_columns = convert_datetimes_to_numbers(data, variable_types)
    columns_before = list(data.columns)
    data, variable_types = drop_empty_columns(data, variable_types)
    for column in columns_before:
        if column not in data.columns:
            details["dropped"].append(column)

    null_percentages = data.isnull().mean() * 100
    with_nulls = null_percentages[null_percentages > 0]
    details["percentages"] = with_nulls.round(2)
    if len(with_nulls) == 0:
        log("The dataset has no null values. Nothing to impute.")
    else:
        log_table("Percentage of null values per variable:", with_nulls.round(2))

        univariate_columns = []
        multivariate_columns = []
        for column in with_nulls.index:
            if with_nulls[column] <= UNIVARIATE_LIMIT:
                univariate_columns.append(column)
            else:
                multivariate_columns.append(column)

        data = impute_univariate(data, univariate_columns, variable_types, details["univariate"])
        data = impute_multivariate(data, multivariate_columns, details["multivariate"])
        data = fill_remaining_nulls(data, details["remaining"])

    data = convert_numbers_to_datetimes(data, datetime_columns)
    data = restore_variable_types(data, variable_types)
    log(f"Null values left in the dataset: {int(data.isnull().sum().sum())}")
    return data, variable_types, details


def drop_empty_columns(data, variable_types):
    """Removes the variables that only contain null values.

    Args:
        data (pd.DataFrame): Dataset.
        variable_types (dict): Data type of each variable.

    Returns:
        tuple: (dataset without empty variables, updated dict of types).
    """

    empty_columns = []
    for column in data.columns:
        if data[column].isnull().all():
            empty_columns.append(column)

    if len(empty_columns) > 0:
        log(f"Variables with 100% null values removed (they cannot be imputed): {empty_columns}")
        data = data.drop(columns=empty_columns)
        for column in empty_columns:
            variable_types.pop(column, None)
    return data, variable_types


# ----------------------------------------------------------------------
# Univariate imputation
# ----------------------------------------------------------------------
def fill_with_method(series, method):
    """Fills the null values of a variable with a univariate method.

    Args:
        series (pd.Series): Variable with null values.
        method (str): 'mean', 'median', 'mode' or 'random' (a value drawn
            from the observed values of the variable).

    Returns:
        pd.Series: Variable without null values.
    """

    if method == "mean":
        return series.fillna(series.mean())
    if method == "median":
        return series.fillna(series.median())
    if method == "mode":
        modes = series.mode()
        return series.fillna(modes.iloc[0])
    observed = series.dropna().to_numpy()
    missing = series.isna()
    generator = np.random.default_rng(RANDOM_STATE)
    draws = generator.choice(observed, size=int(missing.sum()), replace=True)
    filled = series.copy()
    filled.loc[missing] = draws
    return filled


def correlation_profile(series, frame, other_columns):
    """Calculates the correlation of a variable with other numeric variables.

    Pairs with null values are ignored. Undefined correlations are 0.

    Args:
        series (pd.Series): Variable to study.
        frame (pd.DataFrame): Dataset that contains the other variables.
        other_columns (list[str]): Variables to correlate with.

    Returns:
        np.ndarray: Correlation with each of the other variables.
    """

    values = []
    for other in other_columns:
        value = series.corr(frame[other])
        if np.isnan(value):
            value = 0.0
        values.append(value)
    return np.array(values)


def association_profile(series, frame, other_columns):
    """Calculates the Cramer's V of a variable with other categorical ones.

    Args:
        series (pd.Series): Variable to study.
        frame (pd.DataFrame): Dataset that contains the other variables.
        other_columns (list[str]): Variables to associate with.

    Returns:
        np.ndarray: Cramer's V with each of the other variables.
    """

    values = []
    for other in other_columns:
        result = compute_association(series, frame[other])
        if result is None:
            values.append(0.0)
        else:
            values.append(result["cramers_v"])
    return np.array(values)


def choose_numeric_method(reference, column, numeric_columns):
    """Chooses the univariate method that best keeps the correlation.

    For each method the correlation of the imputed variable with the other
    numeric variables is compared with the original correlation. The method
    with the smallest mean absolute difference is chosen.

    Args:
        reference (pd.DataFrame): Dataset before imputing.
        column (str): Numeric variable to impute.
        numeric_columns (list[str]): All the numeric variables.

    Returns:
        tuple: (best method, dict with the score of each method). The dict
            is empty if there is nothing to compare with.
    """

    others = []
    for other in numeric_columns:
        if other != column:
            others.append(other)
    if len(others) == 0:
        return NUMERIC_METHODS[0], {}

    original = correlation_profile(reference[column], reference, others)
    scores = {}
    best_method = None
    best_score = None
    for method in NUMERIC_METHODS:
        filled = fill_with_method(reference[column], method)
        profile = correlation_profile(filled, reference, others)
        score = float(np.mean(np.abs(profile - original)))
        scores[method] = score
        if best_score is None or score < best_score:
            best_score = score
            best_method = method
    return best_method, scores


def choose_categorical_method(reference, column, categorical_columns):
    """Chooses the univariate method that best keeps the association.

    For categorical variables the association (Cramer's V) with the other
    categorical variables is used instead of the correlation.

    Args:
        reference (pd.DataFrame): Dataset before imputing.
        column (str): Categorical variable to impute.
        categorical_columns (list[str]): All the categorical variables.

    Returns:
        tuple: (best method, dict with the score of each method). The dict
            is empty if there is nothing to compare with.
    """

    others = []
    for other in categorical_columns:
        if other == column:
            continue
        if reference[other].nunique() <= MAX_CATEGORIES_ASSOCIATION:
            others.append(other)
    if len(others) == 0:
        return CATEGORICAL_METHODS[0], {}

    original = association_profile(reference[column], reference, others)
    scores = {}
    best_method = None
    best_score = None
    for method in CATEGORICAL_METHODS:
        filled = fill_with_method(reference[column], method)
        profile = association_profile(filled, reference, others)
        score = float(np.mean(np.abs(profile - original)))
        scores[method] = score
        if best_score is None or score < best_score:
            best_score = score
            best_method = method
    return best_method, scores


def impute_univariate(data, columns, variable_types, details=None):
    """Imputes the variables with few null values using univariate methods.

    Args:
        data (pd.DataFrame): Dataset.
        columns (list[str]): Variables with 5% of nulls or less.
        variable_types (dict): Data type of each variable.
        details (dict, optional): For each variable the kind of variable,
            the method chosen and the score of each method are added.

    Returns:
        pd.DataFrame: Dataset with those variables imputed.
    """

    if len(columns) == 0:
        return data

    log("--- Univariate imputation (variables with 5% of null values or less)")
    reference = data.copy()
    numeric_columns = get_numeric_columns(reference)
    categorical_columns = get_categorical_columns(reference)

    for column in columns:
        if column in numeric_columns:
            kind = "numeric"
            method, scores = choose_numeric_method(reference, column, numeric_columns)
        elif variable_types.get(column) == "bool":
            kind = "bool"
            method, scores = "mode", {}
        else:
            kind = "categorical"
            method, scores = choose_categorical_method(reference, column, categorical_columns)

        filled_values = int(data[column].isna().sum())
        data[column] = fill_with_method(data[column], method)
        if details is not None:
            details[column] = {
                "kind": kind,
                "method": method,
                "scores": scores,
                "filled": filled_values,
            }

        if len(scores) > 0:
            score_text = ""
            for name, score in scores.items():
                score_text = score_text + f"{name}={score:.5f} "
            log(f"Variable '{column}': imputed with '{method}'. Change in correlation: {score_text.strip()}")
        else:
            log(f"Variable '{column}': imputed with '{method}' (nothing to compare with).")
    return data


# ----------------------------------------------------------------------
# Multivariate imputation (MissForest)
# ----------------------------------------------------------------------
def create_missforest(method, categorical_names):
    """Creates a MissForest imputer for the given configuration.

    Args:
        method (str): One of the names in MISSFOREST_METHODS.
        categorical_names (list[str]): Categorical variables of the data.

    Returns:
        MissForest: The imputer.
    """

    if method == "MissForest (Random Forest)":
        classifier = RandomForestClassifier(
            n_estimators=50, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=2
        )
        regressor = RandomForestRegressor(
            n_estimators=50, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=2
        )
        return MissForest(
            clf=classifier,
            rgr=regressor,
            categorical=categorical_names,
            verbose=0,
        )
    return MissForest(categorical=categorical_names, verbose=0)


def encode_for_missforest(data):
    """Converts the dataset to numbers so MissForest can work with it.

    Categorical variables are changed to category codes (null values are
    kept as NaN).

    Args:
        data (pd.DataFrame): Dataset.

    Returns:
        tuple: (numeric DataFrame, dict with the categories of each
            categorical variable).
    """

    categories = {}
    columns = {}
    numeric_columns = get_numeric_columns(data)
    for column in data.columns:
        if column in numeric_columns:
            columns[column] = data[column].astype(float)
        else:
            codes, uniques = pd.factorize(data[column])
            values = codes.astype(float)
            values[codes < 0] = np.nan
            columns[column] = pd.Series(values, index=data.index)
            categories[column] = uniques
    return pd.DataFrame(columns, index=data.index), categories


def evaluate_missforest(frame, columns, categorical_names, method):
    """Measures the imputation error of a MissForest configuration.

    A fraction of the known values of the variables to impute is hidden,
    imputed and compared with the real values. Numeric variables are
    measured with the RMSE divided by the standard deviation and
    categorical variables with the error rate. The final score is the mean.

    Args:
        frame (pd.DataFrame): Numeric version of the dataset.
        columns (list[str]): Variables imputed with MissForest.
        categorical_names (list[str]): Categorical variables of the frame.
        method (str): Name of the MissForest configuration.

    Returns:
        float or None: Mean error (lower is better), or None if the method
            failed.
    """

    sample = frame
    if len(sample) > MAX_EVALUATION_ROWS:
        sample = sample.sample(MAX_EVALUATION_ROWS, random_state=RANDOM_STATE)
    sample = sample.reset_index(drop=True)

    generator = np.random.default_rng(RANDOM_STATE)
    masked = sample.copy()
    hidden = {}
    for column in columns:
        observed = np.flatnonzero(sample[column].notna().to_numpy())
        if len(observed) < 10:
            continue
        count = max(1, int(len(observed) * EVALUATION_FRACTION))
        chosen = generator.choice(observed, size=count, replace=False)
        hidden[column] = (chosen, sample[column].to_numpy()[chosen])
        masked.loc[chosen, column] = np.nan

    if len(hidden) == 0:
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imputed = create_missforest(method, categorical_names).fit_transform(masked)
    except Exception as error:
        log(f"{method} failed during the comparison: {error}")
        return None

    errors = []
    for column, (chosen, real) in hidden.items():
        predicted = imputed[column].to_numpy()[chosen]
        if column in categorical_names:
            errors.append(float(np.mean(np.rint(predicted) != real)))
        else:
            spread = sample[column].std()
            if np.isnan(spread) or spread == 0:
                spread = 1.0
            errors.append(float(np.sqrt(np.mean((predicted - real) ** 2)) / spread))
    return float(np.mean(errors))


def decode_missforest(data, imputed, categories, columns):
    """Puts the values imputed by MissForest back in the dataset.

    Only the null values are replaced. Categorical variables are changed
    from their codes to their original categories.

    Args:
        data (pd.DataFrame): Dataset with null values.
        imputed (pd.DataFrame): Numeric dataset returned by MissForest.
        categories (dict): Categories of each categorical variable.
        columns (list[str]): Variables that were imputed.

    Returns:
        pd.DataFrame: Dataset with the null values imputed.
    """

    imputed = imputed.copy()
    imputed.index = data.index
    for column in columns:
        if column in categories:
            uniques = categories[column].to_numpy()
            codes = np.rint(imputed[column].to_numpy(dtype=float))
            codes = np.clip(codes, 0, len(uniques) - 1).astype(int)
            values = pd.Series(uniques[codes], index=data.index)
            data[column] = data[column].where(data[column].notna(), values)
        else:
            data[column] = data[column].fillna(imputed[column])
    return data


def impute_multivariate(data, columns, details=None):
    """Imputes the variables with many null values using MissForest.

    Several MissForest configurations are compared hiding known values and
    measuring the error. The best one imputes the real null values.

    Args:
        data (pd.DataFrame): Dataset.
        columns (list[str]): Variables with more than 5% of null values.
        details (dict, optional): The variables, the error of each
            configuration and the best one are saved in it.

    Returns:
        pd.DataFrame: Dataset with those variables imputed.
    """

    if len(columns) == 0:
        return data
    if details is None:
        details = {}
    details["columns"] = list(columns)

    log("--- Multivariate imputation (variables with more than 5% of null values)")

    log(f"Variables to impute: {columns}")

    frame, categories = encode_for_missforest(data)
    categorical_names = list(categories.keys())

    scores = {}
    best_method = None
    best_score = None
    for method in MISSFOREST_METHODS:
        log(f"Evaluating {method} (hiding 10% of the known values)...")
        score = evaluate_missforest(frame, columns, categorical_names, method)
        scores[method] = score
        if score is None:
            continue
        if best_score is None or score < best_score:
            best_score = score
            best_method = method

    details["scores"] = dict(scores)
    for method, score in scores.items():
        if score is None:
            log(f"{method}: no result")
        else:
            log(f"{method}: mean imputation error = {score:.4f}")

    if best_method is None:
        log("MissForest could not be evaluated. The remaining nulls are filled with median/mode.")
        return data

    log(f"Best multivariate method: {best_method}")
    details["best"] = best_method
    log(f"Imputing the real null values with {best_method}...")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imputed = create_missforest(best_method, categorical_names).fit_transform(frame.copy())
    except Exception as error:
        log(f"MissForest failed: {error}. The remaining nulls are filled with median/mode.")
        return data

    data = decode_missforest(data, imputed, categories, columns)
    log("Multivariate imputation completed.")
    return data


def fill_remaining_nulls(data, filled_columns=None):
    """Safety net: fills any null value left with the median or the mode.

    Args:
        data (pd.DataFrame): Dataset.
        filled_columns (list, optional): The variables filled are added.

    Returns:
        pd.DataFrame: Dataset without null values.
    """

    numeric_columns = get_numeric_columns(data)
    for column in data.columns:
        if data[column].isnull().any():
            log(f"Variable '{column}' still had nulls. Filled with median/mode.")
            if filled_columns is not None:
                filled_columns.append(column)
            if column in numeric_columns:
                data[column] = fill_with_method(data[column], "median")
            else:
                data[column] = fill_with_method(data[column], "mode")
    return data
