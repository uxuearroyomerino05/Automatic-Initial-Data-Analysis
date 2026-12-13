import os
import warnings

import statsmodels.api as sm

from fields import get_output_paths, log, log_table, save_csv, write_section

P_VALUE_LIMIT = 0.05


# ----------------------------------------------------------------------
# Backward elimination
# ----------------------------------------------------------------------
def fit_logit(y, matrix):
    """Fits a logistic regression, trying a second optimizer if it fails.

    Args:
        y (pd.Series): Binary target.
        matrix (pd.DataFrame): Features with the constant.

    Returns:
        The fitted statsmodels result.
    """

    model = sm.Logit(y, matrix)
    try:
        return model.fit(disp=0, maxiter=200)
    except Exception:
        return model.fit(disp=0, maxiter=1000, method="bfgs")


def get_p_values(X, y, kind):
    """Fits the statistical model and returns the p-value of each variable.

    - regression: OLS.
    - binary: logistic regression.
    - multiclass: multinomial logistic regression. A variable receives its
      smallest p-value over the classes (it is useful if it is significant
      for at least one class).

    Args:
        X (pd.DataFrame): Standardized numeric features.
        y (pd.Series): Target.
        kind (str): 'regression', 'binary' or 'multiclass'.

    Returns:
        pd.Series: p-value of each variable (the constant is not included).
    """

    matrix = sm.add_constant(X, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "regression":
            p_values = sm.OLS(y, matrix).fit().pvalues
        elif kind == "binary":
            p_values = fit_logit(y, matrix).pvalues
        else:
            result = sm.MNLogit(y, matrix).fit(disp=0, maxiter=200)
            p_values = result.pvalues.min(axis=1)
    p_values = p_values.drop("const")
    return p_values.fillna(1.0)


def standardize(X):
    """Standardizes the variables (mean 0 and standard deviation 1).

    Args:
        X (pd.DataFrame): Numeric features.

    Returns:
        pd.DataFrame: Standardized features.
    """

    deviation = X.std(ddof=0)
    deviation = deviation.replace(0, 1.0)
    return (X - X.mean()) / deviation


def backward_elimination(X, y, kind, p_value_limit):
    """Selects variables with the backward elimination method.

    In each step the model is fitted with the remaining variables and the
    variable with the highest p-value is removed if it is above the limit.
    It stops when all the p-values are below the limit or only one variable
    is left.

    Args:
        X (pd.DataFrame): Encoded numeric features.
        y (pd.Series): Encoded target.
        kind (str): 'regression', 'binary' or 'multiclass'.
        p_value_limit (float): Maximum p-value allowed.

    Returns:
        tuple: (list of selected encoded columns, list of (removed column,
            p-value) in removal order, pd.Series with the last p-values,
            list with every step: dict with the 'p_values' of the fitted
            model and the 'removed' column, or None in the last step).
    """

    columns = []
    for column in X.columns:
        if X[column].nunique() > 1:
            columns.append(column)
        else:
            log(f"Column '{column}' is constant. Removed before the elimination.")

    removed = []
    history = []
    last_p_values = None
    while len(columns) > 1:
        scaled = standardize(X[columns])
        try:
            last_p_values = get_p_values(scaled, y, kind)
        except Exception as error:
            log(f"The model could not be fitted ({error}). The elimination stops here.")
            break

        worst_column = last_p_values.idxmax()
        worst_value = float(last_p_values.max())
        if worst_value <= p_value_limit:
            history.append({"p_values": last_p_values.copy(), "removed": None})
            break

        history.append({"p_values": last_p_values.copy(), "removed": worst_column})
        removed.append((worst_column, worst_value))
        columns.remove(worst_column)
        log(f"Removed '{worst_column}' (p-value = {worst_value:.4f}).")
    return columns, removed, last_p_values, history


# ----------------------------------------------------------------------
# Step 8
# ----------------------------------------------------------------------
def get_selection_kind(model_type, y):
    """Tells which statistical model backward elimination has to use.

    Args:
        model_type (str): 'classification', 'regression' or 'clustering'.
        y (pd.Series): Encoded target or reference variable.

    Returns:
        str: 'regression', 'binary' or 'multiclass'.
    """

    if model_type == "regression":
        return "regression"
    if y.nunique() == 2:
        return "binary"
    return "multiclass"


def select_manually(variables, mode, chosen):
    """Applies the manual selection of the predictors.

    The user decides to give the variables to use or the variables to
    remove. If nothing is given all the variables are used.

    Args:
        variables (list[str]): Variables that can be predictors.
        mode (str): 'use' or 'remove'.
        chosen (list[str]): Variables given by the user.

    Returns:
        list[str]: Selected predictive variables.
    """

    log(f"Variables to {mode}: {chosen}")
    if len(chosen) == 0:
        log("No variable was given. All the variables are used.")
        return list(variables)

    if mode == "use":
        predictors = []
        for variable in variables:
            if variable in chosen:
                predictors.append(variable)
        return predictors

    predictors = []
    for variable in variables:
        if variable not in chosen:
            predictors.append(variable)
    if len(predictors) == 0:
        log("All the variables were removed. All the variables are used instead.")
        return list(variables)
    return predictors


def select_predictors(data, data_encoded, origins, model_type, target_variable, method,
                      manual_mode="use", manual_variables=None):
    """Step 8: selects the predictive variables.

    The user decides between the automatic backward elimination method
    (p-value 0.05) or choosing the variables to use or to remove.
    Backward elimination uses the encoded copy of the dataset and needs a
    target; for a clustering without reference variable only the manual
    selection is possible.

    Args:
        data (pd.DataFrame): Dataset after removing the outliers.
        data_encoded (pd.DataFrame): Encoded copy of the dataset.
        origins (dict): Original variable of each encoded column.
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.
        method (str): 'backward' or 'manual'.
        manual_mode (str): 'use' or 'remove' (manual selection).
        manual_variables (list[str], optional): Variables given by the user
            in the manual selection.

    Returns:
        tuple: (list of selected predictive variables, dict with the
            details: 'method', 'history' (steps of the backward
            elimination), 'removed' and 'p_values').
    """

    write_section("Step 8: predictive variables selection")

    variables = []
    for column in data.columns:
        if column != target_variable:
            variables.append(column)

    if method == "backward" and target_variable is None:
        log("Backward elimination needs a target variable. The manual selection is used.")
        method = "manual"
    log(f"Selection method: {method}")
    details = {"method": method, "history": [], "removed": [], "p_values": None}

    if method == "manual":
        if manual_variables is None:
            manual_variables = []
        predictors = select_manually(variables, manual_mode, manual_variables)
        log(f"Predictors selected: {predictors}")
        return predictors, details

    log(f"p-value for the backward elimination: {P_VALUE_LIMIT}")
    y = data_encoded[target_variable]
    X = data_encoded.drop(columns=[target_variable])
    kind = get_selection_kind(model_type, y)
    selected_columns, removed, p_values, history = backward_elimination(X, y, kind, P_VALUE_LIMIT)
    details["history"] = history
    details["removed"] = removed
    details["p_values"] = p_values

    if len(removed) == 0:
        log("No variable was removed.")
    if p_values is not None:
        log_table("p-values of the last fitted model:", p_values.round(4))

    predictors = []
    for variable in variables:
        for column in selected_columns:
            if origins[column] == variable:
                predictors.append(variable)
                break
    log(f"Predictors selected: {predictors}")
    return predictors, details


def save_selected_data(data, predictors, target_variable):
    """Saves the dataset after applying step 8 in a CSV file.

    The file contains the selected predictors and the target (or the
    reference variable) after the cleaning, the imputation and the removal
    of outliers.

    Args:
        data (pd.DataFrame): Dataset after removing the outliers.
        predictors (list[str]): Selected predictive variables.
        target_variable (str or None): Target or reference variable.

    Returns:
        pd.DataFrame: The dataset that was saved.
    """

    columns = list(predictors)
    if target_variable is not None:
        columns.append(target_variable)
    selected = data[columns]
    folder_path, _ = get_output_paths()
    save_csv(selected, os.path.join(folder_path, "data_after_variable_selection.csv"))
    log(f"Dataset after the variable selection saved with shape {selected.shape}.")
    return selected
