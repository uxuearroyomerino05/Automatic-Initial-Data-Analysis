import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

from fields import (
    get_categorical_columns,
    get_numeric_columns,
    log,
    log_table,
    save_image,
    write_section,
)

SIGNIFICANCE_LEVEL = 0.05
MAX_CATEGORIES_CHI_SQUARE = 50
MAX_ANNOTATED_VARIABLES = 15
MAX_PAIRPLOT_VARIABLES = 8
MAX_PAIRPLOT_ROWS = 2000
MAX_HUE_CLASSES = 10


# ----------------------------------------------------------------------
# Step 3: initial analysis
# ----------------------------------------------------------------------
def initial_analysis(df):
    """Step 3: performs an initial analysis of the dataset.

    Looks at the number of variables, the initial format of each variable
    and the sample size. It also counts the missing values and saves a
    heatmap of the missing data.

    Args:
        df (pd.DataFrame): The dataset to analyze.

    Returns:
        tuple: A tuple containing:
            - num_variables (int): Number of variables in the dataset.
            - num_observations (int): Number of observations (sample size).
            - data_types (pd.Series): Initial format of each variable.
            - missing_values (pd.Series): Count of missing values per variable.
    """

    write_section("Step 3: initial analysis")

    num_variables = df.shape[1]
    log(f"Number of variables: {num_variables}")

    num_observations = df.shape[0]
    log(f"Sample size (number of observations): {num_observations}")

    data_types = df.dtypes.astype(str)
    log_table("Initial format of the variables:", data_types)

    missing_values = df.isnull().sum()
    log_table("Missing values per variable (before the cleaning):", missing_values)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=ax)
    ax.set_title("Missing Data Visualization")
    save_image(fig, "missing_data_heatmap.png")
    plt.close(fig)

    return num_variables, num_observations, data_types, missing_values


# ----------------------------------------------------------------------
# Chi-square and Cramer's V
# ----------------------------------------------------------------------
def bias_corrected_cramers_v(chi2, table):
    """Calculates the bias-corrected Cramer's V of a contingency table.

    Args:
        chi2 (float): Chi-square statistic of the table.
        table (pd.DataFrame): Contingency table.

    Returns:
        float: Bias-corrected Cramer's V between 0 and 1.
    """

    n = float(table.to_numpy().sum())
    if n < 2:
        return 0.0
    rows, columns = table.shape
    phi2 = chi2 / n
    phi2_corrected = max(0.0, phi2 - ((columns - 1) * (rows - 1)) / (n - 1))
    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    columns_corrected = columns - ((columns - 1) ** 2) / (n - 1)
    denominator = min(columns_corrected - 1, rows_corrected - 1)
    if denominator <= 0:
        return 0.0
    return float(np.sqrt(phi2_corrected / denominator))


def compute_association(series_a, series_b):
    """Computes the Chi-square test and Cramer's V between two variables.

    Rows where any of the two variables is null are ignored.

    Args:
        series_a (pd.Series): First categorical variable.
        series_b (pd.Series): Second categorical variable.

    Returns:
        dict or None: Dictionary with 'chi2', 'p_value', 'dof', 'significant'
            and 'cramers_v', or None if the test cannot be done.
    """

    pair = pd.concat([series_a.rename("a"), series_b.rename("b")], axis=1).dropna()
    if len(pair) < 5:
        return None
    table = pd.crosstab(pair["a"], pair["b"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2, p_value, dof, _ = chi2_contingency(table)
    return {
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "significant": bool(p_value < SIGNIFICANCE_LEVEL),
        "cramers_v": bias_corrected_cramers_v(chi2, table),
    }


# ----------------------------------------------------------------------
# Step 7: correlation analysis and statistical graphs
# ----------------------------------------------------------------------
def select_categorical_for_chi_square(data, model_type, target_variable):
    """Selects the variables used in the Chi-square test.

    They are the categorical and boolean variables. The target (or the
    reference variable) is also included when it is a class, even if it is
    stored as a number. Variables with too many categories are skipped.

    Args:
        data (pd.DataFrame): Dataset.
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.

    Returns:
        list[str]: Names of the selected variables.
    """

    candidates = get_categorical_columns(data)
    for column in data.columns:
        if pd.api.types.is_bool_dtype(data[column]):
            candidates.append(column)
    if target_variable is not None and model_type != "regression":
        if target_variable not in candidates:
            candidates.append(target_variable)

    selected = []
    for column in data.columns:
        if column not in candidates:
            continue
        if data[column].nunique() > MAX_CATEGORIES_CHI_SQUARE:
            log(f"'{column}' has more than {MAX_CATEGORIES_CHI_SQUARE} categories. It is skipped in the Chi-square test.")
            continue
        selected.append(column)
    return selected


def build_numeric_frame(data):
    """Builds a DataFrame with the numeric and boolean variables as numbers.

    Args:
        data (pd.DataFrame): Dataset.

    Returns:
        pd.DataFrame: Numeric variables (booleans are converted to 0/1).
    """

    columns = {}
    for column in data.columns:
        if pd.api.types.is_bool_dtype(data[column]):
            columns[column] = data[column].astype(int)
        elif pd.api.types.is_numeric_dtype(data[column]):
            columns[column] = data[column].astype(float)
    return pd.DataFrame(columns, index=data.index)


def select_pairplot_variables(correlation_matrix, target_variable):
    """Chooses the variables shown in the pairplot.

    If there are too many variables the ones most related with the target
    (or with the rest of variables when there is no numeric target) are kept.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix.
        target_variable (str or None): Target or reference variable.

    Returns:
        list[str]: Names of the variables for the pairplot.
    """

    columns = list(correlation_matrix.columns)
    if len(columns) <= MAX_PAIRPLOT_VARIABLES:
        return columns

    absolute = correlation_matrix.abs().fillna(0.0)
    if target_variable in columns:
        scores = absolute[target_variable].drop(target_variable)
        scores = scores.sort_values(ascending=False)
        selected = list(scores.index[: MAX_PAIRPLOT_VARIABLES - 1])
        selected.append(target_variable)
        return selected

    scores = absolute.mean(axis=1).sort_values(ascending=False)
    return list(scores.index[:MAX_PAIRPLOT_VARIABLES])


def statistical_analysis(data, model_type, target_variable):
    """Step 7: correlation analysis and statistical graphs.

    Performs the Chi-square test and the bias-corrected Cramer's V for the
    categorical variables, and draws the correlation matrix (heatmap) and
    the pairplot of the numerical variables. All the results are written in
    the report and the graphs are saved in the results folder.

    Args:
        data (pd.DataFrame): Dataset without the discarded variables.
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.

    Returns:
        tuple: A tuple containing:
            - chi_square_results (dict): Keys are (col1, col2) tuples and
              values are dicts with 'chi2', 'p_value', 'dof', 'significant'
              and 'cramers_v'.
            - correlation_matrix (pd.DataFrame or None): Correlation matrix
              of the numerical variables.
    """

    write_section("Step 7: correlation analysis and statistical graphs")

    # --- Chi-square test and Cramer's V
    categorical_columns = select_categorical_for_chi_square(data, model_type, target_variable)
    chi_square_results = {}
    for i in range(len(categorical_columns)):
        for j in range(i + 1, len(categorical_columns)):
            col1 = categorical_columns[i]
            col2 = categorical_columns[j]
            result = compute_association(data[col1], data[col2])
            if result is not None:
                chi_square_results[(col1, col2)] = result

    if len(chi_square_results) > 0:
        log("Chi-square test and bias-corrected Cramer's V:")
        for (col1, col2), result in chi_square_results.items():
            log(
                f"  {col1} vs {col2}: chi2={result['chi2']:.4f}, "
                f"p_value={result['p_value']:.4f}, dof={result['dof']}, "
                f"significant={result['significant']}, V={result['cramers_v']:.4f}"
            )
        save_cramers_v_heatmap(categorical_columns, chi_square_results)
    else:
        log("No categorical variable pairs found for the Chi-square test.")

    # --- Correlation matrix and pairplot
    numeric_frame = build_numeric_frame(data)
    correlation_matrix = None
    if numeric_frame.shape[1] >= 2:
        correlation_matrix = numeric_frame.corr()
        log_table("Correlation matrix:", correlation_matrix)
        save_correlation_heatmap(correlation_matrix)
        save_pairplot(data, numeric_frame, correlation_matrix, model_type, target_variable)
    else:
        log("Not enough numerical variables for the correlation matrix and the pairplot.")

    return chi_square_results, correlation_matrix


def save_cramers_v_heatmap(categorical_columns, chi_square_results):
    """Saves a heatmap with the Cramer's V of every pair of variables.

    Args:
        categorical_columns (list[str]): Variables used in the test.
        chi_square_results (dict): Results of the Chi-square tests.
    """

    matrix = pd.DataFrame(0.0, index=categorical_columns, columns=categorical_columns)
    for column in categorical_columns:
        matrix.loc[column, column] = 1.0
    for (col1, col2), result in chi_square_results.items():
        matrix.loc[col1, col2] = result["cramers_v"]
        matrix.loc[col2, col1] = result["cramers_v"]

    size = max(6, min(20, 0.7 * len(categorical_columns)))
    fig, ax = plt.subplots(figsize=(size + 2, size))
    annotate = len(categorical_columns) <= MAX_ANNOTATED_VARIABLES
    sns.heatmap(matrix, annot=annotate, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set_title("Bias-corrected Cramer's V")
    save_image(fig, "cramers_v_heatmap.png")
    plt.close(fig)


def save_correlation_heatmap(correlation_matrix):
    """Saves the heatmap of the correlation matrix.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix.
    """

    count = correlation_matrix.shape[0]
    size = max(6, min(24, 0.6 * count))
    fig, ax = plt.subplots(figsize=(size + 2, size))
    annotate = count <= MAX_ANNOTATED_VARIABLES
    sns.heatmap(correlation_matrix, annot=annotate, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix")
    save_image(fig, "correlation_heatmap.png")
    plt.close(fig)


def save_pairplot(data, numeric_frame, correlation_matrix, model_type, target_variable):
    """Saves the pairplot of the numerical variables.

    When the dataset is big only a sample of the rows is drawn and when
    there are many variables only the most related ones are shown. For
    classification the points are coloured by class.

    Args:
        data (pd.DataFrame): Dataset.
        numeric_frame (pd.DataFrame): Numeric variables of the dataset.
        correlation_matrix (pd.DataFrame): Correlation matrix.
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.
    """

    variables = select_pairplot_variables(correlation_matrix, target_variable)
    if len(variables) < len(correlation_matrix.columns):
        log(f"The pairplot shows only {len(variables)} of {len(correlation_matrix.columns)} numerical variables.")

    plot_data = numeric_frame[variables].copy()
    hue = None
    if model_type == "classification" and target_variable is not None:
        if data[target_variable].nunique() <= MAX_HUE_CLASSES:
            plot_data["class"] = data[target_variable].astype(str)
            hue = "class"
            plot_variables = []
            for variable in variables:
                if variable != target_variable:
                    plot_variables.append(variable)
            variables = plot_variables

    if len(plot_data) > MAX_PAIRPLOT_ROWS:
        plot_data = plot_data.sample(MAX_PAIRPLOT_ROWS, random_state=42)

    if len(variables) < 2:
        log("Not enough variables for the pairplot.")
        return

    pairplot = sns.pairplot(
        plot_data,
        vars=variables,
        hue=hue,
        diag_kind="hist",
        plot_kws={"s": 12, "alpha": 0.6},
    )
    save_image(pairplot.figure, "pairplot.png")
    plt.close(pairplot.figure)
