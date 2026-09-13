import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

from fields import save_image

OUTPUT_FOLDER = ""

#Initial analysis
def initial_analysis(df, folder_name):
    """Performs an initial analysis of the dataset.

    Calculates the number of variables, observations, data types and
    missing values. Also generates and saves a heatmap of missing data.

    Args:
        df (pd.DataFrame): The dataset to analyze.
        folder_name (str): Name of the output subfolder where the heatmap
            will be saved.

    Returns:
        tuple: A tuple containing:
            - num_variables (int): Number of variables in the dataset.
            - num_observations (int): Number of observations.
            - data_types (pd.Series): Data types of each variable.
            - missing_values (pd.Series): Count of missing values per variable.
    """

    #Number of variables
    num_variables = df.shape[1]

    #Number of observations
    num_observations = df.shape[0]

    #Data types of variables
    data_types = df.dtypes

    #Missing values for each variable
    missing_values = df.isnull().sum()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', ax=ax)
    plt.title('Missing Data Visualization')
    save_image(fig, 'missing_data_heatmap.png', OUTPUT_FOLDER+folder_name)
    plt.close(fig)

    return num_variables, num_observations, data_types, missing_values

#Autocorrelation and stadistical graph analysis
def autocorrelation_and_statistical_graph_analysis(X, y, model_type, folder_name):
    """Performs correlation and statistical graph analysis.

    For categorical variables, computes the Chi-square test and the
    bias-corrected Cramer's V coefficient for each pair. For numerical
    variables, generates a correlation heatmap and a pairplot. The target
    variable is included in the analysis depending on the model type:
    for classification it is included in the categorical analysis, and for
    regression it is included in the numerical correlation matrix.

    Args:
        X (pd.DataFrame): Feature matrix, without the target variable.
        y (pd.Series): Target variable. Can be None for clustering.
        model_type (str): Type of model. One of 'classification',
            'regression' or 'clustering'.
        folder_name (str): Name of the output subfolder where the graphs
            will be saved.

    Returns:
        tuple: A tuple containing:
            - chi_square_results (dict): Chi-square test results for each
              pair of categorical variables. Keys are (col1, col2) tuples,
              values are dicts with 'chi2', 'p_value', 'dof' and 'significant'.
            - v_cramer_results (dict): Bias-corrected Cramer's V for each
              pair of categorical variables. Keys are (col1, col2) tuples.
            - correlation_matrix (pd.DataFrame): Correlation matrix of
              numerical variables.
    """
    
    categorical_variables = X.select_dtypes(include=['object', 'category']).columns
    numerical_variables = X.select_dtypes(
        include=['int64', 'float64', 'Int64', 'Float64']
    ).columns

    # ----------- For categorical variables: Chi-square + Cramer's V
    chi_square_results = {}
    v_cramer_results = {}

    # Columns to compare: all categoricals + target if classification
    if model_type == "classification" and y is not None:
        cols_to_compare = list(categorical_variables) + [y.name]
        df_analysis = X[categorical_variables].copy()
        df_analysis[y.name] = y.values
    else:
        cols_to_compare = list(categorical_variables)
        df_analysis = X[categorical_variables].copy()

    for col1 in cols_to_compare:
        for col2 in cols_to_compare:
            if col1 >= col2:
                continue
            contingency_table = pd.crosstab(df_analysis[col1], df_analysis[col2])
            chi2, p_value, dof, _ = chi2_contingency(contingency_table)
            chi_square_results[(col1, col2)] = {
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'significant': p_value < 0.05
            }
            # Cramer's V (bias-corrected)
            n = len(df_analysis)
            k = min(df_analysis[col1].nunique(), df_analysis[col2].nunique())
            phi2 = chi2 / n
            phi2_corrected = max(0, phi2 - (k - 1) / (n - 1))
            k_corrected = k - (k - 1) ** 2 / (n - 1)
            v_cramer_results[(col1, col2)] = (
                np.sqrt(phi2_corrected / (k_corrected - 1)) if k_corrected > 1 else 0.0
            )

    # ----------- For numerical variables: Correlation matrix
    if model_type == "regression" and y is not None:
        # Include target in the correlation matrix
        df_num = X[numerical_variables].copy()
        df_num[y.name] = y.values
    else:
        df_num = X[numerical_variables].copy()

    correlation_matrix = df_num.corr()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', ax=ax)
    ax.set_title('Correlation Matrix')
    save_image(fig, 'correlation_heatmap.png', OUTPUT_FOLDER + folder_name)
    plt.close(fig)

    # Pairplot
    pairplot = sns.pairplot(df_num)
    save_image(pairplot.figure, 'pairplot.png', OUTPUT_FOLDER + folder_name)
    plt.close(pairplot.figure)

    return chi_square_results, v_cramer_results, correlation_matrix