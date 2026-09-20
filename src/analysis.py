import configparser
import os

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

from fields import save_image, write_document

#Initial analysis
def initial_analysis(df):
    """Performs an initial analysis of the dataset.

    Calculates the number of variables, observations, data types and
    missing values. Also generates and saves a heatmap of missing data.

    Args:
        df (pd.DataFrame): The dataset to analyze.

    Returns:
        tuple: A tuple containing:
            - num_variables (int): Number of variables in the dataset.
            - num_observations (int): Number of observations.
            - data_types (pd.Series): Data types of each variable.
            - missing_values (pd.Series): Count of missing values per variable.
    """
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    FOLDER_PATH = config.get("PATHS", "path_folder")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "********************************************")
    write_document(REPORT_FILE, "Performing initial analysis of the dataset...")

    #Number of variables
    num_variables = df.shape[1]
    write_document(REPORT_FILE, f"Number of variables: {num_variables}")

    #Number of observations
    num_observations = df.shape[0]
    write_document(REPORT_FILE, f"Number of observations: {num_observations}")

    #Data types of variables
    data_types = df.dtypes
    write_document(REPORT_FILE, "Data types of variables:")
    write_document(REPORT_FILE, data_types.to_string())

    #Missing values for each variable
    missing_values = df.isnull().sum()
    write_document(REPORT_FILE, "Missing values per variable:")
    write_document(REPORT_FILE, missing_values.to_string())

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', ax=ax)
    plt.title('Missing Data Visualization')
    save_image(fig, 'missing_data_heatmap.png', FOLDER_PATH)
    plt.close(fig)

    return num_variables, num_observations, data_types, missing_values

#Autocorrelation and stadistical graph analysis
def autocorrelation_and_statistical_graph_analysis(data):
    """Performs correlation and statistical graph analysis on the full dataset.

    Called before preprocessing, so all variables are analyzed together
    without separating features from target. For categorical variables,
    computes the Chi-square test and bias-corrected Cramer's V for each pair.
    For numerical variables, generates a correlation heatmap and a pairplot.

    Args:
        data (pd.DataFrame): The full dataset before preprocessing.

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
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    FOLDER_PATH = config.get("PATHS", "path_folder")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "********************************************")
    write_document(REPORT_FILE, "Performing autocorrelation and statistical graph analysis...")

    categorical_cols = [
        col for col in data.columns
        if not pd.api.types.is_numeric_dtype(data[col])
        and not pd.api.types.is_bool_dtype(data[col])
        and not pd.api.types.is_datetime64_any_dtype(data[col])
    ]
    numerical_cols = [
        col for col in data.columns
        if pd.api.types.is_numeric_dtype(data[col])
        and not pd.api.types.is_bool_dtype(data[col])
    ]

    # --- Chi-square + Cramer's V for all pairs of categorical variables
    write_document(REPORT_FILE, "Chi-square test and bias-corrected Cramer's V for categorical variables.")
    chi_square_results = {}
    v_cramer_results = {}

    for i, col1 in enumerate(categorical_cols):
        for col2 in categorical_cols[i+1:]:
            # Drop rows where either column is null for this pair
            pair_data = data[[col1, col2]].dropna()
            if len(pair_data) < 5:
                continue
            contingency_table = pd.crosstab(pair_data[col1], pair_data[col2])
            chi2, p_value, dof, _ = chi2_contingency(contingency_table)
            chi_square_results[(col1, col2)] = {
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'significant': p_value < 0.05
            }
            # Bias-corrected Cramer's V
            n = len(pair_data)
            k = min(pair_data[col1].nunique(), pair_data[col2].nunique())
            phi2 = chi2 / n
            phi2_corrected = max(0, phi2 - (k - 1) / (n - 1))
            k_corrected = k - (k - 1) ** 2 / (n - 1)
            v_cramer_results[(col1, col2)] = (
                np.sqrt(phi2_corrected / (k_corrected - 1)) if k_corrected > 1 else 0.0
            )

    if chi_square_results:
        write_document(REPORT_FILE, "Chi-square test results:")
        for (col1, col2), res in chi_square_results.items():
            write_document(REPORT_FILE,
                f"  {col1} vs {col2}: chi2={res['chi2']:.4f}, "
                f"p_value={res['p_value']:.4f}, dof={res['dof']}, "
                f"significant={res['significant']}")
        write_document(REPORT_FILE, "Bias-corrected Cramer's V:")
        for (col1, col2), v in v_cramer_results.items():
            write_document(REPORT_FILE, f"  {col1} vs {col2}: V={v:.4f}")
    else:
        write_document(REPORT_FILE, "No categorical variable pairs found for Chi-square analysis.")

    # --- Correlation matrix + pairplot for numerical variables
    write_document(REPORT_FILE, "Correlation matrix and pairplot for numerical variables.")
    df_num = data[numerical_cols].copy()

    if len(numerical_cols) >= 2:
        correlation_matrix = df_num.corr()
        write_document(REPORT_FILE, "Correlation matrix:")
        write_document(REPORT_FILE, correlation_matrix.to_string())

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', ax=ax)
        ax.set_title('Correlation Matrix')
        save_image(fig, 'correlation_heatmap.png', FOLDER_PATH)
        plt.close(fig)

        pairplot = sns.pairplot(df_num)
        save_image(pairplot.figure, 'pairplot.png', FOLDER_PATH)
        plt.close(pairplot.figure)
    else:
        write_document(REPORT_FILE, "Not enough numerical variables for correlation matrix.")
        correlation_matrix = None

    return chi_square_results, v_cramer_results, correlation_matrix