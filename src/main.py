import matplotlib

matplotlib.use("Agg")

import sys

from analysis import initial_analysis, statistical_analysis
from cleaning import clean_data
from console import ask_dataset
from fields import (
    get_output_paths,
    log,
    read_csv,
    setup_output_folder,
    write_section,
)
from imputation import handle_null_values
from interpretability import interpret_model
from models import create_and_compare_models
from preprocessing import (
    build_encoded_copy,
    define_target_and_discard,
    prepare_data_for_models,
    remove_outliers,
)
from selection import save_selected_data, select_predictors


def main():
    """Runs the whole analysis, from the CSV file to the final report.

    The steps are:
        1. Give a file.                      8. Predictive variables selection.
        2. Read the CSV.                     9. Data preparation for the models.
        3. Initial analysis.                10. Models creation.
        4. Data cleaning.                   11. Models comparison.
        5. Null values handling.            12. Interpretability (SHAP).
        6. Target variable definition.      13. Report document.
        7. Correlation analysis, graphs
           and outliers.
    """

    # 1--------- Give the dataset
    print("1--------- Give the dataset")
    dataset_path = ask_dataset()
    if dataset_path is None:
        sys.exit("No dataset available.")

    # 2--------- Read the csv and create the results folder (step 13 folder)
    print("2--------- Read the csv")
    data = read_csv(dataset_path)
    if data is None:
        sys.exit("The dataset could not be read.")
    folder_path, report_file = setup_output_folder(dataset_path)
    log(f"The dataset was read: {data.shape[0]} rows and {data.shape[1]} columns.")

    # 3--------- Initial analysis
    initial_analysis(data)

    # 4--------- Data cleaning
    data, variable_types = clean_data(data)

    # 5--------- Null values handling
    data, variable_types = handle_null_values(data, variable_types)

    # 6--------- Target variable and discarded variables
    data, model_type, target_variable, _ = define_target_and_discard(data)

    # 7--------- Correlation analysis, statistical graphs and outliers
    statistical_analysis(data, model_type, target_variable)
    data_encoded, origins = build_encoded_copy(data, model_type, target_variable)
    data, data_encoded = remove_outliers(data, data_encoded)

    # 8--------- Predictive variables selection
    predictors = select_predictors(data, data_encoded, origins, model_type, target_variable)
    data = save_selected_data(data, predictors, target_variable)

    # 9--------- Data preparation for the models
    prepared = prepare_data_for_models(data, predictors, target_variable, model_type)

    # 10 and 11--------- Models creation and comparison
    result = create_and_compare_models(prepared)

    # 12--------- Interpretability
    if result is not None:
        interpret_model(prepared, result)

    # 13--------- Report document
    write_section("Step 13: report")
    log(f"The report, the graphs and the csv are in: {folder_path}")
    log(f"Report document: {report_file}")


if __name__ == "__main__":
    main()
