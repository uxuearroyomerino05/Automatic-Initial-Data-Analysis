import matplotlib

matplotlib.use("Agg")

import os
import sys

from analysis import initial_analysis, statistical_analysis
from cleaning import COMMON_NA_VALUES, clean_data, mark_null_values, suggest_data_types
from console import (
    ask_continue_clustering,
    ask_dataset,
    ask_manual_selection_mode,
    ask_model_type,
    ask_predictor_selection_method,
    ask_reference_variable,
    ask_special_na_values,
    ask_target_variable,
    ask_variable_data_type,
    ask_variable_names,
    ask_variables_removed,
)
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
    get_valid_targets,
    prepare_data_for_models,
    remove_outliers,
)
from selection import save_selected_data, select_predictors
from serving import save_best_model


def main():
    """Runs the whole analysis on the console (the app is in app.py).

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
    special_values = ask_special_na_values(data)
    general_na_values = COMMON_NA_VALUES
    if len(special_values) > 0:
        general_na_values = special_values
    marked = mark_null_values(data, general_na_values, {})
    suggested = suggest_data_types(marked)
    chosen_types = {}
    for column in data.columns:
        chosen_types[column] = ask_variable_data_type(column, suggested[column])
    data, variable_types, _ = clean_data(data, general_na_values, {}, chosen_types)

    # 5--------- Null values handling
    data, variable_types, _ = handle_null_values(data, variable_types)

    # 6--------- Target variable and discarded variables
    model_type = ask_model_type()
    valid_targets = get_valid_targets(data, model_type)
    target_variable = None
    if model_type == "clustering":
        if len(valid_targets) > 0:
            target_variable = ask_reference_variable(valid_targets)
    else:
        if len(valid_targets) == 0:
            sys.exit(f"There is no variable that can be the target of a {model_type} problem.")
        target_variable = ask_target_variable(valid_targets)
    available = []
    for column in data.columns:
        if column != target_variable:
            available.append(column)
    discarded = ask_variables_removed(available)
    data, model_type, target_variable, _ = define_target_and_discard(
        data, model_type, target_variable, discarded
    )

    # 7--------- Correlation analysis, statistical graphs and outliers
    statistical_analysis(data, model_type, target_variable)
    data_encoded, origins = build_encoded_copy(data, model_type, target_variable)
    data, data_encoded, _ = remove_outliers(data, data_encoded)

    # 8--------- Predictive variables selection
    method = ask_predictor_selection_method()
    manual_mode = "use"
    manual_variables = []
    if method == "manual" or target_variable is None:
        candidates = []
        for column in data.columns:
            if column != target_variable:
                candidates.append(column)
        manual_mode = ask_manual_selection_mode()
        manual_variables = ask_variable_names(candidates, manual_mode)
    predictors, _ = select_predictors(
        data, data_encoded, origins, model_type, target_variable, method, manual_mode, manual_variables
    )
    data = save_selected_data(data, predictors, target_variable)

    # 9--------- Data preparation for the models
    prepared = prepare_data_for_models(data, predictors, target_variable, model_type)

    # 10 and 11--------- Models creation and comparison
    result = create_and_compare_models(prepared, ask_continue_clustering)
    if result is not None:
        save_best_model(os.path.basename(dataset_path), prepared, result)

    # 12--------- Interpretability
    if result is not None:
        interpret_model(prepared, result)

    # 13--------- Report document
    write_section("Step 13: report")
    log(f"The report, the graphs and the csv are in: {folder_path}")
    log(f"Report document: {report_file}")


if __name__ == "__main__":
    main()
