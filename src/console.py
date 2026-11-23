import os

from fields import DATASETS_FOLDER

MAX_VALUES_SHOWN = 30
DATA_TYPES = ["int", "float", "str", "bool", "datetime"]


def ask_yes_no(question):
    """Asks a yes/no question until a valid answer is given.

    Args:
        question (str): Question shown to the user.

    Returns:
        bool: True for 'yes' and False for 'no'.
    """

    while True:
        answer = input(f"{question} (yes, no): ").strip().lower()
        if answer == "yes":
            return True
        if answer == "no":
            return False
        print("Invalid input. Please answer 'yes' or 'no'.")


# ----------------------------------------------------------------------
# Step 1: dataset
# ----------------------------------------------------------------------
def ask_dataset():
    """Asks the user to select a CSV dataset from the datasets folder.

    Lists all CSV files found in the 'datasets' folder and prompts the
    user to choose one by its name, including the extension.

    Returns:
        str: Path to the selected CSV file, or None if the folder does not
            exist or contains no CSV files.
    """

    print("The dataset chosen has to be in the datasets folder. If not, add it.")

    if not os.path.exists(DATASETS_FOLDER):
        print(f"Folder '{DATASETS_FOLDER}' not found.")
        return None

    dataset_availables = []
    for file_name in sorted(os.listdir(DATASETS_FOLDER)):
        if file_name.lower().endswith(".csv"):
            dataset_availables.append(file_name)

    if len(dataset_availables) == 0:
        print("No CSV files found in the datasets folder.")
        return None

    print(f"Available datasets: {dataset_availables}")
    while True:
        dataset_name = input("Which dataset do you want to use (name with the extension)? ").strip()
        if dataset_name in dataset_availables:
            return os.path.join(DATASETS_FOLDER, dataset_name)
        print("Invalid input. That dataset is not in the folder.")


# ----------------------------------------------------------------------
# Step 4: data cleaning
# ----------------------------------------------------------------------
def show_full_data(data):
    """Prints the complete dataset.

    Args:
        data (pd.DataFrame): Dataset to show.
    """

    print(data.to_string())


def show_categories(data):
    """Prints the values (categories) that each variable contains.

    For every variable the most frequent values are shown with their
    counts. Null values are included in the count.

    Args:
        data (pd.DataFrame): Dataset to inspect.
    """

    for column in data.columns:
        counts = data[column].value_counts(dropna=False)
        print(f"--- {column} ({len(counts)} different values)")
        print(counts.head(MAX_VALUES_SHOWN).to_string())
        if len(counts) > MAX_VALUES_SHOWN:
            print(f"... {len(counts) - MAX_VALUES_SHOWN} more values not shown")


def ask_special_na_values(data):
    """Asks the user for the strings used as null values in the dataset.

    While asking, the user can view the complete data or the categories of
    each variable to find those values. The user finishes with 'stop'.

    Args:
        data (pd.DataFrame): Dataset, only used to be shown to the user.

    Returns:
        list[str]: Special null values provided by the user. Empty if the
            user gave none.
    """

    print("Tell me the special NA values that the dataset contains.")
    print("If you give none, the most common null values will be used.")
    print("Commands: 'data' shows the complete data, 'categories' shows the")
    print("categories of each variable and 'stop' finishes.")
    special_na_list = []
    while True:
        answer = input("The special NA (the string or a command): ")
        if answer == "stop":
            return special_na_list
        if answer == "data":
            show_full_data(data)
        elif answer == "categories":
            show_categories(data)
        elif answer.strip() != "":
            special_na_list.append(answer)


def ask_variable_data_type(variable_name, suggested_type):
    """Asks the user for the data type of a given variable.

    Prompts until a valid type is entered. Leaving the answer empty keeps
    the suggested type.

    Args:
        variable_name (str): Name of the variable being typed.
        suggested_type (str): Type detected automatically.

    Returns:
        str: One of 'int', 'float', 'str', 'bool' or 'datetime'.
    """

    while True:
        data_type = input(
            f"Data type of '{variable_name}'? (int, float, str, bool, datetime) "
            f"[Enter = {suggested_type}]: "
        ).strip().lower()
        if data_type == "":
            return suggested_type
        if data_type in DATA_TYPES:
            return data_type
        print("Invalid input. Please enter 'int', 'float', 'str', 'bool' or 'datetime'.")


# ----------------------------------------------------------------------
# Step 6: target variable and discarded variables
# ----------------------------------------------------------------------
def ask_model_type():
    """Asks the user to select the type of model to apply.

    Prompts until a valid option is entered.

    Returns:
        str: One of 'classification', 'regression' or 'clustering'.
    """

    while True:
        model_type = input("Which is the model type? (classification, regression or clustering): ").strip().lower()
        if model_type in ["classification", "regression", "clustering"]:
            return model_type
        print("Invalid input. That model type is not implemented.")


def ask_target_variable(valid_variables):
    """Asks the user to select the variable to predict.

    Args:
        valid_variables (list[str]): Variables that can be used as target.

    Returns:
        str: Name of the selected target variable.
    """

    while True:
        print(f"Variables that can be the target: {valid_variables}")
        target = input("Which is the target variable? ").strip()
        if target in valid_variables:
            return target
        print("Invalid input. That variable cannot be used as target.")


def ask_reference_variable(valid_variables):
    """Asks whether a reference variable exists and which one it is.

    Used for clustering evaluation. If the user has no reference variable,
    only the internal metrics will be used.

    Args:
        valid_variables (list[str]): Variables that can be the reference.

    Returns:
        str or None: Name of the reference variable, or None if not given.
    """

    if not ask_yes_no("Do you have a reference variable (real groups) to evaluate the clusters?"):
        return None

    while True:
        print(f"Variables that can be the reference: {valid_variables}")
        reference = input("Which is the reference variable? ").strip()
        if reference in valid_variables:
            return reference
        print("Invalid input. That variable cannot be used as reference.")


def ask_variables_removed(variables):
    """Asks the user which variables to discard before the analysis.

    The user writes one variable name each time and leaves it empty to stop.

    Args:
        variables (list[str]): Variables that can be discarded (the target
            is not included).

    Returns:
        list[str]: Names of the variables to discard.
    """

    print("Variables to discard before the statistical analysis.")
    print(f"Variables: {variables}")
    print("Write the name of one variable each time, leave it empty to stop.")
    removed = []
    while True:
        name = input("Variable to discard: ").strip()
        if name == "":
            return removed
        if name not in variables:
            print("Invalid input. That variable is not available.")
        elif name in removed:
            print("That variable was already selected.")
        else:
            removed.append(name)


# ----------------------------------------------------------------------
# Step 8: predictor selection
# ----------------------------------------------------------------------
def ask_predictor_selection_method():
    """Asks how the predictive variables are going to be selected.

    Returns:
        str: 'backward' to use the backward elimination method
            automatically, or 'manual' to choose the variables on the console.
    """

    print("Predictive variables selection:")
    print("  backward -> automatic, backward elimination method (p-value 0.05)")
    print("  manual   -> you choose on the console the variables to use or to remove")
    while True:
        answer = input("Which method do you want? (backward, manual): ").strip().lower()
        if answer in ["backward", "manual"]:
            return answer
        print("Invalid input. Please enter 'backward' or 'manual'.")


def ask_manual_selection_mode():
    """Asks whether the user writes the variables to use or to remove.

    Returns:
        str: 'use' or 'remove'.
    """

    while True:
        answer = input("Do you want to write the variables to use or to remove? (use, remove): ").strip().lower()
        if answer in ["use", "remove"]:
            return answer
        print("Invalid input. Please enter 'use' or 'remove'.")


def ask_variable_names(variables, action):
    """Asks the user for variable names, one each time.

    The user leaves the answer empty to stop.

    Args:
        variables (list[str]): Variables that can be chosen.
        action (str): Word shown in the prompt, 'use' or 'remove'.

    Returns:
        list[str]: Names of the chosen variables (can be empty).
    """

    print(f"Variables: {variables}")
    print(f"Write the name of one variable to {action} each time, leave it empty to stop.")
    chosen = []
    counter = 1
    while True:
        name = input(f"Variable to {action} {counter}: ").strip()
        if name == "":
            return chosen
        if name not in variables:
            print("Invalid input. That variable is not available.")
        elif name in chosen:
            print("That variable was already selected.")
        else:
            chosen.append(name)
            counter = counter + 1


# ----------------------------------------------------------------------
# Step 10: clustering
# ----------------------------------------------------------------------
def ask_continue_clustering(hopkins_value):
    """Asks whether to continue when the data has no clustering tendency.

    Args:
        hopkins_value (float): Value of the Hopkins statistic.

    Returns:
        bool: True if the user wants to continue with the clustering.
    """

    print(f"The Hopkins statistic is {hopkins_value:.3f}: the data has no clear clustering tendency.")
    return ask_yes_no("Do you want to continue with the clustering anyway?")
