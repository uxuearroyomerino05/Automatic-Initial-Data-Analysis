import os

#Ask for the dataset
def ask_dataset():
    """Asks the user to select a CSV dataset from the datasets folder.

    Lists all CSV files found in the 'datasets' folder and prompts the
    user to choose one by name.

    Returns:
        str: Relative path to the selected CSV file, or None if the folder
            does not exist or contains no CSV files.
    """

    datasets_folder = "datasets"
    print("The dataset chosen has to be in the datasets folder. If not, add it.")

    # List all CSV files in the folder
    if not os.path.exists(datasets_folder):
        print(f"Folder '{datasets_folder}' not found.")
        return None

    dataset_availables = [
        f for f in os.listdir(datasets_folder) if f.endswith('.csv')
    ]

    if not dataset_availables:
        print("No CSV files found in the datasets folder.")
        return None

    print(f"Available datasets: {dataset_availables}")
    while True:
        dataset_name = input("Which dataset do you want to use? ")
        if dataset_name in dataset_availables:
            return os.path.join(datasets_folder, dataset_name)
        else:
            print("Invalid input. That dataset is not in the folder.")

#Ask for the model type
def ask_model_type():
    """Asks the user to select the type of model to apply.

    Prompts until a valid option is entered.

    Returns:
        str: One of 'classification', 'regression' or 'clustering'.
    """

    while True:
        model_type = input("Which is the model type? (classification, regression or clustering) ")
        if model_type in ["classification", "regression", "clustering"]:
            return model_type
        else:
            print("Invalid input. That model type is not implemented.")

#Ask for the target variable 
def ask_target_variable(variables):
    """Asks the user to select the target variable from the dataset.

    Displays the available variables and prompts until a valid one is chosen.

    Args:
        variables (list[str]): List of variable names in the dataset.

    Returns:
        str: Name of the selected target variable.
    """

    while True:
        print(f"Variables of the dataset: {variables}")
        target = input("Which is the target variable? ")
        if target in variables:
            return target
        else:
            print("Invalid input. That variable is not in the dataset.")

#Ask if reference value given or not, and if it given which
def ask_reference_variable(variables):
    """Asks the user whether a reference variable exists and which one it is.

    Used for clustering evaluation. If the user has no reference variable,
    internal metrics will be used instead.

    Args:
        variables (list[str]): List of variable names in the dataset.

    Returns:
        str or None: Name of the reference variable, or None if not provided.
    """

    while True: 
        reference_variable = input(f"Do you have the reference variable? (yes, no): ")
        if(reference_variable == 'yes' or reference_variable == 'no'):
            break

    if(reference_variable == 'yes'):
        while True:
            print(f"Variables of the dataset: {variables}")
            target = input("Which is the reference variable? ")
            if target in variables:
                return target
            else:
                print("Invalid input. That variable is not in the dataset.")
    else:
        return None

# Ask for special Na values
def ask_for_special_Na_Values():
    """Asks the user to enter any special strings used as null values.

    Prompts repeatedly until the user types 'stop'.

    Returns:
        list[str]: List of special null value strings provided by the user.
    """

    print("Tell me all the speacil NA values that contains the dataset and tell to stop if no more.")
    scpecial_NA_list = []
    while True:
            scpecial_NA = input("The special NA (the string or stop): ")
            if scpecial_NA == "stop":
                return scpecial_NA_list
            else:
                scpecial_NA_list.append(scpecial_NA)
    

#Ask for the data type of the variable
def ask_variable_data_type(variable_name):
    """Asks the user for the data type of a given variable.

    Prompts until a valid type is entered.

    Args:
        variable_name (str): Name of the variable being typed.

    Returns:
        str: One of 'int', 'float', 'str', 'bool' or 'datetime'.
    """

    while True:
        data_type = input(f"What is the data type of the variable '{variable_name}'? (int, float, str, bool, datetime): ")
        if data_type in ['int', 'float', 'str', 'bool', 'datetime']:
            return data_type
        else:
            print("Invalid input. Please enter 'int', 'float', 'str', 'bool', or 'datetime'.")

#Ask for which variables to remove
def ask_variables_removed(data, target):
    """Asks the user which variables to remove before the analysis.

    Iterates over all variables except the target and asks for each one.

    Args:
        data (pd.DataFrame): The full dataset.
        target (str): Name of the target variable, which is excluded
            from the selection.

    Returns:
        list[str]: List of variable names to remove.
    """

    variables_removed = []
    variables_available = data.columns.drop(target)
    for variable in variables_available:
        while True:
            removed = input(f"Do you have the want to remove the variable {variable}? (yes, no): ")
            if(removed == 'yes' or removed == 'no'):
                break
        if(removed):
            variables_removed.append(variable)

    return variables_removed

#Ask for the predictive variables
def ask_variables_predictive(data, target):
    """Asks the user which variables to use as predictors.

    Iterates over all variables except the target and asks for each one.

    Args:
        data (pd.DataFrame): The full dataset.
        target (str): Name of the target variable, which is excluded
            from the selection.

    Returns:
        list[str]: List of variable names selected as predictors.
    """

    variables_predictive= []
    
    variables_available = data.columns.drop(target)
    for variable in variables_available:
        while True:
            removed = input(f"Do you have the want to use the variable {variable} for predicting? (yes, no): ")
            if(removed == 'yes' or removed == 'no'):
                break
        if(removed == 'yes'):
            variables_predictive.append(variable)
    
    return variables_predictive

# Ask if use the automatic selection of predictive values or manual selection

def ask_method_predictive_selection():
    """Asks the user whether to use backward stepwise selection or manual selection.

    Returns:
        bool: True if backward stepwise selection, False if manual.
    """

    while True:
        answer = input("Do you want to select the predictive variables by the Backward stepwise selection? If no they will be imputed manually (yes, no): ")
        if(answer == 'yes'):
            return True
        if(answer == 'no'):
            return False