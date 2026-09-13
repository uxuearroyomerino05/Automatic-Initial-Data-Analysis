
from classification import compare_dataframes_classification
from clustering import compare_dataframes_clustering
from regression import compare_dataframes_regression

def compare_dataframes(model_type, X_train1, X_train2, y_train1=None, y_train2=None,  X_test = None, y_test = None, target_variable=None):
    """Compares two training sets using the appropriate model for the task.

    Dispatches to the correct comparison function based on model_type.

    Args:
        model_type (str): One of 'classification', 'regression' or 'clustering'.
        X_train1 (pd.DataFrame): Features of the first training set.
        X_train2 (pd.DataFrame): Features of the second training set.
        y_train1 (pd.Series, optional): Labels of the first training set.
        y_train2 (pd.Series, optional): Labels of the second training set.
        X_test (pd.DataFrame, optional): Test features for supervised tasks.
        y_test (pd.Series, optional): Test labels for supervised tasks.
        target_variable (str, optional): Reference variable name for clustering.

    Returns:
        tuple or pd.DataFrame: Best training set as (X_train, y_train) for
            supervised tasks, or best DataFrame for clustering. None if equal.
    """
    
    #Classification
    if model_type == "classification":
        return compare_dataframes_classification(X_train1, y_train1, X_train2, y_train2, X_test, y_test)
    #Regression
    elif model_type == "regression":
        if(X_test is not None):
            return compare_dataframes_regression(X_train1, y_train1, X_train2, y_train2, X_test, y_test)
    #Clustering
    else:
        return compare_dataframes_clustering(X_train1, X_train2, target_variable), None