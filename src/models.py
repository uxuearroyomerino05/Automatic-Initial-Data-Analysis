from classification import run_classification
from clustering import run_clustering
from fields import log, write_section
from regression import run_regression


def create_and_compare_models(prepared, continue_function=None):
    """Steps 10 and 11: creates the models and compares them.

    Depending on the objective different base models and metrics are used:
    - Binary classification: SVM, CART, Random Forest and Naive Bayes.
    - Multi-class classification: XGBoost, Random Forest, Histogram-Based
      Gradient Boosting and Multi-class SVM (one vs one).
    - Regression: Linear Regression, RANSAC, Theil-Sen and Huber.
    - Clustering: BIRCH, DBSCAN, K-Means and Gaussian Mixture.

    Args:
        prepared (dict): Data prepared in step 9.
        continue_function (function, optional): Used by clustering to ask
            whether to continue when there is no clustering tendency.

    Returns:
        dict or None: Result with 'models', 'metrics', 'best_name' and
            'best_model' (clustering also has 'labels' and 'best_labels'),
            or None if no model could be trained or the user stopped.
    """

    write_section("Steps 10 and 11: models creation and comparison")
    log(f"Problem type: {prepared['task']}")

    model_type = prepared["model_type"]
    if model_type == "classification":
        result = run_classification(prepared)
    elif model_type == "regression":
        result = run_regression(prepared)
    else:
        result = run_clustering(prepared, continue_function)

    if result is None or result["best_model"] is None:
        log("No model could be trained.")
        return None

    log(f"Best model: {result['best_name']}")
    return result
