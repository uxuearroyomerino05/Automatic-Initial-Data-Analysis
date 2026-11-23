import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import (
    HuberRegressor,
    LinearRegression,
    RANSACRegressor,
    TheilSenRegressor,
)
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score

from fields import log, log_table

RANDOM_STATE = 42


def create_regression_models():
    """Creates the base regression models.

    Returns:
        dict: Name and untrained model of Linear Regression, RANSAC,
            Theil-Sen and Huber.
    """

    models = {}
    models["LinearRegression"] = LinearRegression()
    models["RANSAC"] = RANSACRegressor(random_state=RANDOM_STATE)
    models["Theil-Sen"] = TheilSenRegressor(random_state=RANDOM_STATE)
    models["Huber"] = HuberRegressor(max_iter=2000)
    return models


def evaluate_regressor(y_true, predictions):
    """Calculates the metrics of a regression model.

    Args:
        y_true (pd.Series): Real values.
        predictions (np.ndarray): Predicted values.

    Returns:
        dict: R2, RMSE (Root Mean Square Error) and MAPE (Mean Absolute
            Percentage Error).
    """

    metrics = {}
    metrics["R2"] = r2_score(y_true, predictions)
    metrics["RMSE"] = float(np.sqrt(mean_squared_error(y_true, predictions)))
    metrics["MAPE"] = mean_absolute_percentage_error(y_true, predictions)
    return metrics


def run_regression(prepared):
    """Trains and compares the base regression models.

    Every model is trained with the training set and compared with the
    validation set. The best model is chosen with the RMSE, then the MAPE
    and then R2. Only the best model is evaluated with the test set.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: 'models' (trained models), 'metrics' (validation DataFrame),
            'test_metrics' (dict of the best model with the test set),
            'best_name' and 'best_model'.
    """

    models = create_regression_models()
    X_train = prepared["X_train"]
    y_train = prepared["y_train"]
    X_val = prepared["X_val"]
    y_val = prepared["y_val"]

    trained = {}
    rows = {}
    for name, model in models.items():
        log(f"--- Training {name}...")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)
                predictions = model.predict(X_val)
        except Exception as error:
            log(f"{name} could not be trained: {error}")
            continue
        trained[name] = model
        rows[name] = evaluate_regressor(y_val, predictions)

    if len(rows) == 0:
        return {"models": {}, "metrics": pd.DataFrame(), "best_name": None, "best_model": None}

    metrics = pd.DataFrame(rows).T
    metrics = metrics.sort_values(by=["RMSE", "MAPE", "R2"], ascending=[True, True, False])
    log_table("Comparison of the regression models (validation set):", metrics.round(4))
    best_name = metrics.index[0]
    best_model = trained[best_name]

    # Final evaluation of the best model with the test set
    predictions = best_model.predict(prepared["X_test"])
    test_metrics = evaluate_regressor(prepared["y_test"], predictions)
    log_table(f"Best model ({best_name}) evaluated with the test set:", pd.Series(test_metrics).round(4))
    return {
        "models": trained,
        "metrics": metrics,
        "test_metrics": test_metrics,
        "best_name": best_name,
        "best_model": best_model,
    }
