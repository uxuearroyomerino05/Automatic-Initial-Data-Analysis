import warnings

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsOneClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from fields import log, log_table

RANDOM_STATE = 42


def create_binary_models():
    """Creates the base models for binary classification.

    Returns:
        dict: Name and untrained model of SVM, CART, Random Forest and
            Naive Bayes.
    """

    models = {}
    models["SVM"] = SVC(random_state=RANDOM_STATE)
    models["CART"] = DecisionTreeClassifier(random_state=RANDOM_STATE)
    models["RandomForest"] = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    models["Naive Bayes"] = GaussianNB()
    return models


def create_multiclass_models():
    """Creates the base models for multi-class classification.

    Returns:
        dict: Name and untrained model of XGBoost, Random Forest,
            Histogram-Based Gradient Boosting and Multi-class SVM with the
            one vs one approach.
    """

    models = {}
    models["XGBoost"] = XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    models["RandomForest"] = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    models["Histogram-Based Gradient Boosting"] = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    models["Multi-class SVM (one vs one)"] = OneVsOneClassifier(SVC(random_state=RANDOM_STATE))
    return models


def evaluate_classifier(y_true, predictions, task, imbalanced):
    """Calculates the metrics of a classification model.

    Binary: Accuracy, Precision, Recall, F1-score and MCC.
    Multi-class: F1-Macro, MCC, Accuracy, Recall (Macro) and Precision
    (Macro). When the data was imbalanced at the beginning Balanced
    Accuracy is used instead of Accuracy.

    Args:
        y_true (pd.Series): Real labels.
        predictions (np.ndarray): Predicted labels.
        task (str): 'binary' or 'multiclass'.
        imbalanced (bool): True if the classes were imbalanced at the start.

    Returns:
        dict: Value of each metric.
    """

    if imbalanced:
        accuracy_name = "Balanced Accuracy"
        accuracy = balanced_accuracy_score(y_true, predictions)
    else:
        accuracy_name = "Accuracy"
        accuracy = accuracy_score(y_true, predictions)

    metrics = {}
    if task == "binary":
        metrics[accuracy_name] = accuracy
        metrics["Precision"] = precision_score(y_true, predictions, pos_label=1, zero_division=0)
        metrics["Recall"] = recall_score(y_true, predictions, pos_label=1, zero_division=0)
        metrics["F1 Score"] = f1_score(y_true, predictions, pos_label=1, zero_division=0)
        metrics["MCC"] = matthews_corrcoef(y_true, predictions)
    else:
        metrics["F1-Macro"] = f1_score(y_true, predictions, average="macro", zero_division=0)
        metrics["MCC"] = matthews_corrcoef(y_true, predictions)
        metrics[accuracy_name] = accuracy
        metrics["Recall (Macro)"] = recall_score(y_true, predictions, average="macro", zero_division=0)
        metrics["Precision (Macro)"] = precision_score(y_true, predictions, average="macro", zero_division=0)
    return metrics


def run_classification(prepared):
    """Trains and compares the base classification models.

    Every model is trained with the training set and compared with the
    validation set. The best model is chosen with MCC, F1 and accuracy for
    binary problems and with F1-Macro, MCC and accuracy for multi-class
    problems. Only the best model is evaluated with the test set.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: 'models' (trained models), 'metrics' (validation DataFrame),
            'test_metrics' (dict of the best model with the test set),
            'reports' (classification report of each model with the
            validation set), 'test_report', 'best_name' and 'best_model'.
    """

    task = prepared["task"]
    if task == "binary":
        models = create_binary_models()
    else:
        models = create_multiclass_models()

    X_train = prepared["X_train"]
    y_train = prepared["y_train"]
    X_val = prepared["X_val"]
    y_val = prepared["y_val"]
    class_names = prepared["class_names"]
    labels = list(range(len(class_names)))

    trained = {}
    rows = {}
    reports = {}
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
        rows[name] = evaluate_classifier(y_val, predictions, task, prepared["imbalanced"])
        report = classification_report(
            y_val,
            predictions,
            labels=labels,
            target_names=class_names,
            zero_division=0,
        )
        reports[name] = report
        log(f"Classification report of {name} (validation set):\n{report}")

    if len(rows) == 0:
        return {"models": {}, "metrics": pd.DataFrame(), "reports": {}, "best_name": None, "best_model": None}

    metrics = pd.DataFrame(rows).T
    accuracy_name = "Accuracy"
    if prepared["imbalanced"]:
        accuracy_name = "Balanced Accuracy"
    if task == "binary":
        order = ["MCC", "F1 Score", accuracy_name]
    else:
        order = ["F1-Macro", "MCC", accuracy_name]

    metrics = metrics.sort_values(by=order, ascending=False)
    log_table("Comparison of the classification models (validation set):", metrics.round(4))
    best_name = metrics.index[0]
    best_model = trained[best_name]

    # Final evaluation of the best model with the test set
    y_test = prepared["y_test"]
    predictions = best_model.predict(prepared["X_test"])
    test_metrics = evaluate_classifier(y_test, predictions, task, prepared["imbalanced"])
    log_table(f"Best model ({best_name}) evaluated with the test set:", pd.Series(test_metrics).round(4))
    report = classification_report(
        y_test, predictions, labels=labels, target_names=class_names, zero_division=0
    )
    log(f"Classification report of {best_name} (test set):\n{report}")
    return {
        "models": trained,
        "metrics": metrics,
        "test_metrics": test_metrics,
        "reports": reports,
        "test_report": report,
        "best_name": best_name,
        "best_model": best_model,
    }
