import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from fields import get_output_paths, log, log_table, save_image, write_section

RANDOM_STATE = 42
MAX_EXPLAINED_SAMPLES = 200
MAX_BACKGROUND_SAMPLES = 100
MAX_DISPLAY = 10
TOP_FEATURES_SCATTER = 3
WATERFALL_EXAMPLES = 5

TREE_MODELS = (RandomForestClassifier, DecisionTreeClassifier, XGBClassifier)
LINEAR_MODELS = (LinearRegression, HuberRegressor)


# ----------------------------------------------------------------------
# Explainer
# ----------------------------------------------------------------------
def make_prediction_function(model, columns, is_classifier):
    """Builds the function that SHAP uses to query a model.

    Classifiers use the probabilities when they exist, otherwise the
    decision function (for example SVM). Regressors use the prediction.

    Args:
        model: Trained model.
        columns (list[str]): Names of the variables.
        is_classifier (bool): True for classification models.

    Returns:
        function: Function that receives an array and returns the output.
    """

    def predict(values):
        frame = pd.DataFrame(values, columns=columns)
        if is_classifier and hasattr(model, "predict_proba"):
            return model.predict_proba(frame)
        if is_classifier and hasattr(model, "decision_function"):
            return model.decision_function(frame)
        return model.predict(frame)

    return predict


def build_explainer(model, X_background, is_classifier):
    """Chooses the SHAP explainer that fits the model.

    Tree models use TreeExplainer, linear regressions use LinearExplainer
    and the rest of models (SVM, Naive Bayes, Histogram-Based Gradient
    Boosting, RANSAC, Theil-Sen...) use the model-agnostic Explainer.

    Args:
        model: Trained model.
        X_background (pd.DataFrame): Reference data for the explainer.
        is_classifier (bool): True for classification models.

    Returns:
        tuple: (explainer, dict with extra arguments for calling it).
    """

    if isinstance(model, TREE_MODELS):
        return shap.TreeExplainer(model), {"check_additivity": False}
    if isinstance(model, LINEAR_MODELS):
        return shap.LinearExplainer(model, X_background), {}

    function = make_prediction_function(model, list(X_background.columns), is_classifier)
    return shap.Explainer(function, X_background, seed=RANDOM_STATE), {}


def compute_explanation(model, X_train, X_explain, is_classifier):
    """Calculates the SHAP values of the rows to explain.

    Args:
        model: Trained model.
        X_train (pd.DataFrame): Training data, used as background.
        X_explain (pd.DataFrame): Rows to explain.
        is_classifier (bool): True for classification models.

    Returns:
        shap.Explanation: SHAP values with shape (rows, variables) or
            (rows, variables, classes).
    """

    background = X_train
    if len(background) > MAX_BACKGROUND_SAMPLES:
        background = background.sample(MAX_BACKGROUND_SAMPLES, random_state=RANDOM_STATE)

    explainer, arguments = build_explainer(model, background, is_classifier)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return explainer(X_explain, **arguments)


# ----------------------------------------------------------------------
# Graphs
# ----------------------------------------------------------------------
def save_current_figure(file_name):
    """Saves the current matplotlib figure and closes it.

    Args:
        file_name (str): Name of the image file.
    """

    figure = plt.gcf()
    save_image(figure, file_name)
    plt.close(figure)


def draw_graph(description, file_name, drawing_function):
    """Draws one graph and saves it, without stopping if SHAP fails.

    Args:
        description (str): Name of the graph, used in the messages.
        file_name (str): Name of the image file.
        drawing_function (function): Function without arguments that draws
            the graph in the current figure.
    """

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plt.figure()
            drawing_function()
        save_current_figure(file_name)
    except Exception as error:
        plt.close("all")
        log(f"The graph '{description}' could not be created: {error}")


def create_global_graphs(explanation, X_explain, suffix, label):
    """Creates the general interpretation graphs of one output.

    Beeswarm, bar, force and scatter graphs of the most influential
    variables.

    Args:
        explanation (shap.Explanation): SHAP values with shape
            (rows, variables).
        X_explain (pd.DataFrame): Explained rows.
        suffix (str): Text added to the file names.
        label (str): Name of the output, used in the titles and messages.
    """

    def beeswarm():
        shap.plots.beeswarm(explanation, max_display=MAX_DISPLAY, show=False)
        plt.title(f"SHAP beeswarm {label}")

    def bar():
        shap.plots.bar(explanation, max_display=MAX_DISPLAY, show=False)
        plt.title(f"SHAP bar {label}")

    draw_graph(f"beeswarm {label}", f"shap_beeswarm{suffix}.png", beeswarm)
    draw_graph(f"bar {label}", f"shap_bar{suffix}.png", bar)

    # Force plot: all the explained rows (interactive HTML) and one row (png)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            folder_path, _ = get_output_paths()
            force = shap.plots.force(explanation, show=False)
            shap.save_html(os.path.join(folder_path, f"shap_force{suffix}.html"), force)
            log(f"Force plot {label} saved as shap_force{suffix}.html")
    except Exception as error:
        log(f"The force plot (html) {label} could not be created: {error}")

    def force_single():
        shap.plots.force(explanation[0], matplotlib=True, show=False)

    draw_graph(f"force {label}", f"shap_force_example{suffix}.png", force_single)

    # Scatter plots of the most influential variables
    importance = np.abs(explanation.values).mean(axis=0)
    ranking = np.argsort(importance)[::-1]
    top = ranking[:TOP_FEATURES_SCATTER]
    for position in top:
        name = explanation.feature_names[int(position)]
        safe_name = str(name).replace("/", "_").replace(" ", "_")

        def scatter(index=int(position)):
            shap.plots.scatter(explanation[:, index], show=False)

        draw_graph(f"scatter {name} {label}", f"shap_scatter_{safe_name}{suffix}.png", scatter)


def create_waterfall_graphs(explanations, predicted_classes, row_numbers, is_multiclass, class_names):
    """Creates the waterfall graphs of randomly chosen examples.

    Args:
        explanations (list[shap.Explanation]): One explanation per class
            (a single one for regression and binary problems).
        predicted_classes (np.ndarray or None): Class predicted for each row.
        row_numbers (np.ndarray): Positions of the rows to draw.
        is_multiclass (bool): True if there is one explanation per class.
        class_names (list[str] or None): Names of the classes.
    """

    for number in row_numbers:
        row = int(number)
        explanation = explanations[0]
        title = f"SHAP waterfall - example {row}"
        if is_multiclass:
            class_index = int(predicted_classes[row])
            explanation = explanations[class_index]
            title = f"SHAP waterfall - example {row} (class {class_names[class_index]})"

        def waterfall(chosen=explanation, position=row, text=title):
            shap.plots.waterfall(chosen[position], max_display=MAX_DISPLAY, show=False)
            plt.title(text)

        draw_graph(f"waterfall example {row}", f"shap_waterfall_example_{row}.png", waterfall)


def split_by_class(explanation, task, class_names):
    """Separates the explanation of every class (or output).

    Binary problems only keep the positive class.

    Args:
        explanation (shap.Explanation): Calculated SHAP values.
        task (str): 'binary', 'multiclass', 'regression' or 'clustering'.
        class_names (list[str] or None): Names of the classes.

    Returns:
        tuple: (list of explanations, list of suffixes for the file names,
            list of labels).
    """

    if explanation.values.ndim == 2:
        return [explanation], [""], [""]

    n_outputs = explanation.values.shape[2]
    if task == "binary" and n_outputs == 2:
        return [explanation[:, :, 1]], [""], [f"(class {class_names[1]})"]

    explanations = []
    suffixes = []
    labels = []
    for index in range(n_outputs):
        explanations.append(explanation[:, :, index])
        name = class_names[index]
        safe_name = str(name).replace("/", "_").replace(" ", "_")
        suffixes.append(f"_class_{safe_name}")
        labels.append(f"(class {name})")
    return explanations, suffixes, labels


# ----------------------------------------------------------------------
# Step 12
# ----------------------------------------------------------------------
def build_surrogate(prepared, result):
    """Prepares the SHAP analysis of a clustering result.

    Clustering has no target, so a decision tree is trained to predict the
    cluster of each row. SHAP explains why a row belongs to its cluster.

    Args:
        prepared (dict): Data prepared in step 9.
        result (dict): Result of the clustering models.

    Returns:
        tuple: (surrogate model, data, class names, labels as classes).
    """

    X = prepared["X_all"]
    labels = np.asarray(result["best_labels"])
    unique_labels = np.unique(labels)
    class_names = []
    codes = np.zeros(len(labels), dtype=int)
    for position, value in enumerate(unique_labels):
        codes[labels == value] = position
        if value == -1:
            class_names.append("Noise")
        else:
            class_names.append(f"Cluster {value}")

    surrogate = DecisionTreeClassifier(random_state=RANDOM_STATE)
    surrogate.fit(X, codes)
    fidelity = float((surrogate.predict(X) == codes).mean())
    log(f"Decision tree trained to explain the clusters. Agreement with the clusters: {fidelity:.4f}")
    return surrogate, X, class_names


def interpret_model(prepared, result):
    """Step 12: interprets the best model with SHAP.

    General interpretation (beeswarm, bar, force and scatter graphs of the
    most influential variables) and 5 specific examples chosen randomly
    (waterfall graphs). For clustering a decision tree that predicts the
    cluster is explained. All the graphs are saved in the results folder.

    Args:
        prepared (dict): Data prepared in step 9.
        result (dict): Result of the models comparison.
    """

    write_section("Step 12: interpretability with SHAP")

    task = prepared["task"]
    class_names = prepared["class_names"]

    if task == "clustering":
        model, X_data, class_names = build_surrogate(prepared, result)
        X_train = X_data
        X_test = X_data
        is_classifier = True
        task = "multiclass"
        log("Clustering has no target: SHAP explains a decision tree trained to predict the cluster.")
    else:
        model = result["best_model"]
        X_train = prepared["X_train"]
        X_test = prepared["X_test"]
        is_classifier = task in ["binary", "multiclass"]
        log(f"Model explained: {result['best_name']}")

    X_explain = X_test
    if len(X_explain) > MAX_EXPLAINED_SAMPLES:
        X_explain = X_explain.sample(MAX_EXPLAINED_SAMPLES, random_state=RANDOM_STATE)
    log(f"SHAP values calculated for {len(X_explain)} rows.")

    try:
        explanation = compute_explanation(model, X_train, X_explain, is_classifier)
    except Exception as error:
        log(f"SHAP could not be calculated for this model: {error}")
        return

    explanations, suffixes, labels = split_by_class(explanation, task, class_names)

    for index in range(len(explanations)):
        importance = np.abs(explanations[index].values).mean(axis=0)
        table = pd.Series(importance, index=explanations[index].feature_names)
        table = table.sort_values(ascending=False)
        log_table(f"Mean absolute SHAP value {labels[index]}:", table.round(4).head(MAX_DISPLAY))
        create_global_graphs(explanations[index], X_explain, suffixes[index], labels[index])

    # ----------- 5 random examples
    generator = np.random.default_rng(RANDOM_STATE)
    amount = min(WATERFALL_EXAMPLES, len(X_explain))
    row_numbers = generator.choice(len(X_explain), size=amount, replace=False)
    log(f"Rows chosen randomly for the waterfall graphs: {sorted(row_numbers.tolist())}")

    predicted_classes = None
    is_multiclass = len(explanations) > 1
    if is_multiclass:
        predictions = model.predict(X_explain)
        predicted_classes = np.asarray(predictions, dtype=int)
    create_waterfall_graphs(explanations, predicted_classes, row_numbers, is_multiclass, class_names)
