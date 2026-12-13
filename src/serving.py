import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.tree import DecisionTreeClassifier

from encoding import transform_with_encoders
from fields import get_output_paths, is_numeric_variable, log, register_file

RANDOM_STATE = 42
PREDICTOR_FILE = "predictor.joblib"
MODEL_PREFIX = "aida_"


# ----------------------------------------------------------------------
# Description of the variables (form of the API)
# ----------------------------------------------------------------------
def describe_features(features):
    """Describes each predictive variable to build the form of the API.

    Args:
        features (pd.DataFrame): Original predictive variables (after the
            cleaning and the imputation).

    Returns:
        list[dict]: For each variable its 'name', 'kind' ('numeric',
            'categorical', 'bool' or 'datetime') and the values needed by
            the form: 'min', 'max', 'default' and 'integer' for numbers,
            'options' and 'default' for categories.
    """

    schema = []
    for column in features.columns:
        series = features[column]
        item = {"name": str(column)}
        if pd.api.types.is_bool_dtype(series):
            item["kind"] = "bool"
            item["default"] = bool(series.mode().iloc[0])
        elif pd.api.types.is_datetime64_any_dtype(series):
            item["kind"] = "datetime"
            item["min"] = str(series.min().date())
            item["max"] = str(series.max().date())
            item["default"] = str(series.median().date())
        elif is_numeric_variable(series):
            item["kind"] = "numeric"
            item["integer"] = bool(series.dtype.kind in "iu")
            item["min"] = float(series.min())
            item["max"] = float(series.max())
            item["default"] = float(series.median())
            if item["integer"]:
                item["default"] = float(round(item["default"]))
        else:
            item["kind"] = "categorical"
            options = []
            for value in sorted(series.dropna().unique(), key=str):
                options.append(str(value))
            item["options"] = options
            item["default"] = str(series.mode().iloc[0])
        schema.append(item)
    return schema


# ----------------------------------------------------------------------
# Predictor saved in BentoML
# ----------------------------------------------------------------------
class AIDAPredictor:
    """Best model together with everything needed to use original values.

    It keeps the encoders of the categorical variables, the scaler and the
    model, so the API receives the values as they are in the dataset (for
    example 'male' or 22) and does the same preparation as step 9.

    Attributes:
        dataset (str): Name of the dataset.
        task (str): 'binary', 'multiclass', 'regression' or 'clustering'.
        model_name (str): Name of the best model.
        target (str or None): Target variable.
        schema (list[dict]): Description of the predictive variables.
        columns (list[str]): Encoded columns in the order of the model.
        encoders (dict): Encoders of the categorical variables.
        scaler: RobustScaler of step 9 (classification) or of the
            clustering, or None.
        scaled_columns (list[str]): Columns transformed by the scaler.
        model: Model used to predict.
        class_names (list[str] or None): Names of the classes or clusters.
        note (str or None): Extra information about the prediction.
    """

    def __init__(self, dataset, prepared, result):
        """Builds the predictor from the prepared data and the best model.

        Args:
            dataset (str): Name of the dataset.
            prepared (dict): Data prepared in step 9.
            result (dict): Result of the models comparison.
        """

        self.dataset = dataset
        self.task = prepared["task"]
        self.model_name = result["best_name"]
        self.target = prepared["target_variable"]
        self.schema = describe_features(prepared["features"])
        self.encoders = prepared["encoders"]
        self.scaler = prepared["scaler"]
        self.scaled_columns = list(prepared["scaled_columns"])
        self.class_names = prepared["class_names"]
        self.model = result["best_model"]
        self.note = None

        if self.task == "clustering":
            self.target = None
            self.columns = list(prepared["X_all"].columns)
            self.prepare_clustering(prepared, result)
        else:
            self.columns = list(prepared["X_train"].columns)

    def prepare_clustering(self, prepared, result):
        """Prepares the prediction of the cluster of new rows.

        K-Means, BIRCH and Gaussian Mixture can assign new rows directly.
        DBSCAN cannot, so a decision tree trained to predict its clusters is
        used instead.

        Args:
            prepared (dict): Data prepared in step 9.
            result (dict): Result of the clustering models.
        """

        X_all = prepared["X_all"]
        self.scaler = result["scaler"]
        self.scaled_columns = list(X_all.columns)
        labels = np.asarray(result["best_labels"])
        unique_labels = np.unique(labels)
        names = []
        for value in unique_labels:
            if value == -1:
                names.append("Noise")
            else:
                names.append(f"Cluster {value}")
        self.cluster_values = list(unique_labels)
        self.class_names = names

        if isinstance(self.model, DBSCAN):
            codes = np.zeros(len(labels), dtype=int)
            for position, value in enumerate(unique_labels):
                codes[labels == value] = position
            tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
            scaled = pd.DataFrame(self.scaler.transform(X_all), columns=X_all.columns)
            tree.fit(scaled, codes)
            self.model = tree
            self.uses_codes = True
            self.note = "DBSCAN cannot assign new rows: a decision tree that reproduces its clusters is used."
        else:
            self.uses_codes = False

    def build_frame(self, inputs):
        """Converts the values received by the API into the model columns.

        Args:
            inputs (dict): Original value of each predictive variable.

        Returns:
            pd.DataFrame: One encoded (and scaled) row.

        Raises:
            ValueError: If a variable is missing or a value is not valid.
        """

        values = {}
        for item in self.schema:
            name = item["name"]
            if name not in inputs:
                raise ValueError(f"The variable '{name}' is missing.")
            value = inputs[name]
            if item["kind"] == "numeric":
                try:
                    values[name] = [float(value)]
                except (TypeError, ValueError):
                    raise ValueError(f"The variable '{name}' must be a number.")
            elif item["kind"] == "bool":
                values[name] = [str(value).strip().lower() in ["true", "1", "yes"]]
            elif item["kind"] == "datetime":
                values[name] = [pd.to_datetime(value)]
            else:
                values[name] = [str(value)]

        frame = pd.DataFrame(values)
        for item in self.schema:
            if item["kind"] == "categorical":
                frame[item["name"]] = frame[item["name"]].astype(object)
        encoded, _, _ = transform_with_encoders(frame, self.encoders)
        encoded = encoded.reindex(columns=self.columns, fill_value=0.0)
        if self.scaler is not None and len(self.scaled_columns) > 0:
            encoded[self.scaled_columns] = self.scaler.transform(encoded[self.scaled_columns])
        return encoded

    def predict(self, inputs):
        """Predicts the result of one row with original values.

        Args:
            inputs (dict): Original value of each predictive variable.

        Returns:
            dict: 'task', 'model' and the prediction: 'prediction' (class,
                value or cluster) and, when possible, 'probabilities'.
        """

        frame = self.build_frame(inputs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.task == "clustering":
                output = int(np.asarray(self.model.predict(frame))[0])
                if self.uses_codes:
                    position = output
                else:
                    position = self.cluster_values.index(output) if output in self.cluster_values else None
                if position is None:
                    label = f"Cluster {output}"
                else:
                    label = self.class_names[position]
                answer = {"prediction": label}
            elif self.task == "regression":
                answer = {"prediction": float(np.asarray(self.model.predict(frame))[0])}
            else:
                code = int(np.asarray(self.model.predict(frame))[0])
                answer = {"prediction": self.class_names[code], "code": code}
                if hasattr(self.model, "predict_proba"):
                    try:
                        probabilities = self.model.predict_proba(frame)[0]
                        answer["probabilities"] = {}
                        for index in range(len(self.class_names)):
                            answer["probabilities"][self.class_names[index]] = float(probabilities[index])
                    except Exception:
                        pass
        answer["task"] = self.task
        answer["model"] = self.model_name
        if self.note is not None:
            answer["note"] = self.note
        return answer


# ----------------------------------------------------------------------
# BentoML
# ----------------------------------------------------------------------
def build_model_name(dataset):
    """Builds a valid BentoML model name from the dataset name.

    Args:
        dataset (str): Name of the dataset.

    Returns:
        str: Model name (lower case letters, numbers and _).
    """

    base = os.path.splitext(dataset)[0].lower()
    base = re.sub(r"[^a-z0-9_]+", "_", base).strip("_")
    if base == "":
        base = "dataset"
    return MODEL_PREFIX + base


def save_best_model(dataset, prepared, result):
    """Saves the best model automatically in BentoML.

    The predictor (encoders, scaler and model) is stored in the BentoML
    model store and also exported to the results folder, so it can be
    downloaded.

    Args:
        dataset (str): Name of the dataset.
        prepared (dict): Data prepared in step 9.
        result (dict): Result of the models comparison.

    Returns:
        dict or None: 'tag' of the model in BentoML and 'file' exported to
            the results folder, or None if BentoML failed.
    """

    try:
        import bentoml
    except ImportError:
        log("BentoML is not installed. The model was not saved.")
        return None

    predictor = AIDAPredictor(dataset, prepared, result)
    metadata = {
        "dataset": dataset,
        "task": predictor.task,
        "model": predictor.model_name,
        "target": str(predictor.target),
    }
    try:
        with bentoml.models.create(build_model_name(dataset), metadata=metadata) as model_ref:
            joblib.dump(predictor, model_ref.path_of(PREDICTOR_FILE))
        tag = str(model_ref.tag)
        folder_path, _ = get_output_paths()
        file_name = "model_" + tag.replace(":", "_") + ".bentomodel"
        bentoml.models.export_model(tag, os.path.join(folder_path, file_name))
        register_file(file_name)
    except Exception as error:
        log(f"The model could not be saved in BentoML: {error}")
        return None

    log(f"Best model saved in BentoML with the tag {tag}.")
    if predictor.note is not None:
        log(predictor.note)
    return {"tag": tag, "file": file_name, "schema": predictor.schema}


def load_predictor(tag):
    """Loads a predictor saved in BentoML.

    Args:
        tag (str): Tag of the model.

    Returns:
        AIDAPredictor: The predictor.
    """

    import bentoml

    model_ref = bentoml.models.get(tag)
    return joblib.load(model_ref.path_of(PREDICTOR_FILE))
