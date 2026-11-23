import sys

import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN

from console import (
    ask_model_type,
    ask_reference_variable,
    ask_target_variable,
    ask_variables_removed,
)
from encoding import (
    describe_encoders,
    encode_labels,
    fit_encoders,
    get_encoder_target_kind,
    transform_with_encoders,
)
from fields import is_numeric_variable, log, log_table, write_section

MIN_CLASSES = 2
MAX_CLASSES = 50
OUTLIER_CONTAMINATION = 0.05
IMBALANCE_THRESHOLD = 0.5
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.10
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# Step 6: target variable and discarded variables
# ----------------------------------------------------------------------
def get_valid_targets(data, model_type):
    """Finds the variables that can be the target of the chosen model.

    - Regression: numeric variables with more than one value.
    - Classification (and the reference of clustering): variables with
      between 2 and 50 different values.

    Args:
        data (pd.DataFrame): Dataset.
        model_type (str): 'classification', 'regression' or 'clustering'.

    Returns:
        list[str]: Variables that can be used.
    """

    valid = []
    for column in data.columns:
        unique_values = data[column].nunique()
        if model_type == "regression":
            if is_numeric_variable(data[column]) and unique_values > 1:
                valid.append(column)
        elif MIN_CLASSES <= unique_values <= MAX_CLASSES:
            valid.append(column)
    return valid


def define_target_and_discard(data):
    """Step 6: defines what is going to be predicted and discards variables.

    Asks the type of model and the variable to predict. For clustering the
    user can give a reference variable (real groups) that is only used to
    evaluate the clusters. Then asks which variables are discarded before
    the statistical analysis.

    Args:
        data (pd.DataFrame): Dataset without null values.

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: Dataset without the discarded variables.
            - str: Model type.
            - str or None: Target (or reference) variable.
            - list[str]: Discarded variables.
    """

    write_section("Step 6: target variable definition")

    model_type = ask_model_type()
    log(f"Model type selected: {model_type}")

    valid_targets = get_valid_targets(data, model_type)
    target_variable = None
    if model_type == "clustering":
        if len(valid_targets) > 0:
            target_variable = ask_reference_variable(valid_targets)
        log(f"Reference variable selected: {target_variable}")
    else:
        if len(valid_targets) == 0:
            sys.exit(f"There is no variable that can be the target of a {model_type} problem.")
        target_variable = ask_target_variable(valid_targets)
        log(f"Target variable selected: {target_variable}")

    available = []
    for column in data.columns:
        if column != target_variable:
            available.append(column)
    discarded = ask_variables_removed(available)
    if len(discarded) > 0:
        data = data.drop(columns=discarded)
    log(f"Variables discarded: {discarded}")
    log(f"Dataset shape after discarding variables: {data.shape}")
    return data, model_type, target_variable, discarded


# ----------------------------------------------------------------------
# Step 7: encoded copy and outliers
# ----------------------------------------------------------------------
def build_encoded_copy(data, model_type, target_variable):
    """Builds the encoded copy of the dataset used for the outliers.

    The copy is a different DataFrame that only exists to detect outliers
    and, if the user does not choose the predictors, to select them. The
    categorical variables are coded with one-hot encoding (less than 4
    categories) or target / frequency encoding (the rest) and the target
    with label encoding.

    Args:
        data (pd.DataFrame): Dataset without the discarded variables.
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.

    Returns:
        tuple: (encoded DataFrame including the target, dict with the
            original variable of each encoded column).
    """

    if target_variable is None:
        features = data.copy()
        y_codes = None
        target_kind = "none"
    else:
        features = data.drop(columns=[target_variable])
        if model_type == "regression":
            y_codes = data[target_variable].astype(float)
            target_kind = "regression"
        else:
            y_codes, class_names = encode_labels(data[target_variable])
            target_kind = get_encoder_target_kind(model_type, len(class_names))

    encoders = fit_encoders(features, y_codes, target_kind)
    encoded, origins, _ = transform_with_encoders(features, encoders)
    if y_codes is not None:
        encoded[target_variable] = y_codes
        origins[target_variable] = target_variable
    return encoded, origins


def remove_outliers(data, data_encoded):
    """Removes the outliers detected with Isolation Forest.

    The detection uses the encoded copy of the dataset and the rows found
    are removed from both the dataset and its encoded copy.

    Args:
        data (pd.DataFrame): Dataset without the discarded variables.
        data_encoded (pd.DataFrame): Encoded copy of the dataset.

    Returns:
        tuple: (dataset without outliers, encoded copy without outliers).
    """

    log("--- Detecting and removing outliers with Isolation Forest...")
    forest = IsolationForest(contamination=OUTLIER_CONTAMINATION, random_state=RANDOM_STATE)
    labels = forest.fit_predict(data_encoded)
    keep = labels == 1
    removed = int((~keep).sum())
    log(f"Outliers detected and removed: {removed} of {len(data)} rows.")

    data = data[keep].reset_index(drop=True)
    data_encoded = data_encoded[keep].reset_index(drop=True)
    log(f"Dataset shape after removing the outliers: {data.shape}")
    return data, data_encoded


# ----------------------------------------------------------------------
# Step 9: preparation of the data for the models
# ----------------------------------------------------------------------
def split_dataset(X, y, stratify, use_validation):
    """Splits the dataset into train, (validation) and test sets.

    With validation the proportions are 70% train, 10% validation and 20%
    test. Without validation they are 80% train and 20% test. The validation
    set is used to compare the models (and the balancing techniques).

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target.
        stratify (bool): Keep the class proportions in every set.
        use_validation (bool): Also create a validation set.

    Returns:
        tuple: (X_train, y_train, X_val, y_val, X_test, y_test). The
            validation sets are None when it is not used.
    """

    strat_labels = None
    if stratify:
        if y.value_counts().min() >= 3:
            strat_labels = y
        else:
            log("A class has less than 3 rows. The split is not stratified.")

    try:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat_labels
        )
        if not use_validation:
            return X_temp, y_temp, None, None, X_test, y_test

        strat_temp = None
        if strat_labels is not None:
            strat_temp = y_temp
        validation_share = VALIDATION_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=validation_share, random_state=RANDOM_STATE, stratify=strat_temp
        )
        return X_train, y_train, X_val, y_val, X_test, y_test
    except ValueError:
        log("The stratified split is not possible with these classes. A normal split is used.")
        return split_dataset(X, y, False, use_validation)


def scale_numerical_variables(X_train, X_val, X_test, dummy_columns):
    """Scales the numerical variables with RobustScaler.

    The scaler is fitted with the training set only. One-hot (0/1) columns
    are not scaled.

    Args:
        X_train (pd.DataFrame): Training features.
        X_val (pd.DataFrame or None): Validation features.
        X_test (pd.DataFrame): Test features.
        dummy_columns (list[str]): One-hot columns that are not scaled.

    Returns:
        tuple: (X_train, X_val, X_test) scaled.
    """

    columns = []
    for column in X_train.columns:
        if column not in dummy_columns:
            columns.append(column)

    scaler = RobustScaler()
    X_train = X_train.copy()
    X_train[columns] = scaler.fit_transform(X_train[columns])
    X_test = X_test.copy()
    X_test[columns] = scaler.transform(X_test[columns])
    if X_val is not None:
        X_val = X_val.copy()
        X_val[columns] = scaler.transform(X_val[columns])
    log(f"Variables scaled with RobustScaler: {columns}")
    return X_train, X_val, X_test


def check_class_balance(y):
    """Looks at the balance between the classes.

    Args:
        y (pd.Series): Encoded target.

    Returns:
        bool: True if the classes are noticeably imbalanced, that is, the
            smallest class has less than half the rows of the biggest one.
    """

    counts = y.value_counts()
    ratio = counts.min() / counts.max()
    log_table("Class distribution:", counts)
    log(f"Balance ratio (smallest class / biggest class): {ratio:.3f}")
    return bool(ratio < IMBALANCE_THRESHOLD)


def score_with_base_model(X_train, y_train, X_val, y_val):
    """Trains the base model and scores it on the validation set.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation labels.

    Returns:
        tuple: (MCC, F1-score, accuracy). F1 is binary for two classes and
            macro for more classes.
    """

    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    average = "macro"
    if y_train.nunique() == 2:
        average = "binary"
    mcc = matthews_corrcoef(y_val, predictions)
    f1 = f1_score(y_val, predictions, average=average, zero_division=0)
    accuracy = float((predictions == y_val.to_numpy()).mean())
    return float(mcc), float(f1), accuracy


def manage_imbalanced_data(X_train, y_train, X_val, y_val):
    """Balances the training set with the technique that works best.

    SMOTEENN, ADASYN and SMOTETomek (oversampling and the combination of
    oversampling and undersampling) are compared with the original
    unbalanced training set. All of them are tested with the same base
    model (Random Forest) on the validation set and the best one is kept.
    The comparison uses MCC, then F1-score and then accuracy.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training labels.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation labels.

    Returns:
        tuple: (X_train, y_train) of the best option.
    """

    log("--- Managing imbalanced data...")
    resamplers = {
        "SMOTEENN": SMOTEENN(random_state=RANDOM_STATE),
        "ADASYN": ADASYN(random_state=RANDOM_STATE),
        "SMOTETomek": SMOTETomek(random_state=RANDOM_STATE),
    }

    candidates = {"No balancing": (X_train, y_train)}
    for name, resampler in resamplers.items():
        try:
            X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
        except (ValueError, RuntimeError) as error:
            log(f"{name} could not be applied: {error}")
            continue
        candidates[name] = (X_resampled, y_resampled)
        log_table(f"Class distribution with {name}:", pd.Series(y_resampled).value_counts())

    best_name = None
    best_score = None
    for name, (X_candidate, y_candidate) in candidates.items():
        score = score_with_base_model(X_candidate, y_candidate, X_val, y_val)
        log(f"{name}: MCC={score[0]:.4f}, F1={score[1]:.4f}, accuracy={score[2]:.4f}")
        if best_score is None or score > best_score:
            best_score = score
            best_name = name

    log(f"Best technique: {best_name}")
    return candidates[best_name]


def prepare_data_for_models(data, predictors, target_variable, model_type):
    """Step 9: prepares the data for the models.

    Classification: split into train/validation/test, encode the
    categorical variables (fitted with the training set), scale the
    numerical variables with RobustScaler and, if the classes are
    imbalanced, apply and compare balancing techniques.
    Regression: split into train/validation/test and encode the variables.
    Clustering: all the variables are encoded. The reference variable, if
    any, is kept apart to evaluate the clusters.

    Args:
        data (pd.DataFrame): Dataset after the predictor selection.
        predictors (list[str]): Selected predictive variables.
        target_variable (str or None): Target or reference variable.
        model_type (str): 'classification', 'regression' or 'clustering'.

    Returns:
        dict: Everything the next steps need: 'model_type', 'task'
            ('binary', 'multiclass', 'regression' or 'clustering'),
            'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test',
            'X_all', 'reference', 'class_names', 'imbalanced' and
            'dummy_columns'.
    """

    write_section("Step 9: data preparation for the models")

    features = data[predictors]
    prepared = {
        "model_type": model_type,
        "task": model_type,
        "X_train": None,
        "y_train": None,
        "X_val": None,
        "y_val": None,
        "X_test": None,
        "y_test": None,
        "X_all": None,
        "reference": None,
        "class_names": None,
        "imbalanced": False,
        "dummy_columns": [],
    }

    # ---------------- Clustering
    if model_type == "clustering":
        encoders = fit_encoders(features, None, "none")
        log("Encoding of the categorical variables:\n" + describe_encoders(encoders))
        X_all, _, dummy_columns = transform_with_encoders(features, encoders)
        prepared["X_all"] = X_all
        prepared["dummy_columns"] = dummy_columns
        if target_variable is not None:
            reference, class_names = encode_labels(data[target_variable])
            prepared["reference"] = reference
            prepared["class_names"] = class_names
        log(f"Data for the clustering: {X_all.shape}")
        return prepared

    # ---------------- Regression
    if model_type == "regression":
        y = data[target_variable].astype(float)
        X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(features, y, False, True)
        log(f"Training set: {X_train.shape}, validation set: {X_val.shape}, test set: {X_test.shape}")

        encoders = fit_encoders(X_train, y_train, "regression")
        log("Encoding of the categorical variables:\n" + describe_encoders(encoders))
        X_train, _, dummy_columns = transform_with_encoders(X_train, encoders)
        X_val, _, _ = transform_with_encoders(X_val, encoders)
        X_test, _, _ = transform_with_encoders(X_test, encoders)
        prepared.update(
            {
                "task": "regression",
                "X_train": X_train,
                "y_train": y_train,
                "X_val": X_val,
                "y_val": y_val,
                "X_test": X_test,
                "y_test": y_test,
                "dummy_columns": dummy_columns,
            }
        )
        return prepared

    # ---------------- Classification
    y, class_names = encode_labels(data[target_variable])
    log(f"Classes of the target (label encoding order): {class_names}")
    imbalanced = check_class_balance(y)
    if imbalanced:
        log("The classes are imbalanced. Balanced Accuracy will be used instead of Accuracy.")
    else:
        log("The classes are balanced.")

    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(features, y, True, True)
    log(f"Training set: {X_train.shape}, validation set: {X_val.shape}, test set: {X_test.shape}")

    target_kind = get_encoder_target_kind("classification", len(class_names))
    encoders = fit_encoders(X_train, y_train, target_kind)
    log("Encoding of the categorical variables:\n" + describe_encoders(encoders))
    X_train, _, dummy_columns = transform_with_encoders(X_train, encoders)
    X_val, _, _ = transform_with_encoders(X_val, encoders)
    X_test, _, _ = transform_with_encoders(X_test, encoders)

    X_train, X_val, X_test = scale_numerical_variables(X_train, X_val, X_test, dummy_columns)

    if imbalanced:
        X_train, y_train = manage_imbalanced_data(X_train, y_train, X_val, y_val)

    task = "multiclass"
    if len(class_names) == 2:
        task = "binary"
    prepared.update(
        {
            "task": task,
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "class_names": class_names,
            "imbalanced": imbalanced,
            "dummy_columns": dummy_columns,
        }
    )
    return prepared
