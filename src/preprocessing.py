import configparser
import os

import pandas as pd
import numpy as np
from missforest import MissForest

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split

from imblearn.combine import SMOTEENN
from imblearn.over_sampling import ADASYN
from imblearn.combine import SMOTETomek

from models import compare_dataframes
from classification import compare_dataframes_classification
from console import ask_variable_data_type, ask_for_special_Na_Values, ask_model_type, ask_target_variable, ask_reference_variable
from fields import write_document, save_csv

NA_VALUES = [
    "?",
    "-",
    "--",
    "...",
    "missing",
    "unknown",
    "undefined",
    "not available",
    "not applicable",
    "no data",
    "blank",
    "N/D",
    "NR",
    "SD",
    "SIN DATO",
    "-999",
    "-9999",
    "999",
    "9999",
    "99999"
]

# Preprocesing process
"""
The function will preprocess the data by performing data cleaning, null 
value imputation, coding categorical variables, outlier detection and 
removal, and inbalanced data management. It will return the preprocessed data 
ready for modeling.
Parameters:
- df_train: The training dataframe to preprocess.
- df_test: The testing dataframe to preprocess. It could be None (the default value).
- target_variable: The target variable for classification and regression. And in clustering, it could be the reference value or None (the default value).
Returns:
- The preprocessed training and testing data ready for modeling.
"""
def preprocess_data(data):
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")
    write_document(REPORT_FILE, "********************************************")
    write_document(REPORT_FILE, "Preprocessing the data...")

    #--------- Parse well the Null values
    data = correct_nulls(data)

    #--------- Data cleaning
    data = clean_data(data)

    #--------- Outlier detection and removal
    data = detect_and_remove_outliers(data)

    #--------- Ask type of model
    model_type = ask_model_type()
    write_document(REPORT_FILE, f"--- Model type selected: {model_type}")

    #--------- Ask target or reference value
    variables = data.columns.tolist()
    if model_type == "clustering":
        target_variable = ask_reference_variable(variables)
        write_document(REPORT_FILE, f"--- Reference variable selected: {target_variable}")
    else:
        target_variable = ask_target_variable(variables)
        write_document(REPORT_FILE, f"--- Target variable selected: {target_variable}")

    #--------- Separate features and target variable
    if(model_type == "clustering"):
        data_split = ((data, data[target_variable]), (None, None), (None, None))
    else:
        X = data.drop(columns = [target_variable])
        y = data[target_variable]
        data_split = dataset_split(X, y)

    #--------- Null value imputation
    data_split = impute_null_values(data_split, model_type, target_variable)

    #--------- Prepare the data for modeling
    if model_type == "classification":
        #Scale and normalize numerical variables
        X_train_scaled, X_val_scaled = scale_and_normalize_numerical_variables(data_split[0][0], data_split[1][0])
        data_split = ((X_train_scaled, data_split[0][1]), (X_val_scaled, data_split[1][1]), data_split[2])
        
    # Code categorical variables
    X_train_code, encoded_cols = code_categorical_variables(data_split[0][0], target_variable)
    if model_type != "clustering":
        X_val_code, _  = code_categorical_variables(data_split[1][0], target_variable)
        X_test_code, _ = code_categorical_variables(data_split[2][0], target_variable)
        data_split = (
            (X_train_code, data_split[0][1]),
            (X_val_code,   data_split[1][1]),
            (X_test_code,  data_split[2][1])
        )
    else:
        data_split = (
            (X_train_code, data_split[0][1]),
            data_split[1],
            data_split[2]
        )

    X_train_final = drop_string_cols(data_split[0][0])
    data_split = ((X_train_final, data_split[0][1]), data_split[1], data_split[2])
    
    if model_type != "clustering":
        X_val_final  = drop_string_cols(data_split[1][0])
        X_test_final = drop_string_cols(data_split[2][0])
        data_split = (
            data_split[0],
            (X_val_final,  data_split[1][1]),
            (X_test_final, data_split[2][1])
        )
    
    #--------- Inbalanced data management (Classification problems)
    if  model_type == "classification":
        X_train_balanced, y_train_balanced = manage_imbalanced_data(data_split[0][0], data_split[0][1], data_split[1][0], data_split[1][1])
        if data_split[0][0].equals(X_train_balanced):
           print("The training set doesn't improve when balanced.")
           write_document(REPORT_FILE, "The training set doesn't improve when balanced.")
        else:
            print("The training set has been balanced.")
            write_document(REPORT_FILE, "The training set has been balanced.")
            data_split = ((X_train_balanced, y_train_balanced), (X_val_scaled, data_split[1][1]), data_split[2])

    #-------- Return the preprocessed data
    save_csv(data_split[0][0], os.path.join(config.get("PATHS", "path_folder"), "X_train_preprocessed.csv"))
    if( model_type != "clustering"):
        save_csv(data_split[1][0], os.path.join(config.get("PATHS", "path_folder"), "X_val_preprocessed.csv"))
        save_csv(data_split[2][0], os.path.join(config.get("PATHS", "path_folder"), "X_test_preprocessed.csv"))
    return data_split, model_type, target_variable

# Drop original string columns
def drop_string_cols(df):
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")
    cols_to_drop = [
        col for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and not pd.api.types.is_datetime64_any_dtype(df[col])
    ]
    write_document(REPORT_FILE, f"---Dropping original string columns after encoding: {cols_to_drop}")
    return df.drop(columns=cols_to_drop)

# Put all the Null in pandas Nan
"""
The fucntion impute the wrong identify NaN.
Parameters:
    - data
Returns:
    - the data with the dta imputed
"""
def correct_nulls(data):
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "--- Correcting the null values...")
    na_values = ask_for_special_Na_Values()
    na_values.extend(NA_VALUES)
    write_document(REPORT_FILE, f"Special NaN values: {na_values}")

    for value in na_values:
        data = data.replace(value, pd.NA)
        write_document(REPORT_FILE, f"Replacing '{value}' with NaN.")

    return data


#Data cleaning
def clean_data(df):
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "--- Cleaning the data...")
    #Remove duplicated rows
    df = df.drop_duplicates()
    write_document(REPORT_FILE, f"Removed duplicated rows. New shape: {df.shape}")

    #Update variables data types
    for col in df.columns:
        data_type = ask_variable_data_type(col)
        if data_type == 'int':
            try:
                df[col] = df[col].astype('Int64')
            except TypeError:
                print(
                    f"Warning: column '{col}' has decimal values and cannot be "
                    f"safely cast to int. Keeping as Float64."
                )
                df[col] = df[col].astype('Float64')
        elif data_type == 'float':
            df[col] = df[col].astype('Float64')
        elif data_type == 'str':
            df[col] = df[col].astype(str)
        elif data_type == 'bool':
            df[col] = df[col].astype(bool)
        elif data_type == 'datetime':
            df[col] = pd.to_datetime(df[col])
    write_document(REPORT_FILE, "New data types of variables:")
    write_document(REPORT_FILE, df.dtypes.to_string())

    return df

# Fill ALL nulls temporarily (median/mode)
def fill_all_nulls(df, reference_df=None):
    ref = reference_df if reference_df is not None else df
    df_filled = df.copy()
    for c in df_filled.columns:
        if df_filled[c].isnull().any():
            if pd.api.types.is_numeric_dtype(df_filled[c]):
                df_filled[c] = df_filled[c].fillna(ref[c].median())
            else:
                mode = ref[c].mode()
                if len(mode) > 0:
                    df_filled[c] = df_filled[c].fillna(mode[0])
    return df_filled

#Encode and drop string columns
def encode_and_drop_strings(df):
    df_enc, _ = code_categorical_variables(df.copy())
    str_cols = [c for c in df_enc.columns
                if not pd.api.types.is_numeric_dtype(df_enc[c])
                and not pd.api.types.is_bool_dtype(df_enc[c])
                and not pd.api.types.is_datetime64_any_dtype(df_enc[c])]
    return df_enc.drop(columns=str_cols)

#Null value imputation
def impute_null_values(data_split, model_type, target_variable=None):
    """
    Imputes null values based on null percentage per column.
    Columns with <= 5% nulls: univariate imputation (median/mode),
    compared against row dropping using a base model.
    Columns with > 5% nulls: multivariate imputation (MissForest).
    """
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "--- Imputing null values...")
    X_train, y_train = data_split[0]
    X_val,   y_val   = data_split[1]
    X_test,  y_test  = data_split[2]

    write_document(REPORT_FILE, "Null percentages per column in X_train:")
    null_pcts = X_train.isnull().mean() * 100
    write_document(REPORT_FILE, null_pcts[null_pcts > 0].to_string())

    # --- Pre-encode and drop string columns 
    X_train_enc_base = encode_and_drop_strings(fill_all_nulls(X_train))
    X_val_enc_base   = encode_and_drop_strings(fill_all_nulls(X_val, X_train)) if X_val is not None else None

    # --- Univariate imputation (columns with <= 5% nulls)
    for col in X_train.columns:
        null_percentage = X_train[col].isnull().mean() * 100
        if null_percentage == 0 or null_percentage > 5:
            continue

        write_document(REPORT_FILE, f"Column '{col}' has {null_percentage:.1f}% nulls. Imputing with median/mode.")

        if pd.api.types.is_numeric_dtype(X_train[col]):
            fill_val = X_train[col].median()
        else:
            fill_val = X_train[col].mode()[0]

        X_train_imputed = X_train.copy()
        X_train_imputed[col] = X_train[col].fillna(fill_val)
        X_train_dropped = X_train.dropna(subset=[col])

        y_train_imputed = y_train.loc[X_train_imputed.index] if y_train is not None else None
        y_train_dropped = y_train.loc[X_train_dropped.index] if y_train is not None else None

        # Use pre-encoded base: imputed = full base, dropped = subset of rows
        X_train_imputed_enc = X_train_enc_base.copy()
        X_train_dropped_enc = X_train_enc_base.loc[X_train_dropped.index].copy()
        X_val_enc = X_val_enc_base.copy() if X_val_enc_base is not None else None

        result = compare_dataframes(
            model_type,
            X_train_imputed_enc, X_train_dropped_enc,
            y_train_imputed, y_train_dropped,
            X_val_enc, y_val,
            target_variable
        )

        # Apply result to the REAL (unencoded) data
        if result is not None:
            winning_enc = result[0]
            X_train = X_train_imputed if winning_enc.index.equals(X_train_imputed_enc.index) else X_train_dropped
            y_train = y_train_imputed if winning_enc.index.equals(X_train_imputed_enc.index) else y_train_dropped
        else:
            X_train = X_train_dropped
            y_train = y_train_dropped

        # Apply same decision to val and test
        won_imputation = X_train.index.equals(X_train_imputed.index)
        if X_val is not None:
            if won_imputation:
                X_val[col] = X_val[col].fillna(fill_val)
            else:
                X_val = X_val.dropna(subset=[col])
                y_val = y_val.loc[X_val.index] if y_val is not None else None

        if X_test is not None:
            if won_imputation:
                X_test[col] = X_test[col].fillna(fill_val)
            else:
                X_test = X_test.dropna(subset=[col])
                y_test = y_test.loc[X_test.index] if y_test is not None else None

    # --- Multivariate imputation (columns with > 5% nulls remaining)
    if X_train.isnull().sum().sum() > 0:
        write_document(REPORT_FILE, "Columns with more than 5% nulls detected. Applying multivariate imputation (MissForest).")
        write_document(REPORT_FILE, f"Columns with nulls: {X_train.columns[X_train.isnull().any()].tolist()}")

        categorical_cols = [
            col for col in X_train.columns
            if not pd.api.types.is_numeric_dtype(X_train[col])
            and not pd.api.types.is_bool_dtype(X_train[col])
            and not pd.api.types.is_datetime64_any_dtype(X_train[col])
        ]

        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            all_values = X_train[col].dropna().tolist()
            if X_val is not None:
                all_values += X_val[col].dropna().tolist()
            if X_test is not None:
                all_values += X_test[col].dropna().tolist()
            le.fit(all_values)
            X_train[col] = X_train[col].apply(
                lambda x: le.transform([x])[0] if pd.notna(x) else np.nan
            )
            encoders[col] = le

        original_dtypes = X_train.dtypes.copy()
        original_columns = X_train.columns.tolist()
        X_train = pd.DataFrame(X_train.astype(float).values, columns=original_columns)

        mf = MissForest(categorical=categorical_cols if categorical_cols else None)
        mf.fit(x=X_train)
        X_train = mf.transform(x=X_train)

        for col in X_train.columns:
            if col not in categorical_cols:
                try:
                    X_train[col] = X_train[col].astype(original_dtypes[col])
                except Exception:
                    pass

        for col, le in encoders.items():
            X_train[col] = le.inverse_transform(X_train[col].astype(int))

        write_document(REPORT_FILE, "Multivariate imputation completed successfully.")

        for X_split, is_val in [(X_val, True), (X_test, False)]:
            if X_split is not None and X_split.isnull().sum().sum() > 0:
                for col, le in encoders.items():
                    X_split[col] = X_split[col].apply(
                        lambda x: le.transform([x])[0] if pd.notna(x) else np.nan
                    )
                X_split = pd.DataFrame(X_split.astype(float).values, columns=X_split.columns.tolist())
                X_split = mf.transform(x=X_split)
                for col, le in encoders.items():
                    X_split[col] = le.inverse_transform(X_split[col].astype(int))
                if is_val:
                    X_val = X_split
                else:
                    X_test = X_split

    return ((X_train, y_train), (X_val, y_val), (X_test, y_test))

#Code categorical variables
def code_categorical_variables(df, target_variable=None):
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "--- Coding categorical variables...")
    encoded_cols = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) \
        and not pd.api.types.is_bool_dtype(df[col]) \
        and not pd.api.types.is_datetime64_any_dtype(df[col]):
            if target_variable and col == target_variable:
                #Code target variable using label encoding
                df[col + '_encoded'] = df[col].astype('category').cat.codes
                encoded_cols.append(col + '_encoded')
                write_document(REPORT_FILE, f"Column '{col}' is the target variable. Coded using label encoding as '{col}_encoded'.")

            elif df[col].nunique() <= 4:
                # One-hot encoding keeping the original column
                unique_vals = sorted(df[col].dropna().unique())
                for val in unique_vals[1:]:  # Skip first value
                    df[f"{col}_{val}"] = (df[col] == val).astype(int)
                    encoded_cols.append(f"{col}_{val}")
                    write_document(REPORT_FILE, f"Column '{col}' has {df[col].nunique()} unique values. Coded using one-hot encoding as '{col}_{val}' for value '{val}'.")

            elif df[col].nunique() > 4:
                #Code using frequency encoding
                freq_encoding = df[col].value_counts()
                df[col + '_encoded'] = df[col].map(freq_encoding)
                encoded_cols.append(col + '_encoded')
                write_document(REPORT_FILE, f"Column '{col}' has {df[col].nunique()} unique values. Coded using frequency encoding as '{col}_encoded'.")
        else:
            #No coding needed
            print(f"Column '{col}' is not a categorical variable. No coding needed.")
            write_document(REPORT_FILE, f"Column '{col}' is not a categorical variable. No coding needed.")

    
    return df, encoded_cols

#Outlier detection and removal
def detect_and_remove_outliers(df):
    """
    Detects and removes outliers from the full dataset using Isolation Forest
    before the train/val/test split. To handle NaN values (which IsolationForest
    does not support), a temporary median imputation is applied solely for outlier
    detection. The outlier mask is then used to filter the original unimputed data,
    preserving real NaN values for proper imputation later in the pipeline.
    Parameters:
        - df: full DataFrame before split
    Returns:
        - df with outlier rows removed, NaN values preserved
    """

    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")

    REPORT_FILE = config.get("PATHS", "path_report")
    write_document(REPORT_FILE, "--- Detecting and removing outliers...")

    # Encode categoricals temporarily
    df_temp, _ = code_categorical_variables(df.copy())

    # Temporary median imputation only for outlier detection
    num_cols = df_temp.select_dtypes(
        include=['float64', 'int64', 'Float64', 'Int64']
    ).columns
    df_temp[num_cols] = df_temp[num_cols].fillna(df_temp[num_cols].median())
    write_document(REPORT_FILE, f"Temporary median imputation applied to numerical columns for outlier detection: {num_cols.tolist()}")

    # Fit and predict on the temporarily cleaned data
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(df_temp[num_cols])
    mask = model.predict(df_temp[num_cols]) == 1
    write_document(REPORT_FILE, f"Outlier detection completed. {len(df) - mask.sum()} outliers detected and removed.")

    # Apply mask to the ORIGINAL df
    write_document(REPORT_FILE, f"Final dataset shape after outlier removal: {df.reset_index(drop=True)[mask].shape}")
    return df.reset_index(drop=True)[mask]

# Dataset split
def dataset_split(X, y, stratify = False):   
    """
    The function dataset_split divides the dataset into train, test and 
    validation set, having a proportion of 70%, 10% & 20%.
    Parameters:
        - X: variables without target
        - y: target
    Returns:
        - the three sets separated the target and the other variables
    """
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.20,                   # 20% Testing
        random_state=42,
        stratify=y if stratify else None  # Maintain the proportion
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.125,                       # 10% Validation and 70% Training
        random_state=42,
        stratify=y_temp if stratify else None  # Mantain the proportion
    )

    write_document(REPORT_FILE, f"--- Dataset split into train, validation and test sets.")
    write_document(REPORT_FILE, f"Training set shape: {X_train.shape}, Validation set shape: {X_val.shape}, Test set shape: {X_test.shape}")

    return ((X_train, y_train), (X_val, y_val), (X_test, y_test) )

#Inbalanced data management
def manage_imbalanced_data(X_train, y_train, X_test, y_test):
    """
    The function will manage imbalanced data in the training set using SMOTEENN, 
    ADASYN, and SMOTETomek. It will return the training set with the best 
    performance based on f1-score and accuracy. If the performance is equal, it 
    will return the original training set.
    Parameters:
        X_train: Training features
        y_train: Training labels
        X_test: Testing features
        y_test: Testing labels
    Returns:
        The training set with the best performance.
    """
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    write_document(REPORT_FILE, "--- Managing imbalanced data...")

    #SMOTEEN
    write_document(REPORT_FILE, "Applying SMOTEENN...")
    smote_enn = SMOTEENN(random_state=42, n_jobs=-1)
    X_train_smoteenn, y_train_smoteenn = smote_enn.fit_resample(X_train, y_train)
    write_document(REPORT_FILE, "Distribution for SMOTEENN ---")
    write_document(REPORT_FILE, (pd.Series(y_train_smoteenn).value_counts()).to_string())

    #ADASYN
    write_document(REPORT_FILE, "Applying ADASYN...")
    adasyn = ADASYN(random_state=42)
    X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train, y_train)
    write_document(REPORT_FILE, "Distribution for ADASYN ---")
    write_document(REPORT_FILE, (pd.Series(y_train_adasyn).value_counts()).to_string())

    #SOMOTETomek
    write_document(REPORT_FILE, "Applying SMOTETomek...")
    smote_tomek = SMOTETomek(random_state=42, n_jobs=-1)
    X_train_tomek, y_train_tomek = smote_tomek.fit_resample(X_train, y_train)
    write_document(REPORT_FILE, "Distribution for SMOTETomek ---")
    write_document(REPORT_FILE, (pd.Series(y_train_tomek).value_counts()).to_string())

    #Compare the results and return the best one
    final_X_train, final_y_train = X_train, y_train
    write_document(REPORT_FILE, "Comparing results...")
    result = compare_dataframes_classification(X_train, y_train, X_train_smoteenn, y_train_smoteenn, X_test, y_test)
    final_X_train, final_y_train = (final_X_train, final_y_train) if result is None else result
    result = compare_dataframes_classification(final_X_train, final_y_train, X_train_adasyn, y_train_adasyn, X_test, y_test) 
    final_X_train, final_y_train = (final_X_train, final_y_train) if result is None else result
    result = compare_dataframes_classification(final_X_train, final_y_train, X_train_tomek, y_train_tomek, X_test, y_test)
    final_X_train, final_y_train = (final_X_train, final_y_train) if result is None else result

    if(final_X_train.equals(X_train) and final_y_train.equals(y_train)):
        write_document(REPORT_FILE, "The training set doesn't improve when balanced.")
    else:
        write_document(REPORT_FILE, "The training set has been balanced.")
        if(final_X_train.equals(X_train_smoteenn) and final_y_train.equals(y_train_smoteenn)):
            write_document(REPORT_FILE, "The best performance was obtained with SMOTEENN.")
        elif(final_X_train.equals(X_train_adasyn) and final_y_train.equals(y_train_adasyn)):
            write_document(REPORT_FILE, "The best performance was obtained with ADASYN.")
        elif(final_X_train.equals(X_train_tomek) and final_y_train.equals(y_train_tomek)):
            write_document(REPORT_FILE, "The best performance was obtained with SMOTETomek.")

    return final_X_train, final_y_train

#Scaling and normalization numerical variables
def scale_and_normalize_numerical_variables(X_train, X_test):
    """
    The function will scale and normalize numerical variables in the DataFrame 
    using robust scaling. It will return a new DataFrame with the scaled and 
    normalized numerical variables.
    """
    config = configparser.ConfigParser()
    config.read("config.ini", encoding="utf-8")
    REPORT_FILE = config.get("PATHS", "path_report")

    # Apply robust scaling to numerical variables
    scaler = RobustScaler()
    numerical_cols = X_train.select_dtypes(include=['float64', 'int64', 'Float64', 'Int64']).columns
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    if X_test is not None:
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    write_document(REPORT_FILE, f"--- Scaled and normalized numerical variables: {numerical_cols.tolist()}")
    return X_train, X_test


