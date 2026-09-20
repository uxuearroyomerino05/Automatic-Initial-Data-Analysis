import pandas as pd
import os

#Read csv
def read_csv(file_name):
    """Reads a CSV file and returns it as a DataFrame.

    Args:
        file_name (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Contents of the CSV file, or None if an error occurs.
    """

    try:
        df = pd.read_csv(file_name)
        return df
    except FileNotFoundError:
        print(f"The file {file_name} was not found.")
        return None
    except pd.errors.EmptyDataError:
        print(f"The file {file_name} is empty.")
        return None
    except pd.errors.ParserError:
        print(f"An error while analyzing the file {file_name}.")
        return None
    except Exception as e:
        print(f"An error ocu¡cur while reading the file {file_name}: {e}")
        return None

# Create folder
def create_folder(folder_name):
    """Creates a folder at the given path if it does not already exist.

    Args:
        folder_name (str): Path of the folder to create.
    """

    try:
        os.makedirs(folder_name, exist_ok=True)
        print(f"Folder '{folder_name}' cretaed or already exists.")
    except Exception as e:
        print(f"An error occur while creating the folder '{folder_name}': {e}")

# Write document
def write_document(document_name, text):
    """Appends text to a document file, creating it if it does not exist.

    Args:
        document_name (str): Path to the document file.
        text (str): Text to append.
    """

    f = open(document_name, "a+")
    f.write(text+"\n")
    f.close()

# Save the pandas in a csv
def save_csv(df, file_name):
    """Saves a DataFrame to a CSV file without the index.

    Args:
        df (pd.DataFrame): DataFrame to save.
        file_name (str): Path where the CSV file will be saved.
    """

    try:
        df.to_csv(file_name, index=False)
        print(f"File save as {file_name}")
    except Exception as e:
        print(f"An error uccur while saving the file {file_name}: {e}")

#Combine the preprocessed parts in a pandas
def combine_data(X_train, X_test=None, X_val=None, y_train=None, y_test=None, y_val=None):
    """Combines feature and target splits back into a single DataFrame.

    Concatenates train, validation and test sets vertically after joining
    features and target horizontally for each split.

    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame, optional): Test features. Defaults to None.
        X_val (pd.DataFrame, optional): Validation features. Defaults to None.
        y_train (pd.Series, optional): Training labels. Defaults to None.
        y_test (pd.Series, optional): Test labels. Defaults to None.
        y_val (pd.Series, optional): Validation labels. Defaults to None.

    Returns:
        pd.DataFrame: Combined DataFrame with reset index.
    """

    # Combine the training data
    if y_train is not None:
        df_train = pd.concat([X_train, y_train], axis=1)
    else:
        df_train = X_train.copy()

    # Combine the test data if provided
    if X_test is not None:
        if y_test is not None:
            df_test = pd.concat([X_test, y_test], axis=1)
        else:
            df_test = X_test.copy()
    else:
        df_test = None

    # Combine the validation data if provided
    if X_val is not None:
        if y_val is not None:
            df_val = pd.concat([X_val, y_val], axis=1)
        else:
            df_val = X_val.copy()
    else:
        df_val = None

    # Return the combined DataFrame
    dataframe = df_train.copy()
    if df_val is not None:
        dataframe = pd.concat([dataframe, df_val], axis=0, ignore_index=True)
    if df_test is not None:
        dataframe = pd.concat([dataframe, df_test], axis=0, ignore_index=True)

    return dataframe

# Save image in folder
def save_image(image, file_name, folder_path):
    """Saves a matplotlib figure to a file inside the given folder.

    Creates the folder if it does not exist.

    Args:
        image (matplotlib.figure.Figure): Figure to save.
        file_name (str): Name of the output file including extension.
        folder_path (str): Path to the folder where the image will be saved.
    """
    
    try:
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        image_path = os.path.join(folder_path, file_name)
        image.savefig(image_path, bbox_inches='tight')
        print(f"Image save in {image_path}")
    except Exception as e:
        print(f"Error occur while saving the image: {e}")