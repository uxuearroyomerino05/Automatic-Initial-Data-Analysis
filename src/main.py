from fields import create_folder, read_csv
from console import ask_dataset
from analysis import initial_analysis, autocorrelation_and_statistical_graph_analysis
from preprocessing import preprocess_data

import os
import configparser

from fields import write_document

# - Read configuration file
config = configparser.ConfigParser()
config.read("config.ini", encoding="utf-8")
OUTPUT_FOLDER = config.get("PATHS", "path_output")

# 0--------- Give the dataset and read the data
print("0--------- Give the dataset and read the data")
dataset = ask_dataset()
data = read_csv(dataset)

# 1--------- Create the report folder
print("1--------- Create the report folder")
folder_name = os.path.splitext(os.path.basename(dataset))[0]
FOLDER_PATH = os.path.join(OUTPUT_FOLDER, folder_name)
create_folder(FOLDER_PATH)
REPORT_FILE = os.path.join(FOLDER_PATH, "Report.txt")
# Update the configuration file with the new paths
config.set("PATHS", "path_report", REPORT_FILE)
config.set("PATHS", "path_folder", FOLDER_PATH)
with open("config.ini", "w", encoding="utf-8") as configfile:
    config.write(configfile)


# 2--------- Initial analysis 
print("2--------- Initial analysis ")
initial_analysis(data)
write_document(REPORT_FILE, "********************************************")

# 3--------- Autocorrelation and statistical graph analysis
print("3--------- Autocorrelation and statistical graph analysis")
autocorrelation_and_statistical_graph_analysis(data)
write_document(REPORT_FILE, "********************************************")


# 4--------- Preprocessing
print("4--------- Preprocessing")
data_split, model_type, target_variable = preprocess_data(data)
write_document(REPORT_FILE, "********************************************")

# 5--------- Predictor selection


# 6--------- Models creation and comparison


# 7--------- Best model final results


# 8--------- Interpretability

