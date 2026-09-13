from fields import create_folder, read_csv
from console import ask_dataset
from analysis import initial_analysis, autocorrelation_and_statistical_graph_analysis
from preprocessing import preprocess_data
import os

# 0--------- Give the dataset and read the data
print("0--------- Give the dataset and read the data")
dataset = ask_dataset()
data = read_csv(dataset)

# 1--------- Create the report folder
print("1--------- Create the report folder")
folder_name = os.path.splitext(os.path.basename(dataset))[0]
create_folder(folder_name)

# 2--------- Initial analysis 
print("2--------- Initial analysis ")
initial_analysis(data, folder_name)

# 3--------- Preprocessing
print("3--------- Preprocessing")
data_split, model_type, target_variable = preprocess_data(data, folder_name)

# 4--------- Autocorrelation and statistical graph analysis
print("4--------- Autocorrelation and statistical graph analysis")
autocorrelation_and_statistical_graph_analysis(data_split[0][0], data_split[0][1], model_type, folder_name)

# 5--------- Predictor selection


# 6--------- Models creation and comparison


# 7--------- Best model final results


# 8--------- Interpretability

