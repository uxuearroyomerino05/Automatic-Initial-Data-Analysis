# Changelog

## [0.1] - 2026-09-13

### Added
- Initial project structure
- Modular architecture
- Reading CSV datasets.
- Main flow from `main.py`.
- MIT licence.

### Notes
First public release of the repository.

## [0.2] - 2026-09-20

### Added
- Outputs folder
- The Report.txt file
- CHALENGELOG.md
- requirements.txt
- config.ini
### Modified
- the second analisis is done before the preprocessing
- autocorrelation_and_statistical_graph_analysis function is modified
- the path where the folder with the results is created
### Notes
In the config.ini the folder_name is changed when selecting the dataset

## [0.3] - 2026-11-22

### Added
- Full pipeline of the specification: null values handling (univariate / MissForest), target definition,
  Chi-square and Cramer's V, outliers with Isolation Forest, predictor selection (manual / backward elimination),
  data preparation, models for each problem type, metrics comparison and SHAP interpretability.
- encoding.py, imputation.py, cleaning.py, selection.py and interpretability.py.
- Hopkins statistic check before the clustering.
- Manual selection of predictors writing the variables to use or to remove.
### Modified
- main.py follows the 13 steps of the specification.
- Backward elimination, balancing comparison and imputation comparison rewritten.
- Code without lambdas, comprehensions or one-line loops.
- Models are compared with the validation set and only the best one is evaluated with the test set.
- SHAP for clustering uses a decision tree.
- Report.txt keeps accumulating the steps of every run.
- Categorical univariate imputation compares the mode and a random draw of observed values (no 'Unknown').
### Fixed
- Missing `ask_predictors`, wrong yes/no check when discarding variables, null values turned into the text 'nan',
  one-hot threshold (less than 4 categories), Cramer's V formula.

## [0.4] - 2026-11-23
All the code tested and verified

## [1.0] - 2026-12-08

### Added
- Streamlit app (`app.py`) with one panel per phase, phase bar with back navigation and
  "Continue" button, ES / EN language selector and the colour palette of the project.
- Interpretation of the results with fixed thresholds in every panel (`interpretation.py`).
- Texts of the app in Spanish and English (`i18n.py`).
- Best model saved automatically in BentoML with its encoders and scaler (`serving.py`),
  BentoML service (`service.py`) and a form to test it through the API.
- Null markers chosen for a single variable, besides the general ones.
- Backward elimination history, removed outlier rows, balancing comparison table and
  classification reports kept to be shown in the app.
- `.streamlit/config.toml` with the theme.
### Modified
- Every run is saved in its own folder: `outputs/<dataset>/<date and time>/`.
- The steps receive the choices of the user as arguments; the questions on the console are
  only in `main.py`.
- The clustering is split in two parts: Hopkins statistic and then the models.
- The SHAP step returns the files and importance of every class or cluster.

