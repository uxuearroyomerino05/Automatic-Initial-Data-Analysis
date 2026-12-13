# Automatic-Initial-Data-Analysis

Program that makes a first analysis of a dataset before testing and comparing
the final ML models for classification, regression or clustering.
Since version 1.0 it works as a Streamlit app (one panel per phase), the best model is saved
automatically in BentoML and it can be tested through an API.

Version 1.0

## How to run

```
pip install -r requirements.txt
streamlit run src/app.py
```

Run the command from the root folder of the project, so the colours of `.streamlit/config.toml` are used.
The console version is still available with `python src/main.py`.

The CSV file has to be in the `datasets` folder. Every run has its own folder:
`outputs/<dataset name>/<date and time>/` (the folder of the dataset is created if it does not exist).
It contains `Report.txt`, the graphs, the csv after the variable selection and the exported BentoML model.

## The app

At the top there is the name of the project, the language selector (ES / EN) and the phases.
A finished phase can be opened again, but the next one is only reached with the "Continue" button
or after filling the required fields. If a phase is applied again, the next phases are removed and
have to be done again. Every panel shows the data, graphs (they can be enlarged), calculations,
the text written in the report and an interpretation of the results based on fixed thresholds.

| Panel | Design steps | Content |
|-------|--------------|---------|
| 1. Loading and initial analysis | 1-3 | Dataset of the `datasets` folder, sample size, variables, formats, nulls and missing data heatmap |
| 2. Cleaning | 4 | General null markers (all the variables) and markers of each variable (searchable selector), type of each variable in a table (errors are handled and shown), duplicates |
| 3. Null values | 5 | Univariate (≤ 5 %) or MissForest (> 5 %) imputation, comparison of methods and the logic followed for each variable |
| 4. Target | 6 | Model type, target (or optional reference variable for clustering) and variables to discard |
| 5. Correlation and outliers | 7 | Chi-square, Cramer's V, correlation matrix, heatmaps, pairplot and the rows removed by Isolation Forest |
| 6. Variable selection | 8 | Backward elimination shown step by step, or manual selection (variables to use or to remove) |
| 7. Preparation | 9 | Split 70/10/20 (not in clustering), encoding, RobustScaler, class distribution and balancing comparison |
| 8. Models | 10-11 | Comparison table (validation), best model with the test set, classification reports; for clustering first the Hopkins statistic, then elbow, BIC, internal and external metrics |
| 9. Interpretability | 12 | SHAP beeswarm, bar, scatter, interactive force plot and 5 waterfall examples, one tab per class or cluster |
| 10. Results and API | 13 | Downloads (report, csv, graphs, model) and a form to test the BentoML service |

## BentoML and the API

When the best model is chosen it is saved automatically in the BentoML model store with the
encoders and the scaler (`aida_<dataset>:<version>`), so the API receives the original values
(for example `"Sex": "female"`). In panel 10 the app starts the service and sends the form to it.
It can also be started by hand from the `src` folder:

```
AIDA_MODEL_TAG=aida_titanic_dataset:latest bentoml serve service:AIDAService --port 3000
curl -X POST http://localhost:3000/predict -H "Content-Type: application/json" \
     -d '{"inputs": {"Pclass": 3, "Sex": "female", "Age": 26, "SibSp": 1}}'
```

For clustering the API returns the cluster. DBSCAN cannot assign new rows, so a decision tree that
reproduces its clusters is used.

## Files

- `src/app.py`: Streamlit app.
- `src/main.py` and `src/console.py`: console version.
- `src/i18n.py`: texts of the app in Spanish and English.
- `src/interpretation.py`: interpretation texts based on thresholds.
- `src/serving.py` and `src/service.py`: predictor saved in BentoML and the API service.
- The rest of the modules are the steps of the analysis (cleaning, imputation, analysis, preprocessing,
  encoding, selection, models and interpretability).

## Future improvements

- Upload a CSV directly from the browser.
- Checkbox to turn the general null markers on or off.
- Recover a row marked as outlier before removing it.

## Notes

- The distance based clustering models work with the data scaled with RobustScaler.
- For clustering, SHAP explains a decision tree trained to predict the cluster of each row.
