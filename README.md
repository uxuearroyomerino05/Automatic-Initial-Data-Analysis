# Automatic-Initial-Data-Analysis

Console program that makes a first analysis of a dataset before testing and comparing
the final ML models for classification, regression or clustering.
It returns a folder with a txt file explaining the whole process and the steps taken,
the images of the graphs and the csv of the data after the variable selection.

Version 0.3

## How to run

```
pip install -r requirements.txt
python src/main.py
```

The CSV file has to be in the `datasets` folder. The results are saved in
`outputs/<dataset name>/`. `Report.txt` is never overwritten: every run adds its steps and results at the end
(the images, html and csv of a previous run on the same dataset are replaced).

## Process

1. The name of the dataset (with the extension) is asked on the console.
2. The CSV is read with pandas and the results folder is created.
3. Initial analysis: number of variables, initial format, sample size and missing data heatmap.
4. Data cleaning: the null values are marked (the user gives the names used in the dataset,
   viewing the data or the categories if needed; otherwise the most common ones are used) and the
   data type of each variable is asked on the console.
5. Null values: less or equal to 5% -> univariate imputation (the method that best keeps the
   correlation is used); more than 5% -> multivariate imputation with MissForest (the configuration
   with the lowest imputation error is used). The multivariate one is done after the univariate one.
6. The model type (classification, regression, clustering) and the target variable are defined
   (for clustering an optional reference variable) and the variables to discard are asked.
7. Correlation analysis and graphs: Chi-square, Cramer's V, correlation matrix (heatmap) and pairplot.
   Outliers are removed with Isolation Forest using an encoded copy of the data
   (one-hot if less than 4 categories, target or frequency encoding for the rest, label encoding for the target).
8. Predictive variables selection: automatic with backward elimination (p-value 0.05, using the encoded copy)
   or on the console, writing the variables to use or the variables to remove. The csv after this step is saved.
9. Data preparation: classification -> split 70/10/20 (train/validation/test), encoding, RobustScaler and
   balancing techniques (SMOTEENN, ADASYN, SMOTETomek) if the classes are imbalanced; regression -> split
   70/10/20 and encoding; clustering -> encoding (no split).
10. Models: binary (SVM, CART, Random Forest, Naive Bayes), multi-class (XGBoost, Random Forest,
    Histogram-Based Gradient Boosting, SVM one vs one), regression (Linear Regression, RANSAC, Theil-Sen, Huber),
    clustering (BIRCH, DBSCAN, K-Means, Gaussian Mixture, after the Hopkins statistic).
11. The models are compared with the validation set (the best one is then evaluated with the test set).
    Metrics (Accuracy/Balanced Accuracy, Precision, Recall, F1, MCC, F1-Macro, R2, RMSE, MAPE,
    internal and external clustering metrics).
12. SHAP of the best model: beeswarm, bar, force and scatter graphs plus 5 random waterfall examples.
13. Everything is written in `Report.txt`.

## Notes

- The distance based clustering models work with the data scaled with RobustScaler.
- For clustering, SHAP explains a decision tree trained to predict the cluster of each row.
