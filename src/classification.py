
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef

def compare_dataframes_classification(X_train1, y_train1, X_train2, y_train2, X_test, y_test):
    """Compares two training sets using a Random Forest classifier.

    Trains one model per training set and evaluates both on the same test
    set. The comparison is done in order: MCC first, then F1-score, then
    accuracy. Returns the training set whose model performs best.

    Args:
        X_train1 (pd.DataFrame): Feature matrix of the first training set.
        y_train1 (pd.Series): Labels of the first training set.
        X_train2 (pd.DataFrame): Feature matrix of the second training set.
        y_train2 (pd.Series): Labels of the second training set.
        X_test (pd.DataFrame): Feature matrix of the test set.
        y_test (pd.Series): Labels of the test set.

    Returns:
        tuple: (X_train, y_train) of the best performing training set,
            or None if both perform equally across all metrics.
    """
    
    model = RandomForestClassifier(random_state=42)

    # ----------- Train the models
    model1 = model.fit(X_train1, y_train1)
    model2 = model.fit(X_train2, y_train2)

    # ----------- Evaluate the models

    #Mathews correlation coefficient
    mcc_df1 = matthews_corrcoef(y_test, model1.predict(X_test))
    mcc_df2 = matthews_corrcoef(y_test, model2.predict(X_test))

    #F1-score
    if (y_train1.nunique() == 2):
        #f1-score for binary classification
        f1_score_df1 = f1_score(y_test, model1.predict(X_test), average='binary')
        f1_score_df2 = f1_score(y_test, model2.predict(X_test), average='binary')
    else:
        #f1-score Macro for multi-class classification
        f1_score_df1 = f1_score(y_test, model1.predict(X_test), average='macro')
        f1_score_df2 = f1_score(y_test, model2.predict(X_test), average='macro')

    # Accuracy
    accuracy_df1 = model1.score(X_test, y_test)
    accuracy_df2 = model2.score(X_test, y_test)

    # First round of comparison based on mathews correlation coefficient
    if mcc_df1 > mcc_df2:
        return X_train1, y_train1
    elif mcc_df2 > mcc_df1:
        return X_train2, y_train2
    else:
        # Second round of comparison based on f1-score
        if f1_score_df1 > f1_score_df2:
            return X_train1, y_train1
        elif f1_score_df2 > f1_score_df1:
            return X_train2, y_train2
        else:
            # Third round of comparison based on accuracy
            if accuracy_df1 > accuracy_df2:
                return X_train1, y_train1
            elif accuracy_df2 > accuracy_df1:
                return X_train2, y_train2

    return None