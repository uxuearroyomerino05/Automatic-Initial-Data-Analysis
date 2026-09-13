import numpy as np
from sklearn.linear_model import TheilSenRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score


def compare_dataframes_regression(X_train1, y_train1, X_train2, y_train2, X_test, y_test):
    """Compares two training sets using a Theil-Sen regressor.

    Trains one model per training set and evaluates both on the same test
    set. The comparison is done in order: RMSE first, then MAPE, then R2.

    Args:
        X_train1 (pd.DataFrame): Features of the first training set.
        y_train1 (pd.Series): Target values of the first training set.
        X_train2 (pd.DataFrame): Features of the second training set.
        y_train2 (pd.Series): Target values of the second training set.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target values.

    Returns:
        tuple: (X_train, y_train) of the best performing training set,
            or None if both perform equally across all metrics.
    """
    
    model = TheilSenRegressor(random_state=42)

    # ----------- Train the models
    model1 = model.fit(X_train1, y_train1)
    model2 = model.fit(X_train2, y_train2)

    # ----------- Evaluate the models
    # RMSE
    rmse_df1 = np.sqrt(mean_squared_error(y_test, model1.predict(X_test)))
    rmse_df2 = np.sqrt(mean_squared_error(y_test, model2.predict(X_test)))

    # MAPE
    mape_df1 = mean_absolute_percentage_error(y_test, model1.predict(X_test))
    mape_df2 = mean_absolute_percentage_error(y_test, model2.predict(X_test))

    # R2
    r2_df1 = r2_score(y_test, model1.predict(X_test))
    r2_df2 = r2_score(y_test, model2.predict(X_test))

    # ----------- Compare the models based on RMSE, MAPE, and R2
    #Root Mean Squared Error (RMSE)
    if rmse_df1 < rmse_df2:
        return X_train1, y_train1
    elif rmse_df2 < rmse_df1:
        return X_train2, y_train2
    else:
        #Mean Absolute Percentage Error (MAPE)
        if mape_df1 < mape_df2:
            return X_train1, y_train1
        elif mape_df2 < mape_df1:
            return X_train2, y_train2
        else:
            #R2 Score
            if r2_df1 > r2_df2:
                return X_train1, y_train1
            elif r2_df2 > r2_df1:
                return X_train2, y_train2

    return None