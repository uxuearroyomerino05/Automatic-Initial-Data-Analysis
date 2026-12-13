"""Fixed texts that help to interpret the results.

Each function looks at the values and chooses a text depending on fixed
thresholds. The texts are in Spanish (ES) and English (EN).
"""

from i18n import number

HIGH_NULLS = 50.0
MULTIVARIATE_LIMIT = 5.0
STRONG_CORRELATION = 0.7
MODERATE_CORRELATION = 0.3
WEAK_CORRELATION = 0.1
HIGH_IMPUTATION_ERROR = 0.8
OUTLIERS_HIGH = 10.0
IMBALANCE_LIMIT = 0.5
OVERFITTING_GAP = 0.1


def pick(spanish, english, lang):
    """Chooses the text of the language.

    Args:
        spanish (str): Text in Spanish.
        english (str): Text in English.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: The text in the chosen language.
    """

    if lang == "ES":
        return spanish
    return english


def join(parts):
    """Joins sentences that are not empty.

    Args:
        parts (list[str]): Sentences.

    Returns:
        str: Sentences joined with a space.
    """

    kept = []
    for part in parts:
        if part:
            kept.append(part)
    return " ".join(kept)


# ----------------------------------------------------------------------
# Phase 1: initial analysis
# ----------------------------------------------------------------------
def initial_analysis(missing, n_rows, lang):
    """Interprets the null values found in the initial analysis.

    Args:
        missing (pd.Series): Null values per variable.
        n_rows (int): Number of rows.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    with_nulls = missing[missing > 0]
    if len(with_nulls) == 0:
        return pick("No hay valores nulos en el dataset: la fase de nulos no tendrá que imputar nada.",
                    "There are no null values in the dataset: the null values phase will not impute anything.", lang)

    parts = [pick(f"Hay **{len(with_nulls)} variables con nulos**.", f"There are **{len(with_nulls)} variables with nulls**.", lang)]
    for column in with_nulls.index:
        percentage = 100 * with_nulls[column] / n_rows
        value = number(percentage, 1, lang)
        if percentage > HIGH_NULLS:
            parts.append(pick(
                f"**{column}** tiene un {value} % de nulos: es tan alto que conviene plantearse descartarla en la fase 4.",
                f"**{column}** has {value} % nulls: it is so high that it may be better to discard it in phase 4.", lang))
        elif percentage > MULTIVARIATE_LIMIT:
            parts.append(pick(f"**{column}** ({value} %) irá a imputación multivariable.",
                              f"**{column}** ({value} %) will use multivariate imputation.", lang))
        else:
            parts.append(pick(f"**{column}** ({value} %) irá a imputación univariable.",
                              f"**{column}** ({value} %) will use univariate imputation.", lang))
    return join(parts)


# ----------------------------------------------------------------------
# Phase 2: cleaning
# ----------------------------------------------------------------------
def cleaning(details, lang):
    """Interprets the result of the cleaning.

    Args:
        details (dict): Details returned by clean_data.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    parts = []
    marked = 0
    for count in details["replaced"].values():
        marked = marked + count
    if marked > 0:
        parts.append(pick(f"Se han marcado **{marked} valores** como nulos: ahora se tratarán en la fase de nulos.",
                          f"**{marked} values** were marked as null: they will be handled in the null values phase.", lang))
    else:
        parts.append(pick("No se ha encontrado ningún valor nulo especial.", "No special null value was found.", lang))
    if details["duplicates"] > 0:
        parts.append(pick(f"Se han eliminado **{details['duplicates']} filas duplicadas**, que contarían doble en los modelos.",
                          f"**{details['duplicates']} duplicated rows** were removed, they would count twice in the models.", lang))
    if len(details["warnings"]) > 0:
        parts.append(pick("Algún tipo no se ha podido aplicar tal cual: revisa los avisos.",
                          "Some types could not be applied as chosen: check the warnings.", lang))
    return join(parts)


# ----------------------------------------------------------------------
# Phase 3: null values
# ----------------------------------------------------------------------
def imputation(details, lang):
    """Interprets the imputation of the null values.

    Args:
        details (dict): Details returned by handle_null_values.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    if len(details["percentages"]) == 0:
        return pick("No había nulos, así que los datos no cambian.", "There were no nulls, so the data does not change.", lang)

    parts = [pick("Ya no queda ningún nulo.", "There are no nulls left.", lang)]
    scores = details["multivariate"]["scores"]
    best = details["multivariate"]["best"]
    if best is not None and scores.get(best) is not None:
        error = scores[best]
        value = number(error, 2, lang)
        if error >= HIGH_IMPUTATION_ERROR:
            parts.append(pick(
                f"Un error de imputación de {value} es **alto** (1 equivale a no mejorar a rellenar con la media): los valores imputados son poco fiables.",
                f"An imputation error of {value} is **high** (1 means no better than filling with the mean): the imputed values are not very reliable.", lang))
        elif error >= 0.5:
            parts.append(pick(f"Un error de imputación de {value} es **moderado**.",
                              f"An imputation error of {value} is **moderate**.", lang))
        else:
            parts.append(pick(f"Un error de imputación de {value} es **bajo**: MissForest predice bien los huecos.",
                              f"An imputation error of {value} is **low**: MissForest predicts the gaps well.", lang))
    for column in details["percentages"].index:
        if details["percentages"][column] > HIGH_NULLS:
            parts.append(pick(f"**{column}** tenía más de un {int(HIGH_NULLS)} % de nulos: puedes descartarla en la siguiente fase.",
                              f"**{column}** had more than {int(HIGH_NULLS)} % nulls: you can discard it in the next phase.", lang))
    return join(parts)


def imputation_logic(column, percentage, info, multivariate, lang):
    """Explains step by step how a variable was imputed.

    Args:
        column (str): Name of the variable.
        percentage (float): Percentage of nulls.
        info (dict or None): Univariate details of the variable.
        multivariate (dict): Multivariate details.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Explanation in markdown (numbered steps).
    """

    value = number(percentage, 2, lang)
    if info is not None:
        lines = [pick(f"1. El porcentaje de nulos ({value} %) es menor o igual al 5 %: se usa imputación univariable.",
                      f"1. The percentage of nulls ({value} %) is 5 % or less: univariate imputation is used.", lang)]
        if info["kind"] == "numeric":
            lines.append(pick("2. Es numérica: se comparan la media, la mediana y la moda.",
                              "2. It is numeric: the mean, the median and the mode are compared.", lang))
            lines.append(pick("3. Para cada método se mide cuánto cambia su correlación con las demás variables numéricas.",
                              "3. For each method the change in its correlation with the other numeric variables is measured.", lang))
        elif info["kind"] == "bool":
            lines.append(pick("2. Es booleana: se usa la moda.", "2. It is boolean: the mode is used.", lang))
        else:
            lines.append(pick("2. Es categórica: se comparan la moda y una extracción aleatoria de los valores observados.",
                              "2. It is categorical: the mode and a random draw of the observed values are compared.", lang))
            lines.append(pick("3. Para cada método se mide cuánto cambia su asociación (V de Cramer) con las demás categóricas.",
                              "3. For each method the change in its association (Cramer's V) with the other categorical variables is measured.", lang))
        if len(info["scores"]) == 0:
            lines.append(pick("4. No había otras variables con las que comparar, así que se usa el método por defecto.",
                              "4. There were no other variables to compare with, so the default method is used.", lang))
        else:
            lines.append(pick("4. Se queda el método que menos cambia la relación con el resto.",
                              "4. The method that changes the relation with the rest the least is kept.", lang))
        lines.append(pick(f"5. Resultado: {info['filled']} valores rellenados con «{info['method']}».",
                          f"5. Result: {info['filled']} values filled with '{info['method']}'.", lang))
        return "\n".join(lines)

    lines = [pick(f"1. El porcentaje de nulos ({value} %) es mayor que el 5 %: se usa imputación multivariable.",
                  f"1. The percentage of nulls ({value} %) is higher than 5 %: multivariate imputation is used.", lang),
             pick("2. Se ocultan un 10 % de los valores conocidos y se imputan con cada configuración de MissForest (LightGBM y Random Forest).",
                  "2. 10 % of the known values are hidden and imputed with each MissForest configuration (LightGBM and Random Forest).", lang),
             pick("3. Se compara el valor imputado con el real (RMSE normalizado o tasa de error) y se queda la configuración con menos error.",
                  "3. The imputed value is compared with the real one (normalized RMSE or error rate) and the configuration with less error is kept.", lang)]
    best = multivariate.get("best")
    if best is not None:
        lines.append(pick(f"4. Resultado: imputada con **{best}**, después de las variables univariables.",
                          f"4. Result: imputed with **{best}**, after the univariate variables.", lang))
    else:
        lines.append(pick("4. MissForest no se pudo evaluar: se rellenó con la mediana o la moda.",
                          "4. MissForest could not be evaluated: it was filled with the median or the mode.", lang))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Phase 4: target
# ----------------------------------------------------------------------
def target(model_type, target_variable, n_classes, lang):
    """Explains what the chosen target means.

    Args:
        model_type (str): 'classification', 'regression' or 'clustering'.
        target_variable (str or None): Target or reference variable.
        n_classes (int or None): Number of classes of the target.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    if model_type == "clustering":
        if target_variable is None:
            return pick("Sin variable de referencia solo se usarán las métricas internas (Silhouette, Calinski-Harabasz y Davies-Bouldin).",
                        "Without a reference variable only the internal metrics will be used (Silhouette, Calinski-Harabasz and Davies-Bouldin).", lang)
        return pick(f"**{target_variable}** solo se usa para comparar los clústeres con grupos reales (ARI y NMI), no para crearlos.",
                    f"**{target_variable}** is only used to compare the clusters with real groups (ARI and NMI), not to create them.", lang)
    if model_type == "regression":
        return pick(f"**{target_variable}** es numérica: es un problema de **regresión**. Se usarán Linear Regression, RANSAC, Theil-Sen y Huber.",
                    f"**{target_variable}** is numeric: it is a **regression** problem. Linear Regression, RANSAC, Theil-Sen and Huber will be used.", lang)
    if n_classes == 2:
        return pick(f"**{target_variable}** tiene 2 clases: es **clasificación binaria**. Se usarán SVM, CART, Random Forest y Naive Bayes.",
                    f"**{target_variable}** has 2 classes: it is **binary classification**. SVM, CART, Random Forest and Naive Bayes will be used.", lang)
    return pick(f"**{target_variable}** tiene {n_classes} clases: es **clasificación multiclase**. Se usarán XGBoost, Random Forest, Histogram-Based Gradient Boosting y SVM uno contra uno.",
                f"**{target_variable}** has {n_classes} classes: it is **multi-class classification**. XGBoost, Random Forest, Histogram-Based Gradient Boosting and one vs one SVM will be used.", lang)


# ----------------------------------------------------------------------
# Phase 5: correlation and outliers
# ----------------------------------------------------------------------
def strength(value, lang):
    """Names the strength of an association or correlation.

    Args:
        value (float): Absolute value between 0 and 1.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Name of the strength.
    """

    if value >= 0.5:
        return pick("fuerte", "strong", lang)
    if value >= MODERATE_CORRELATION:
        return pick("moderada", "moderate", lang)
    if value >= WEAK_CORRELATION:
        return pick("débil", "weak", lang)
    return pick("despreciable", "negligible", lang)


def chi_square(results, target_variable, lang):
    """Interprets the Chi-square tests and Cramer's V.

    Args:
        results (dict): Results of the Chi-square tests by pair.
        target_variable (str or None): Target variable.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    parts = []
    with_target = []
    for (col1, col2), result in results.items():
        if target_variable in (col1, col2):
            other = col2
            if col2 == target_variable:
                other = col1
            with_target.append((other, result))
    if len(with_target) == 0:
        best_pair = None
        best_value = -1.0
        for pair, result in results.items():
            if result["cramers_v"] > best_value:
                best_value = result["cramers_v"]
                best_pair = pair
        if best_pair is None:
            return ""
        return pick(f"La asociación más alta es **{best_pair[0]} – {best_pair[1]}** (V = {number(best_value, 2, lang)}, {strength(best_value, lang)}).",
                    f"The highest association is **{best_pair[0]} – {best_pair[1]}** (V = {number(best_value, 2, lang)}, {strength(best_value, lang)}).", lang)
    for other, result in with_target:
        value = result["cramers_v"]
        if result["significant"]:
            parts.append(pick(f"**{other}** tiene una asociación {strength(value, lang)} con {target_variable} (V = {number(value, 2, lang)}).",
                              f"**{other}** has a {strength(value, lang)} association with {target_variable} (V = {number(value, 2, lang)}).", lang))
        else:
            parts.append(pick(f"**{other}** no tiene una asociación significativa con {target_variable} (p ≥ 0,05).",
                              f"**{other}** has no significant association with {target_variable} (p ≥ 0.05).", lang))
    return join(parts)


def correlation(matrix, target_variable, lang):
    """Interprets the correlation matrix.

    Args:
        matrix (pd.DataFrame): Correlation matrix.
        target_variable (str or None): Target variable.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    parts = []
    if target_variable in matrix.columns:
        values = matrix[target_variable].drop(target_variable).abs().sort_values(ascending=False)
        if len(values) > 0:
            top = values.index[0]
            top_value = float(matrix.loc[top, target_variable])
            if abs(top_value) >= MODERATE_CORRELATION:
                parts.append(pick(f"La variable más correlacionada con {target_variable} es **{top}** (r = {number(top_value, 2, lang)}, {strength(abs(top_value), lang)}).",
                                  f"The variable most correlated with {target_variable} is **{top}** (r = {number(top_value, 2, lang)}, {strength(abs(top_value), lang)}).", lang))
            else:
                parts.append(pick(f"Ninguna variable numérica tiene una correlación fuerte con {target_variable} (|r| < 0,3). La más alta es **{top}** ({number(top_value, 2, lang)}).",
                                  f"No numeric variable has a strong correlation with {target_variable} (|r| < 0.3). The highest is **{top}** ({number(top_value, 2, lang)}).", lang))
    pairs = []
    columns = list(matrix.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            if columns[i] == target_variable or columns[j] == target_variable:
                continue
            value = matrix.iloc[i, j]
            if abs(value) >= STRONG_CORRELATION:
                pairs.append(f"{columns[i]} – {columns[j]} ({number(value, 2, lang)})")
    if len(pairs) > 0:
        parts.append(pick(f"Hay **multicolinealidad** (|r| ≥ 0,7) entre: {', '.join(pairs)}. Puede que no haga falta usar ambas variables.",
                          f"There is **multicollinearity** (|r| ≥ 0.7) between: {', '.join(pairs)}. Both variables may not be needed.", lang))
    else:
        parts.append(pick("No hay multicolinealidad preocupante (|r| < 0,7).", "There is no worrying multicollinearity (|r| < 0.7).", lang))
    return join(parts)


def outliers(removed, total, lang):
    """Interprets the number of outliers removed.

    Args:
        removed (int): Rows removed.
        total (int): Rows before the removal.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    percentage = 100 * removed / max(total, 1)
    value = number(percentage, 1, lang)
    if percentage > OUTLIERS_HIGH:
        return pick(f"Se ha eliminado un {value} % de las filas: es mucho, revisa la tabla por si son casos reales importantes.",
                    f"{value} % of the rows were removed: it is a lot, check the table in case they are important real cases.", lang)
    return pick(f"Se ha eliminado un {value} % de las filas, las más raras según Isolation Forest. Suelen ser casos reales pero poco frecuentes; revisa la tabla.",
                f"{value} % of the rows were removed, the most unusual ones for Isolation Forest. They are usually real but rare cases; check the table.", lang)


# ----------------------------------------------------------------------
# Phase 6: selection
# ----------------------------------------------------------------------
def selection(details, predictors, lang):
    """Interprets the predictor selection.

    Args:
        details (dict): Details returned by select_predictors.
        predictors (list[str]): Selected predictors.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    if details["method"] == "manual":
        return pick(f"Has elegido a mano **{len(predictors)} variables predictoras**.",
                    f"You chose **{len(predictors)} predictive variables** by hand.", lang)
    parts = [pick(f"Se quedan **{len(predictors)} variables** con un efecto significativo (p < 0,05) sobre el objetivo.",
                  f"**{len(predictors)} variables** with a significant effect (p < 0.05) on the target are kept.", lang)]
    if len(predictors) <= 1:
        parts.append(pick("Con una sola variable los modelos tendrán poca información: revisa si alguna variable descartada debería volver.",
                          "With a single variable the models will have little information: check if a discarded variable should come back.", lang))
    return join(parts)


# ----------------------------------------------------------------------
# Phase 7: preparation
# ----------------------------------------------------------------------
def balance(ratio, imbalanced, best, lang):
    """Interprets the balance of the classes.

    Args:
        ratio (float): Smallest class / biggest class.
        imbalanced (bool): True if the ratio is below the limit.
        best (str or None): Best balancing technique.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    value = number(ratio, 3, lang)
    if not imbalanced:
        return pick(f"El ratio es {value}, mayor que 0,5: las clases se consideran **equilibradas**. No se aplica balanceo y se usa Accuracy.",
                    f"The ratio is {value}, higher than 0.5: the classes are **balanced**. No balancing is applied and Accuracy is used.", lang)
    return pick(f"El ratio es {value}, menor que 0,5: las clases están **desequilibradas**. Se usa Balanced Accuracy y la mejor opción de balanceo ha sido **{best}**.",
                f"The ratio is {value}, lower than 0.5: the classes are **imbalanced**. Balanced Accuracy is used and the best balancing option was **{best}**.", lang)


# ----------------------------------------------------------------------
# Phase 8: models
# ----------------------------------------------------------------------
def classification(validation, test, lang):
    """Interprets the metrics of the best classification model.

    Args:
        validation (dict): Metrics of the best model on validation.
        test (dict): Metrics of the best model on test.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    mcc = float(test.get("MCC", 0.0))
    value = number(mcc, 2, lang)
    if mcc >= 0.7:
        quality = pick("un acuerdo **muy bueno**", "a **very good** agreement", lang)
    elif mcc >= 0.5:
        quality = pick("un acuerdo **bueno**", "a **good** agreement", lang)
    elif mcc >= 0.3:
        quality = pick("un acuerdo **moderado**", "a **moderate** agreement", lang)
    elif mcc > 0.05:
        quality = pick("un acuerdo **débil**", "a **weak** agreement", lang)
    else:
        quality = pick("que el modelo **no aprende** (es como predecir al azar o siempre la misma clase)",
                       "that the model **does not learn** (like predicting randomly or always the same class)", lang)
    parts = [pick(f"Un MCC de {value} indica {quality} entre las predicciones y la realidad (0 = azar, 1 = perfecto).",
                  f"An MCC of {value} shows {quality} between the predictions and reality (0 = random, 1 = perfect).", lang)]
    gap = float(validation.get("MCC", mcc)) - mcc
    if gap > OVERFITTING_GAP:
        parts.append(pick("El resultado en test es bastante peor que en validación: puede haber **sobreajuste**.",
                          "The test result is clearly worse than the validation one: there may be **overfitting**.", lang))
    else:
        parts.append(pick("El resultado en test es parecido al de validación: **no hay señales de sobreajuste**.",
                          "The test result is similar to the validation one: **no signs of overfitting**.", lang))
    return join(parts)


def regression(validation, test, lang):
    """Interprets the metrics of the best regression model.

    Args:
        validation (dict): Metrics of the best model on validation.
        test (dict): Metrics of the best model on test.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    r2 = float(test.get("R2", 0.0))
    mape = float(test.get("MAPE", 0.0))
    if r2 >= 0.7:
        quality = pick("explica **bien**", "explains **well**", lang)
    elif r2 >= 0.3:
        quality = pick("explica **de forma moderada**", "explains **moderately**", lang)
    else:
        quality = pick("explica **poco**", "explains **little of**", lang)
    parts = [pick(f"Un R² de {number(r2, 2, lang)} indica que el modelo {quality} la variación del objetivo.",
                  f"An R² of {number(r2, 2, lang)} shows that the model {quality} the variation of the target.", lang),
             pick(f"De media se equivoca un {number(100 * mape, 1, lang)} % (MAPE).",
                  f"On average it is wrong by {number(100 * mape, 1, lang)} % (MAPE).", lang)]
    gap = float(validation.get("R2", r2)) - r2
    if gap > OVERFITTING_GAP:
        parts.append(pick("El R² de test es bastante peor que el de validación: puede haber **sobreajuste** o pocos datos.",
                          "The test R² is clearly worse than the validation one: there may be **overfitting** or little data.", lang))
    return join(parts)


def hopkins(value, lang):
    """Interprets the Hopkins statistic.

    Args:
        value (float): Hopkins statistic.
        lang (str): 'ES' or 'EN'.

    Returns:
        tuple: (level 'ok', 'weak' or 'none', interpretation).
    """

    shown = number(value, 3, lang)
    if value >= 0.75:
        return "ok", pick(f"**Tendencia clara** ({shown} ≥ 0,75): es muy probable que existan grupos en los datos.",
                          f"**Clear tendency** ({shown} ≥ 0.75): it is very likely that there are groups in the data.", lang)
    if value >= 0.5:
        return "weak", pick(f"**Tendencia débil.** El valor ({shown}) está por debajo de 0,75: los datos se parecen bastante a una distribución aleatoria. Los clústeres pueden no ser muy significativos. Puedes continuar igualmente o volver atrás y cambiar las variables.",
                            f"**Weak tendency.** The value ({shown}) is below 0.75: the data looks quite like a random distribution. The clusters may not be very meaningful. You can continue anyway or go back and change the variables.", lang)
    return "none", pick(f"**Sin tendencia a formar clústeres** ({shown} < 0,5): los datos están distribuidos de forma regular. No cumple el requisito; los clústeres que salgan probablemente no tengan sentido.",
                        f"**No clustering tendency** ({shown} < 0.5): the data is regularly distributed. It does not meet the requirement; the clusters will probably not be meaningful.", lang)


def clusters_number(n_kmeans, n_gmm, lang):
    """Interprets the number of clusters chosen by the elbow and BIC.

    Args:
        n_kmeans (int): Clusters of the elbow method.
        n_gmm (int): Components of the BIC method.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    if n_kmeans == n_gmm:
        return pick(f"El codo y el BIC coinciden en **{n_kmeans} grupos**: es una buena señal de que ese número es adecuado.",
                    f"The elbow and BIC agree on **{n_kmeans} groups**: it is a good sign that this number is right.", lang)
    return pick(f"El codo elige **k = {n_kmeans}** y el BIC **{n_gmm} componentes**. Que no coincidan es normal: GMM permite formas elípticas.",
                f"The elbow chooses **k = {n_kmeans}** and BIC **{n_gmm} components**. It is normal that they differ: GMM allows elliptical shapes.", lang)


def clustering(metrics, best, reference, lang):
    """Interprets the comparison of the clustering models.

    Args:
        metrics (pd.DataFrame): Metrics of every model.
        best (str): Best model.
        reference (str or None): Reference variable.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    silhouette = float(metrics.loc[best, "Silhouette"])
    shown = number(silhouette, 2, lang)
    if silhouette >= 0.7:
        quality = pick("una estructura **fuerte**", "a **strong** structure", lang)
    elif silhouette >= 0.5:
        quality = pick("una estructura **razonable**: los clústeres están separados, aunque no muy marcados",
                       "a **reasonable** structure: the clusters are separated, although not very clearly", lang)
    elif silhouette >= 0.25:
        quality = pick("una estructura **débil**: los clústeres se solapan bastante",
                       "a **weak** structure: the clusters overlap quite a lot", lang)
    else:
        quality = pick("que **no hay estructura** clara", "that there is **no clear structure**", lang)
    parts = [pick(f"El mejor modelo es **{best}**. Una Silhouette de {shown} indica {quality}.",
                  f"The best model is **{best}**. A Silhouette of {shown} shows {quality}.", lang)]
    noise = int(metrics.loc[best, "Noise points"])
    if noise > 0:
        parts.append(pick(f"Deja {noise} puntos como ruido (no pertenecen a ningún clúster).",
                          f"It leaves {noise} points as noise (they belong to no cluster).", lang))
    if reference is not None and "Adjusted Rand Index" in metrics.columns:
        ari = float(metrics.loc[best, "Adjusted Rand Index"])
        if ari >= 0.5:
            parts.append(pick(f"Un ARI de {number(ari, 2, lang)} indica que los clústeres **se parecen** a los grupos de {reference}.",
                              f"An ARI of {number(ari, 2, lang)} shows that the clusters **are similar** to the groups of {reference}.", lang))
        elif ari >= 0.2:
            parts.append(pick(f"Un ARI de {number(ari, 2, lang)} indica un parecido **parcial** con {reference}.",
                              f"An ARI of {number(ari, 2, lang)} shows a **partial** similarity with {reference}.", lang))
        else:
            parts.append(pick(f"Un ARI y un NMI cercanos a 0 indican que los clústeres **no se corresponden** con {reference}: la segmentación agrupa por otras variables.",
                              f"An ARI and NMI close to 0 show that the clusters **do not match** {reference}: the segmentation groups by other variables.", lang))
    return join(parts)


# ----------------------------------------------------------------------
# Phase 9: SHAP
# ----------------------------------------------------------------------
def shap_output(importance, label, lang):
    """Interprets the SHAP importance of one class or output.

    Args:
        importance (pd.Series): Mean absolute SHAP value per variable,
            sorted from high to low.
        label (str): Class or output explained (can be empty).
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    if len(importance) == 0:
        return ""
    top = importance.index[0]
    total = float(importance.sum())
    share = 0.0
    if total > 0:
        share = 100 * float(importance.iloc[0]) / total
    where = ""
    if label:
        where = pick(f" en {label}", f" for {label}", lang)
    parts = [pick(f"La variable más influyente{where} es **{top}**, con un {number(share, 0, lang)} % del impacto total.",
                  f"The most influential variable{where} is **{top}**, with {number(share, 0, lang)} % of the total impact.", lang)]
    if len(importance) > 1:
        second = importance.index[1]
        difference = abs(float(importance.iloc[0]) - float(importance.iloc[1])) / max(float(importance.iloc[0]), 1e-12)
        if difference < 0.1:
            parts.append(pick(f"**{second}** pesa casi lo mismo (diferencia < 10 %).",
                              f"**{second}** weighs almost the same (difference < 10 %).", lang))
        else:
            parts.append(pick(f"La siguiente es **{second}**.", f"The next one is **{second}**.", lang))
    parts.append(pick("En el beeswarm, el color indica el valor de la variable (rojo alto, azul bajo) y la posición si empuja la predicción hacia arriba o hacia abajo.",
                      "In the beeswarm the colour is the value of the variable (red high, blue low) and the position shows if it pushes the prediction up or down.", lang))
    return join(parts)


def surrogate(fidelity, lang):
    """Interprets the agreement of the decision tree used in clustering.

    Args:
        fidelity (float): Agreement between the tree and the clusters.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    value = number(fidelity, 3, lang)
    text = pick(f"Se entrena un árbol de decisión que predice el clúster de cada fila (acuerdo con los clústeres: **{value}**) y SHAP explica ese árbol.",
                f"A decision tree is trained to predict the cluster of each row (agreement with the clusters: **{value}**) and SHAP explains that tree.", lang)
    if fidelity < 0.9:
        text = text + " " + pick("El acuerdo es menor de 0,9: la explicación es solo aproximada.",
                                 "The agreement is below 0.9: the explanation is only approximate.", lang)
    return text


def waterfall(lang):
    """Explains how to read a waterfall graph.

    Args:
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    return pick("Cada waterfall parte del valor medio E[f(x)] y muestra cuánto suma o resta cada variable hasta llegar a la predicción de esa fila.",
                "Each waterfall starts at the mean value E[f(x)] and shows how much each variable adds or subtracts until it reaches the prediction of that row.", lang)


# ----------------------------------------------------------------------
# Phase 10: prediction
# ----------------------------------------------------------------------
def prediction(answer, lang):
    """Interprets the prediction returned by the API.

    Args:
        answer (dict): Answer of the API.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Interpretation.
    """

    task = answer.get("task")
    if task == "regression":
        return pick("Es el valor que el modelo espera para esa fila. Ten en cuenta el RMSE del modelo: el valor real puede estar a esa distancia.",
                    "It is the value the model expects for that row. Keep the RMSE of the model in mind: the real value can be that far.", lang)
    if task == "clustering":
        return pick("Es el grupo al que se parece más esa fila según el mejor modelo de clustering.",
                    "It is the group that row is most similar to according to the best clustering model.", lang)
    probabilities = answer.get("probabilities")
    if not probabilities:
        return pick("El modelo no da probabilidades, solo la clase.", "The model does not give probabilities, only the class.", lang)
    value = float(probabilities.get(answer["prediction"], 0.0))
    if value >= 0.8:
        level = pick("**alta**", "**high**", lang)
    elif value >= 0.6:
        level = pick("**moderada**", "**moderate**", lang)
    else:
        level = pick("**baja**: el modelo duda entre clases", "**low**: the model hesitates between classes", lang)
    return pick(f"La confianza del modelo en la clase «{answer['prediction']}» es {level} ({number(value, 2, lang)}).",
                f"The confidence of the model in the class '{answer['prediction']}' is {level} ({number(value, 2, lang)}).", lang)
