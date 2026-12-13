"""Texts of the Streamlit app in Spanish and English."""

LANGUAGES = ["ES", "EN"]

TEXTS = {
    # ---------------- General
    "app_title": {"ES": "Automatic Initial Data Analysis", "EN": "Automatic Initial Data Analysis"},
    "app_subtitle": {"ES": "v1.0 · Análisis automático inicial de datos", "EN": "v1.0 · Automatic initial data analysis"},
    "dataset": {"ES": "Dataset", "EN": "Dataset"},
    "run": {"ES": "Ejecución", "EN": "Run"},
    "continue": {"ES": "Seguir →", "EN": "Continue →"},
    "back": {"ES": "← Volver a la fase anterior", "EN": "← Back to the previous phase"},
    "interpretation": {"ES": "Interpretación", "EN": "Interpretation"},
    "running": {"ES": "Calculando...", "EN": "Calculating..."},
    "done_in": {"ES": "Calculado en {s} s", "EN": "Calculated in {s} s"},
    "report_text": {"ES": "Texto del informe de esta fase", "EN": "Report text of this phase"},
    "future": {"ES": "Mejora futura", "EN": "Future improvement"},
    "variable": {"ES": "Variable", "EN": "Variable"},
    "rows": {"ES": "Filas", "EN": "Rows"},
    "yes": {"ES": "Sí", "EN": "Yes"},
    "no": {"ES": "No", "EN": "No"},
    "none": {"ES": "Ninguna", "EN": "None"},
    "error": {"ES": "Error", "EN": "Error"},
    "redo_warning": {
        "ES": "Si aplicas de nuevo esta fase, las fases siguientes se borran y hay que rehacerlas.",
        "EN": "If you apply this phase again, the next phases are removed and have to be done again.",
    },
    # ---------------- Phases
    "phase_1": {"ES": "Carga y análisis inicial", "EN": "Loading and initial analysis"},
    "phase_2": {"ES": "Limpieza", "EN": "Cleaning"},
    "phase_3": {"ES": "Valores nulos", "EN": "Null values"},
    "phase_4": {"ES": "Objetivo", "EN": "Target"},
    "phase_5": {"ES": "Correlación y outliers", "EN": "Correlation and outliers"},
    "phase_6": {"ES": "Selección de variables", "EN": "Variable selection"},
    "phase_7": {"ES": "Preparación", "EN": "Preparation"},
    "phase_8": {"ES": "Modelos", "EN": "Models"},
    "phase_9": {"ES": "Interpretabilidad", "EN": "Interpretability"},
    "phase_10": {"ES": "Resultados y API", "EN": "Results and API"},
    "sub_1": {"ES": "Fases 1-3 del diseño: elegir el CSV, leerlo y ver su estructura.",
              "EN": "Design steps 1-3: choose the CSV, read it and look at its structure."},
    "sub_2": {"ES": "Fase 4: marcar los valores nulos y definir el tipo de cada variable.",
              "EN": "Step 4: mark the null values and define the type of each variable."},
    "sub_3": {"ES": "Fase 5: imputación univariable (≤ 5 %) y multivariable con MissForest (> 5 %).",
              "EN": "Step 5: univariate imputation (≤ 5 %) and multivariate imputation with MissForest (> 5 %)."},
    "sub_4": {"ES": "Fase 6: elegir el tipo de modelo, la variable objetivo y las variables a descartar.",
              "EN": "Step 6: choose the model type, the target variable and the variables to discard."},
    "sub_5": {"ES": "Fase 7: pruebas estadísticas, gráficos y eliminación de outliers.",
              "EN": "Step 7: statistical tests, graphs and removal of outliers."},
    "sub_6": {"ES": "Fase 8: eliminación hacia atrás o selección manual.",
              "EN": "Step 8: backward elimination or manual selection."},
    "sub_7": {"ES": "Fase 9: división, codificación, escalado y balanceo. Se adapta al tipo de tarea.",
              "EN": "Step 9: split, encoding, scaling and balancing. It depends on the task."},
    "sub_8": {"ES": "Fases 10-11: entrenar los modelos base y compararlos.",
              "EN": "Steps 10-11: train the base models and compare them."},
    "sub_9": {"ES": "Fase 12: explicación global y de 5 ejemplos con SHAP.",
              "EN": "Step 12: global explanation and 5 examples with SHAP."},
    "sub_10": {"ES": "Fase 13: descargar los resultados y probar el modelo guardado en BentoML.",
               "EN": "Step 13: download the results and test the model saved in BentoML."},
    # ---------------- Phase 1
    "choose_dataset": {"ES": "Dataset (carpeta datasets/)", "EN": "Dataset (datasets/ folder)"},
    "load_dataset": {"ES": "Cargar dataset", "EN": "Load dataset"},
    "no_datasets": {"ES": "No hay ningún CSV en la carpeta datasets/.", "EN": "There is no CSV in the datasets/ folder."},
    "read_error": {"ES": "No se ha podido leer el dataset.", "EN": "The dataset could not be read."},
    "future_upload": {"ES": "subir un CSV directamente desde el navegador.", "EN": "upload a CSV directly from the browser."},
    "sample_size": {"ES": "Tamaño de la muestra", "EN": "Sample size"},
    "observations": {"ES": "filas (observaciones)", "EN": "rows (observations)"},
    "n_variables": {"ES": "Número de variables", "EN": "Number of variables"},
    "null_values": {"ES": "Valores nulos", "EN": "Null values"},
    "in_variables": {"ES": "en {n} variables ({p} % de las celdas)", "EN": "in {n} variables ({p} % of the cells)"},
    "duplicated_rows": {"ES": "Filas duplicadas", "EN": "Duplicated rows"},
    "checked_cleaning": {"ES": "se eliminan en la limpieza", "EN": "removed in the cleaning"},
    "preview": {"ES": "Vista previa de los datos", "EN": "Data preview"},
    "formats_nulls": {"ES": "Formato inicial y nulos por variable", "EN": "Initial format and null values per variable"},
    "format": {"ES": "Formato", "EN": "Format"},
    "nulls": {"ES": "Nulos", "EN": "Nulls"},
    "pct_nulls": {"ES": "% nulos", "EN": "% nulls"},
    "missing_map": {"ES": "Mapa de datos faltantes", "EN": "Missing data map"},
    # ---------------- Phase 2
    "full_data": {"ES": "Datos completos antes de la limpieza", "EN": "Complete data before the cleaning"},
    "special_na": {"ES": "Valores nulos especiales", "EN": "Special null values"},
    "general_na": {"ES": "Generales (se aplican a todas las variables)", "EN": "General (applied to every variable)"},
    "future_general": {"ES": "casilla para activar o desactivar los valores generales.",
                       "EN": "checkbox to turn the general values on or off."},
    "value_search": {"ES": "Valor (buscador)", "EN": "Value (search)"},
    "add": {"ES": "+ Añadir", "EN": "+ Add"},
    "added_per_variable": {"ES": "Añadidos por variable", "EN": "Added per variable"},
    "remove": {"ES": "Quitar", "EN": "Remove"},
    "none_added": {"ES": "Todavía no has añadido ninguno.", "EN": "You have not added any yet."},
    "data_types": {"ES": "Tipo de dato de cada variable", "EN": "Data type of each variable"},
    "suggested_type": {"ES": "Tipo sugerido", "EN": "Suggested type"},
    "chosen_type": {"ES": "Tipo elegido", "EN": "Chosen type"},
    "applied_type": {"ES": "Tipo aplicado", "EN": "Applied type"},
    "apply_cleaning": {"ES": "Aplicar limpieza", "EN": "Apply cleaning"},
    "cleaning_result": {"ES": "Resultado de la limpieza", "EN": "Result of the cleaning"},
    "duplicates_removed": {"ES": "Duplicados eliminados", "EN": "Duplicates removed"},
    "special_marked": {"ES": "Nulos especiales marcados", "EN": "Special nulls marked"},
    "types_changed": {"ES": "Tipos cambiados", "EN": "Types changed"},
    "marked_per_variable": {"ES": "Valores marcados como nulos por variable", "EN": "Values marked as null per variable"},
    "type_warning": {"ES": "Avisos al aplicar los tipos", "EN": "Warnings when applying the types"},
    # ---------------- Phase 3
    "nulls_method": {"ES": "Porcentaje de nulos y método elegido", "EN": "Percentage of nulls and chosen method"},
    "imputation_type": {"ES": "Tipo de imputación", "EN": "Imputation type"},
    "final_method": {"ES": "Método final", "EN": "Final method"},
    "univariate": {"ES": "Univariable (≤ 5 %)", "EN": "Univariate (≤ 5 %)"},
    "multivariate": {"ES": "Multivariable (> 5 %)", "EN": "Multivariate (> 5 %)"},
    "methods_comparison": {"ES": "Comparación de métodos", "EN": "Comparison of methods"},
    "uni_comparison": {"ES": "Univariable: cambio en la correlación o asociación (menor es mejor)",
                       "EN": "Univariate: change in the correlation or association (lower is better)"},
    "multi_comparison": {"ES": "Multivariable: error medio de imputación (menor es mejor)",
                         "EN": "Multivariate: mean imputation error (lower is better)"},
    "configuration": {"ES": "Configuración", "EN": "Configuration"},
    "mean_error": {"ES": "Error medio", "EN": "Mean error"},
    "chosen": {"ES": "Elegido", "EN": "Chosen"},
    "logic": {"ES": "Lógica seguida en cada variable", "EN": "Logic followed for each variable"},
    "no_nulls": {"ES": "El dataset no tiene valores nulos. No hay nada que imputar.",
                 "EN": "The dataset has no null values. There is nothing to impute."},
    "dropped_empty": {"ES": "Variables eliminadas por estar 100 % vacías", "EN": "Variables removed because they are 100 % empty"},
    # ---------------- Phase 4
    "block_target": {"ES": "Bloque 1 · Tipo de modelo y objetivo", "EN": "Block 1 · Model type and target"},
    "block_discard": {"ES": "Bloque 2 · Variables a descartar", "EN": "Block 2 · Variables to discard"},
    "model_type": {"ES": "Tipo de modelo", "EN": "Model type"},
    "classification": {"ES": "Clasificación", "EN": "Classification"},
    "regression": {"ES": "Regresión", "EN": "Regression"},
    "clustering": {"ES": "Clustering", "EN": "Clustering"},
    "target_variable": {"ES": "Variable objetivo", "EN": "Target variable"},
    "reference_variable": {"ES": "Variable de referencia (opcional)", "EN": "Reference variable (optional)"},
    "discard_help": {"ES": "Variables iniciales que no quieres analizar", "EN": "Initial variables you do not want to analyse"},
    "kept_variables": {"ES": "Variables que se quedan", "EN": "Variables that are kept"},
    "apply": {"ES": "Aplicar", "EN": "Apply"},
    "no_targets": {"ES": "Ninguna variable puede ser el objetivo de este tipo de modelo.",
                   "EN": "No variable can be the target of this model type."},
    "type": {"ES": "Tipo", "EN": "Type"},
    # ---------------- Phase 5
    "chi_square": {"ES": "Chi-cuadrado y V de Cramer (corregida)", "EN": "Chi-square and Cramer's V (corrected)"},
    "pair": {"ES": "Par de variables", "EN": "Pair of variables"},
    "significant": {"ES": "Significativo", "EN": "Significant"},
    "no_chi": {"ES": "No hay pares de variables categóricas para el Chi-cuadrado.",
               "EN": "There are no pairs of categorical variables for the Chi-square test."},
    "correlation_matrix": {"ES": "Matriz de correlación (numéricas)", "EN": "Correlation matrix (numeric)"},
    "no_correlation": {"ES": "No hay suficientes variables numéricas.", "EN": "There are not enough numeric variables."},
    "graphs": {"ES": "Gráficos", "EN": "Graphs"},
    "graphs_tag": {"ES": "pasa el ratón por un gráfico y pulsa ⤢ para ampliarlo",
                   "EN": "hover over a graph and press ⤢ to enlarge it"},
    "cramers_heatmap": {"ES": "Heatmap de la V de Cramer", "EN": "Cramer's V heatmap"},
    "correlation_heatmap": {"ES": "Heatmap de correlación", "EN": "Correlation heatmap"},
    "pairplot": {"ES": "Gráfico de pares", "EN": "Pairplot"},
    "outliers": {"ES": "Outliers · Isolation Forest", "EN": "Outliers · Isolation Forest"},
    "rows_before": {"ES": "Filas antes", "EN": "Rows before"},
    "outliers_removed": {"ES": "Outliers eliminados", "EN": "Outliers removed"},
    "rows_after": {"ES": "Filas después", "EN": "Rows after"},
    "pct_rows": {"ES": "{p} % de las filas", "EN": "{p} % of the rows"},
    "removed_rows": {"ES": "Filas eliminadas", "EN": "Removed rows"},
    "future_outliers": {"ES": "poder recuperar una fila marcada como outlier antes de eliminarla.",
                        "EN": "recover a row marked as outlier before removing it."},
    # ---------------- Phase 6
    "selection_method": {"ES": "Método de selección", "EN": "Selection method"},
    "backward": {"ES": "Eliminación hacia atrás (p-valor 0,05)", "EN": "Backward elimination (p-value 0.05)"},
    "manual_use": {"ES": "Manual · variables a usar", "EN": "Manual · variables to use"},
    "manual_remove": {"ES": "Manual · variables a quitar", "EN": "Manual · variables to remove"},
    "manual_variables": {"ES": "Variables", "EN": "Variables"},
    "backward_needs_target": {"ES": "Sin variable de referencia solo se puede elegir a mano.",
                              "EN": "Without a reference variable the selection can only be manual."},
    "apply_selection": {"ES": "Aplicar selección", "EN": "Apply selection"},
    "step_by_step": {"ES": "Eliminación hacia atrás, paso a paso", "EN": "Backward elimination, step by step"},
    "step_of": {"ES": "Paso {i} de {n}", "EN": "Step {i} of {n}"},
    "highlight_help": {"ES": "La fila resaltada es la variable que se elimina en este paso.",
                       "EN": "The highlighted row is the variable removed in this step."},
    "encoded_variable": {"ES": "Variable (codificada)", "EN": "Variable (encoded)"},
    "decision": {"ES": "Decisión", "EN": "Decision"},
    "stays": {"ES": "se queda", "EN": "stays"},
    "removed_now": {"ES": "✕ se elimina (p-valor más alto, > 0,05)", "EN": "✕ removed (highest p-value, > 0.05)"},
    "all_below": {"ES": "todas por debajo de 0,05: fin", "EN": "all below 0.05: end"},
    "removed_variables": {"ES": "Variables eliminadas", "EN": "Removed variables"},
    "step": {"ES": "Paso", "EN": "Step"},
    "selected_predictors": {"ES": "Predictoras seleccionadas", "EN": "Selected predictors"},
    "download_csv": {"ES": "⤓ Descargar data_after_variable_selection.csv", "EN": "⤓ Download data_after_variable_selection.csv"},
    "no_removed": {"ES": "No se ha eliminado ninguna variable.", "EN": "No variable was removed."},
    # ---------------- Phase 7
    "task": {"ES": "Tarea", "EN": "Task"},
    "task_binary": {"ES": "Clasificación binaria", "EN": "Binary classification"},
    "task_multiclass": {"ES": "Clasificación multiclase", "EN": "Multi-class classification"},
    "task_regression": {"ES": "Regresión", "EN": "Regression"},
    "task_clustering": {"ES": "Clustering", "EN": "Clustering"},
    "train": {"ES": "Train (70 %)", "EN": "Train (70 %)"},
    "validation": {"ES": "Validación (10 %)", "EN": "Validation (10 %)"},
    "test": {"ES": "Test (20 %)", "EN": "Test (20 %)"},
    "clustering_rows": {"ES": "Filas para el clustering", "EN": "Rows for the clustering"},
    "no_split": {"ES": "En clustering no se dividen los datos: se usan todas las filas.",
                 "EN": "Clustering does not split the data: every row is used."},
    "class_distribution": {"ES": "Distribución de clases", "EN": "Class distribution"},
    "target_distribution": {"ES": "Distribución de la variable objetivo", "EN": "Distribution of the target variable"},
    "balance_ratio": {"ES": "Ratio de balance (clase menor / clase mayor)", "EN": "Balance ratio (smallest / biggest class)"},
    "encoding_scaling": {"ES": "Codificación y escalado", "EN": "Encoding and scaling"},
    "encoding": {"ES": "Codificación", "EN": "Encoding"},
    "scaling": {"ES": "Escalado", "EN": "Scaling"},
    "balancing": {"ES": "Comparación de técnicas de balanceo", "EN": "Comparison of balancing techniques"},
    "balancing_not_needed": {"ES": "Las clases están equilibradas: no se necesita balanceo.",
                             "EN": "The classes are balanced: no balancing is needed."},
    "technique": {"ES": "Técnica", "EN": "Technique"},
    "training_rows": {"ES": "Filas de train", "EN": "Training rows"},
    "fitted_train": {"ES": "Los codificadores y el escalador se ajustan solo con train y se guardan para la API.",
                     "EN": "The encoders and the scaler are fitted only with train and are saved for the API."},
    # ---------------- Phase 8
    "comparison": {"ES": "Comparación de modelos", "EN": "Comparison of the models"},
    "validation_tag": {"ES": "conjunto de validación · ordenado con el criterio del código",
                       "EN": "validation set · sorted with the criterion of the code"},
    "best_model_test": {"ES": "🏆 Mejor modelo: {m} · conjunto de test", "EN": "🏆 Best model: {m} · test set"},
    "class_report": {"ES": "Informe de clasificación por modelo", "EN": "Classification report per model"},
    "validation_set": {"ES": "conjunto de validación", "EN": "validation set"},
    "saved_bento": {"ES": "Modelo guardado automáticamente en BentoML como", "EN": "Model saved automatically in BentoML as"},
    "bento_failed": {"ES": "No se ha podido guardar el modelo en BentoML.", "EN": "The model could not be saved in BentoML."},
    "hopkins_title": {"ES": "Tendencia a formar clústeres · estadístico de Hopkins",
                      "EN": "Clustering tendency · Hopkins statistic"},
    "hopkins_threshold": {"ES": "umbral recomendado ≥ 0,75", "EN": "recommended threshold ≥ 0.75"},
    "continue_clustering": {"ES": "Continuar con el clustering", "EN": "Continue with the clustering"},
    "back_selection": {"ES": "Volver a la selección", "EN": "Back to the selection"},
    "n_clusters": {"ES": "Número de clústeres", "EN": "Number of clusters"},
    "elbow": {"ES": "K-Means · método del codo → k = {k}", "EN": "K-Means · elbow method → k = {k}"},
    "bic": {"ES": "Gaussian Mixture · BIC → {k} componentes", "EN": "Gaussian Mixture · BIC → {k} components"},
    "clustering_comparison": {"ES": "Comparación de modelos de clustering", "EN": "Comparison of the clustering models"},
    "internal_metrics": {"ES": "Métricas internas (sin usar la variable de referencia)",
                         "EN": "Internal metrics (without the reference variable)"},
    "external_metrics": {"ES": "Métricas externas (comparando los clústeres con la variable de referencia)",
                         "EN": "External metrics (comparing the clusters with the reference variable)"},
    "reference_tag": {"ES": "variable de referencia: {v}", "EN": "reference variable: {v}"},
    "dbscan_params": {"ES": "DBSCAN: eps = {e}, min_samples = {m}. BIRCH usa el mismo k que K-Means.",
                      "EN": "DBSCAN: eps = {e}, min_samples = {m}. BIRCH uses the same k as K-Means."},
    "no_model": {"ES": "No se ha podido entrenar ningún modelo.", "EN": "No model could be trained."},
    "model": {"ES": "Modelo", "EN": "Model"},
    # ---------------- Phase 9
    "surrogate": {"ES": "Cómo se explica el clustering", "EN": "How the clustering is explained"},
    "beeswarm": {"ES": "Gráfico beeswarm · impacto de cada variable", "EN": "Beeswarm graph · impact of each variable"},
    "bar": {"ES": "Gráfico de barras · importancia media |SHAP|", "EN": "Bar graph · mean |SHAP| importance"},
    "scatter": {"ES": "Gráfico de dispersión · {v}", "EN": "Scatter graph · {v}"},
    "force": {"ES": "Gráfico de fuerzas (force plot) interactivo", "EN": "Interactive force plot"},
    "force_example": {"ES": "Gráfico de fuerzas de una fila", "EN": "Force plot of one row"},
    "waterfalls": {"ES": "Ejemplos concretos · gráficos de cascada (waterfall)", "EN": "Specific examples · waterfall graphs"},
    "random_rows": {"ES": "5 filas elegidas al azar: {r}", "EN": "5 rows chosen randomly: {r}"},
    "row": {"ES": "Fila", "EN": "Row"},
    "importance": {"ES": "Importancia media |SHAP|", "EN": "Mean |SHAP| importance"},
    "shap_failed": {"ES": "No se ha podido calcular SHAP para este modelo.", "EN": "SHAP could not be calculated for this model."},
    "class": {"ES": "Clase", "EN": "Class"},
    "cluster": {"ES": "Clúster", "EN": "Cluster"},
    "noise": {"ES": "Ruido", "EN": "Noise"},
    "explained_model": {"ES": "Modelo explicado", "EN": "Explained model"},
    # ---------------- Phase 10
    "downloads": {"ES": "Descargas", "EN": "Downloads"},
    "report": {"ES": "Informe", "EN": "Report"},
    "report_desc": {"ES": "Report.txt · todos los pasos, resultados y razones", "EN": "Report.txt · every step, result and reason"},
    "selected_data": {"ES": "Datos seleccionados", "EN": "Selected data"},
    "images": {"ES": "Gráficos", "EN": "Graphs"},
    "images_desc": {"ES": "imagenes.zip · {p} PNG y {h} HTML", "EN": "images.zip · {p} PNG and {h} HTML"},
    "model_file": {"ES": "Modelo", "EN": "Model"},
    "model_desc": {"ES": "{m} + codificadores + escalador (BentoML)", "EN": "{m} + encoders + scaler (BentoML)"},
    "download": {"ES": "⤓ Descargar", "EN": "⤓ Download"},
    "saved_in": {"ES": "Todo se guarda también en", "EN": "Everything is also saved in"},
    "api_test": {"ES": "Probar el modelo por API", "EN": "Test the model through the API"},
    "start_service": {"ES": "Iniciar el servicio de BentoML", "EN": "Start the BentoML service"},
    "service_running": {"ES": "Servicio activo en", "EN": "Service running at"},
    "service_starting": {"ES": "Arrancando el servicio de BentoML...", "EN": "Starting the BentoML service..."},
    "service_failed": {"ES": "El servicio no ha arrancado. Revisa que BentoML esté instalado.",
                       "EN": "The service did not start. Check that BentoML is installed."},
    "stop_service": {"ES": "Parar el servicio", "EN": "Stop the service"},
    "predict": {"ES": "Predecir", "EN": "Predict"},
    "prediction": {"ES": "Predicción del modelo", "EN": "Prediction of the model"},
    "probability": {"ES": "Probabilidad", "EN": "Probability"},
    "request_response": {"ES": "Petición y respuesta", "EN": "Request and response"},
    "sync_help": {"ES": "La barra y la casilla están sincronizadas: al escribir un valor, la barra se mueve a ese punto.",
                  "EN": "The slider and the box are linked: when you type a value the slider moves to it."},
    "range": {"ES": "rango", "EN": "range"},
    "cluster_form": {"ES": "En clustering el formulario devuelve el clúster asignado.",
                     "EN": "In clustering the form returns the assigned cluster."},
    "no_model_saved": {"ES": "No hay ningún modelo guardado en BentoML para probar.",
                       "EN": "There is no model saved in BentoML to test."},
    "new_analysis": {"ES": "Nuevo análisis", "EN": "New analysis"},
    "api_error": {"ES": "La API ha devuelto un error", "EN": "The API returned an error"},
    "response_time": {"ES": "Respuesta en {t} ms", "EN": "Response in {t} ms"},
}

TASK_KEYS = {
    "binary": "task_binary",
    "multiclass": "task_multiclass",
    "regression": "task_regression",
    "clustering": "task_clustering",
}

METHOD_NAMES = {
    "mean": {"ES": "media", "EN": "mean"},
    "median": {"ES": "mediana", "EN": "median"},
    "mode": {"ES": "moda", "EN": "mode"},
    "random": {"ES": "aleatorio observado", "EN": "random observed value"},
}

ENCODING_NAMES = {
    "one_hot": {"ES": "One-hot ({n} columnas)", "EN": "One-hot ({n} columns)"},
    "target": {"ES": "Target encoding", "EN": "Target encoding"},
    "frequency": {"ES": "Frequency encoding", "EN": "Frequency encoding"},
}


def text(key, lang, **values):
    """Returns a text of the app in the chosen language.

    Args:
        key (str): Key of the text.
        lang (str): 'ES' or 'EN'.
        **values: Values that fill the {placeholders} of the text.

    Returns:
        str: The text (the key itself if it does not exist).
    """

    if key not in TEXTS:
        return key
    template = TEXTS[key].get(lang, TEXTS[key]["EN"])
    if len(values) > 0:
        return template.format(**values)
    return template


def method_name(method, lang):
    """Translates the name of an imputation method.

    Args:
        method (str): Name of the method in the code.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Translated name.
    """

    if method in METHOD_NAMES:
        return METHOD_NAMES[method][lang]
    return method


def class_label(name, lang):
    """Translates a class name of the clustering ('Cluster 3', 'Noise').

    Args:
        name (str): Name of the class.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Translated name.
    """

    name = str(name)
    if name == "Noise":
        return text("noise", lang)
    if name.startswith("Cluster "):
        return text("cluster", lang) + name[len("Cluster"):]
    return name


def number(value, decimals, lang):
    """Formats a number with the decimal separator of the language.

    Args:
        value (float): Number to format.
        decimals (int): Number of decimals.
        lang (str): 'ES' or 'EN'.

    Returns:
        str: Formatted number.
    """

    formatted = f"{value:.{decimals}f}"
    if lang == "ES":
        formatted = formatted.replace(".", ",")
    return formatted
