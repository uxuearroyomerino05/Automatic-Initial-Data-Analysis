import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, Birch, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from sklearn.utils import resample

from fields import log, log_table, save_image

RANDOM_STATE = 42
MIN_CLUSTERS = 2
MAX_CLUSTERS = 10
HOPKINS_LIMIT = 0.5
MAX_SILHOUETTE_SAMPLES = 5000
DBSCAN_EPS_PERCENTILE = 90


# ----------------------------------------------------------------------
# Hopkins statistic
# ----------------------------------------------------------------------
def hopkins_statistic(data):
    """Calculates the Hopkins statistic to measure clustering tendency.

    Compares distances between randomly generated points and their nearest
    neighbours in the dataset against distances between actual data points
    and their nearest neighbours. A value close to 1 indicates high
    clustering tendency; a value near 0.5 suggests a random distribution
    and a value near 0 a regular distribution.

    Args:
        data (np.ndarray): Dataset to evaluate. Must be 2-dimensional with
            no missing values.

    Returns:
        float: Hopkins statistic value between 0 and 1.
    """

    n_samples, n_features = data.shape
    if n_samples > 1000:
        m = int(0.1 * n_samples)
    else:
        m = int(0.2 * n_samples)
    m = max(1, min(m, n_samples - 1))

    generator = np.random.RandomState(RANDOM_STATE)
    min_values = data.min(axis=0)
    max_values = data.max(axis=0)
    synthetic_samples = generator.uniform(min_values, max_values, (m, n_features))
    actual_samples = resample(data, n_samples=m, replace=False, random_state=RANDOM_STATE)

    neighbors = NearestNeighbors(n_neighbors=2)
    neighbors.fit(data)
    distances_u = neighbors.kneighbors(synthetic_samples, n_neighbors=1)[0][:, 0]
    distances_w = neighbors.kneighbors(actual_samples, n_neighbors=2)[0][:, 1]

    total = np.sum(distances_u) + np.sum(distances_w)
    if total == 0:
        return 0.5
    return float(np.sum(distances_u) / total)


def describe_hopkins(value):
    """Explains the value of the Hopkins statistic.

    Args:
        value (float): Hopkins statistic.

    Returns:
        str: Interpretation of the value.
    """

    if value >= 0.75:
        return "clear clustering tendency (clusters are very likely to exist)"
    if value >= HOPKINS_LIMIT:
        return "weak clustering tendency (close to a random distribution)"
    return "no clustering tendency (regularly distributed data)"


# ----------------------------------------------------------------------
# Number of clusters
# ----------------------------------------------------------------------
def find_elbow(k_values, inertias):
    """Finds the elbow of the inertia curve.

    The elbow is the point of the curve that is farthest from the straight
    line that joins its first and last points.

    Args:
        k_values (list[int]): Numbers of clusters tested.
        inertias (list[float]): Inertia of each number of clusters.

    Returns:
        int: Number of clusters at the elbow.
    """

    x = np.array(k_values, dtype=float)
    y = np.array(inertias, dtype=float)
    if y.max() == y.min():
        return int(k_values[0])
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    line = y_norm[0] + (y_norm[-1] - y_norm[0]) * x_norm
    distances = line - y_norm
    return int(k_values[int(np.argmax(distances))])


def get_k_range(n_samples):
    """Gives the numbers of clusters to test.

    Args:
        n_samples (int): Number of rows of the dataset.

    Returns:
        list[int]: Numbers of clusters from 2 to 10 (limited by the rows).
    """

    maximum = min(MAX_CLUSTERS, n_samples - 1)
    return list(range(MIN_CLUSTERS, maximum + 1))


def kmeans_elbow(X):
    """Chooses the number of clusters of K-Means with the elbow method.

    Saves the elbow graph in the results folder.

    Args:
        X (np.ndarray): Scaled data.

    Returns:
        int: Number of clusters.
    """

    k_values = get_k_range(len(X))
    inertias = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(X)
        inertias.append(float(model.inertia_))
    best_k = find_elbow(k_values, inertias)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_values, inertias, marker="o")
    ax.axvline(best_k, color="red", linestyle="--", label=f"Elbow: k = {best_k}")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Inertia")
    ax.set_title("K-Means elbow method")
    ax.legend()
    save_image(fig, "kmeans_elbow.png")
    plt.close(fig)
    return best_k


def gmm_bic(X):
    """Chooses the number of components of the Gaussian Mixture with BIC.

    The number with the lowest Bayesian Information Criterion is chosen.
    Saves the BIC graph in the results folder.

    Args:
        X (np.ndarray): Scaled data.

    Returns:
        int: Number of components.
    """

    k_values = get_k_range(len(X))
    bic_values = []
    for k in k_values:
        model = GaussianMixture(n_components=k, random_state=RANDOM_STATE, n_init=3)
        model.fit(X)
        bic_values.append(float(model.bic(X)))
    best_k = k_values[int(np.argmin(bic_values))]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_values, bic_values, marker="o")
    ax.axvline(best_k, color="red", linestyle="--", label=f"Lowest BIC: k = {best_k}")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("BIC")
    ax.set_title("Gaussian Mixture BIC method")
    ax.legend()
    save_image(fig, "gmm_bic.png")
    plt.close(fig)
    return best_k


def estimate_dbscan_parameters(X):
    """Estimates the parameters of DBSCAN.

    min_samples is twice the number of variables (at least 4) and eps is
    the 90th percentile of the distance to the min_samples-th neighbour.

    Args:
        X (np.ndarray): Scaled data.

    Returns:
        tuple: (eps, min_samples).
    """

    min_samples = max(4, 2 * X.shape[1])
    min_samples = min(min_samples, len(X) - 1)
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(X)
    distances = neighbors.kneighbors(X)[0][:, -1]
    eps = float(np.percentile(distances, DBSCAN_EPS_PERCENTILE))
    if eps <= 0:
        eps = 1e-6
    return eps, min_samples


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def evaluate_clustering(X, labels, reference):
    """Calculates the internal and external metrics of a clustering.

    Internal: Silhouette, Calinski-Harabasz and Davies-Bouldin (the noise
    points of DBSCAN are not used). External, only with a reference
    variable: Adjusted Rand Index and Normalized Mutual Information.

    Args:
        X (np.ndarray): Scaled data.
        labels (np.ndarray): Cluster of each row (-1 is noise).
        reference (np.ndarray or None): Real groups.

    Returns:
        dict: Value of each metric.
    """

    valid = labels != -1
    n_clusters = len(np.unique(labels[valid]))
    metrics = {
        "Clusters": n_clusters,
        "Noise points": int((~valid).sum()),
        "Silhouette": np.nan,
        "Calinski-Harabasz": np.nan,
        "Davies-Bouldin": np.nan,
    }

    if n_clusters >= 2 and valid.sum() > n_clusters:
        X_valid = X[valid]
        labels_valid = labels[valid]
        sample_size = None
        if len(X_valid) > MAX_SILHOUETTE_SAMPLES:
            sample_size = MAX_SILHOUETTE_SAMPLES
        metrics["Silhouette"] = silhouette_score(
            X_valid, labels_valid, sample_size=sample_size, random_state=RANDOM_STATE
        )
        metrics["Calinski-Harabasz"] = calinski_harabasz_score(X_valid, labels_valid)
        metrics["Davies-Bouldin"] = davies_bouldin_score(X_valid, labels_valid)

    if reference is not None:
        metrics["Adjusted Rand Index"] = adjusted_rand_score(reference, labels)
        metrics["Normalized Mutual Info"] = normalized_mutual_info_score(reference, labels)
    return metrics


# ----------------------------------------------------------------------
# Step 10 and 11
# ----------------------------------------------------------------------
def check_clustering_tendency(prepared):
    """Calculates the Hopkins statistic before creating the clusters.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: 'hopkins' (value), 'description' (interpretation) and
            'tendency' (True if the value is not below the limit).
    """

    X = RobustScaler().fit_transform(prepared["X_all"])
    hopkins = hopkins_statistic(X)
    description = describe_hopkins(hopkins)
    log(f"Hopkins statistic: {hopkins:.4f} -> {description}")
    return {
        "hopkins": hopkins,
        "description": description,
        "tendency": bool(hopkins >= HOPKINS_LIMIT),
    }


def run_clustering_models(prepared):
    """Creates the clustering models and compares them.

    BIRCH, DBSCAN, K-Means (number of clusters with the elbow method) and
    Gaussian Mixture (number of components with BIC) are trained. The
    distance based algorithms work with the data scaled with RobustScaler.
    The best model is chosen with Adjusted Rand Index and Normalized Mutual
    Information if there is a reference variable, otherwise with
    Silhouette, Calinski-Harabasz and Davies-Bouldin.

    Args:
        prepared (dict): Data prepared in step 9.

    Returns:
        dict: 'models', 'labels' (cluster of each row for every model),
            'metrics' (DataFrame), 'best_name', 'best_model', 'best_labels',
            'scaler' (RobustScaler used), 'n_kmeans', 'n_gmm', 'eps' and
            'min_samples'.
    """

    X_all = prepared["X_all"]
    scaler = RobustScaler()
    X = scaler.fit_transform(X_all)
    reference = None
    if prepared["reference"] is not None:
        reference = prepared["reference"].to_numpy()

    n_kmeans = kmeans_elbow(X)
    log(f"K-Means: {n_kmeans} clusters (elbow method).")
    n_gmm = gmm_bic(X)
    log(f"Gaussian Mixture: {n_gmm} components (BIC method).")
    eps, min_samples = estimate_dbscan_parameters(X)
    log(f"DBSCAN: eps = {eps:.4f}, min_samples = {min_samples}.")
    log(f"BIRCH: {n_kmeans} clusters (same number as K-Means).")

    models = {}
    models["BIRCH"] = Birch(n_clusters=n_kmeans)
    models["DBSCAN"] = DBSCAN(eps=eps, min_samples=min_samples)
    models["K-Means"] = KMeans(n_clusters=n_kmeans, random_state=RANDOM_STATE, n_init=10)
    models["Gaussian Mixture"] = GaussianMixture(n_components=n_gmm, random_state=RANDOM_STATE, n_init=3)

    trained = {}
    all_labels = {}
    rows = {}
    for name, model in models.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                labels = np.asarray(model.fit_predict(X))
        except Exception as error:
            log(f"{name} could not be trained: {error}")
            continue
        trained[name] = model
        all_labels[name] = labels
        rows[name] = evaluate_clustering(X, labels, reference)

    result = {
        "models": trained,
        "labels": all_labels,
        "metrics": pd.DataFrame(),
        "best_name": None,
        "best_model": None,
        "best_labels": None,
        "scaler": scaler,
        "n_kmeans": n_kmeans,
        "n_gmm": n_gmm,
        "eps": eps,
        "min_samples": min_samples,
    }
    if len(rows) == 0:
        return result

    metrics = pd.DataFrame(rows).T
    metrics["Clusters"] = metrics["Clusters"].astype(int)
    metrics["Noise points"] = metrics["Noise points"].astype(int)
    if reference is not None:
        order = ["Adjusted Rand Index", "Normalized Mutual Info", "Silhouette"]
        ascending = [False, False, False]
    else:
        order = ["Silhouette", "Calinski-Harabasz", "Davies-Bouldin"]
        ascending = [False, False, True]
    metrics = metrics.sort_values(by=order, ascending=ascending)
    log_table("Comparison of the clustering models:", metrics.round(4))

    best_name = metrics.index[0]
    result["metrics"] = metrics
    result["best_name"] = best_name
    result["best_model"] = trained[best_name]
    result["best_labels"] = all_labels[best_name]
    return result


def run_clustering(prepared, continue_function=None):
    """Checks the clustering tendency, creates the models and compares them.

    Args:
        prepared (dict): Data prepared in step 9.
        continue_function (function, optional): Function that receives the
            Hopkins value and returns True to continue when there is no
            clustering tendency. If it is None the clustering continues.

    Returns:
        dict or None: Result of run_clustering_models, or None if the user
            stops after the Hopkins test.
    """

    tendency = check_clustering_tendency(prepared)
    if not tendency["tendency"] and continue_function is not None:
        if not continue_function(tendency["hopkins"]):
            log("The clustering was stopped by the user.")
            return None
    result = run_clustering_models(prepared)
    result["hopkins"] = tendency["hopkins"]
    return result
