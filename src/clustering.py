import numpy as np

from sklearn.metrics import adjusted_rand_score, silhouette_score, calinski_harabasz_score, davies_bouldin_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import resample


def compare_dataframes_clustering(df1, df2, reference_variable=None):
    """Compares two datasets using Gaussian Mixture Model clustering.

    Finds the optimal number of clusters for each dataset using BIC, fits
    a GMM and compares results. If a reference variable is provided, uses
    external metrics (ARI and NMI). Otherwise uses internal metrics
    (Silhouette, Calinski-Harabasz and Davies-Bouldin).

    Args:
        df1 (pd.DataFrame): First dataset to compare.
        df2 (pd.DataFrame): Second dataset to compare.
        reference_variable (str, optional): Column name to use as ground
            truth for external metrics. Defaults to None.

    Returns:
        pd.DataFrame: The dataset with the best clustering performance,
            or None if both perform equally across all metrics.
    """
    
    #--------- df1
    #---- BIC
    # range of k to test
    k_range = range(2, 11)
    bic = []
    # Calculate the Bayesian Information Criterion (BIC) for each k
    for k in k_range:
        gmm1 = GaussianMixture(n_components=k, random_state=42, n_init=10)
        gmm1.fit(df1)
        bic.append(gmm1.bic(df1))
    best_k = np.argmin(bic) + 2
    #---- Model
    gmm1 = GaussianMixture(n_components=best_k, random_state=42, n_init=10)
    gmm1.fit(df1)

    #--------- df2
    #---- BIC
    bic = []
    # Calculate the Bayesian Information Criterion (BIC) for each k
    for k in k_range:
        gmm2 = GaussianMixture(n_components=k, random_state=42, n_init=10)
        gmm2.fit(df2)
        bic.append(gmm2.bic(df2))
    best_k = np.argmin(bic) + 2
    #---- Model
    gmm2 = GaussianMixture(n_components=best_k, random_state=42, n_init=10)
    gmm2.fit(df2)

    #--------- Compare the two models

    #Labels for df1 and df2
    labels1 = gmm1.predict(df1)
    labels2 = gmm2.predict(df2) 
    
    if reference_variable:
        #Encode the reference variable
        y_encoded1 = LabelEncoder().fit_transform(df1[reference_variable])
        y_encoded2 = LabelEncoder().fit_transform(df2[reference_variable])

        # Calculate external clustering metrics (Adjusted Rand Index and Normalized Mutual Information)
        ari_score1 = adjusted_rand_score(y_encoded1, labels1)
        nmi_score1 = normalized_mutual_info_score(y_encoded1, labels1)
        ari_score2 = adjusted_rand_score(y_encoded2, labels2)
        nmi_score2 = normalized_mutual_info_score(y_encoded2, labels2)

        #Compare the two models
        if ari_score1 > ari_score2:
            return df1
        elif ari_score2 > ari_score1:
            return df2
        else:
            if nmi_score1 > nmi_score2:
                return df1
            elif nmi_score2 > nmi_score1:
                return df2

    else:
        s_score1 = silhouette_score(df1, labels1, max_samples=2000)
        ch_score1 = calinski_harabasz_score(df1, labels1)
        db_score1 = davies_bouldin_score(df1, labels1)
        s_score2 = silhouette_score(df2, labels2, max_samples=2000)
        ch_score2 = calinski_harabasz_score(df2, labels2)
        db_score2 = davies_bouldin_score(df2, labels2)

        #Compare the two models
        if s_score1 > s_score2:
            return df1
        elif s_score2 > s_score1:
            return df2
        else:
            if ch_score1 > ch_score2:
                return df1
            elif ch_score2 > ch_score1:
                return df2
            else:
                if db_score1 < db_score2:
                    return df1
                elif db_score2 < db_score1:
                    return df2

    return None


def hopkins_statistic(data):
    """Calculates the Hopkins statistic to measure clustering tendency.

    Compares distances between randomly generated points and their nearest
    neighbours in the dataset against distances between actual data points
    and their nearest neighbours. A value close to 1 indicates high
    clustering tendency; a value near 0.5 suggests uniform distribution.

    Args:
        data (pd.DataFrame or np.ndarray): Dataset to evaluate. Must be
            2-dimensional with no missing values.

    Returns:
        float: Hopkins statistic value between 0 and 1.
    """
    
    n_samples, n_features = data.shape
    m = int(0.1 * n_samples) if n_samples > 1000 else int(0.2 * n_samples)
    min_vals = data.min(axis=0)
    max_vals = data.max(axis=0)
    synthetic_samples = np.random.uniform(min_vals, max_vals, (m, n_features))
    actual_samples = resample(data, n_samples=m, replace=False, random_state=42)
    nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nn.fit(data)
    distances_u = nn.kneighbors(synthetic_samples)[0][:, 0]
    nn_w = NearestNeighbors(n_neighbors=2, algorithm='auto')
    nn_w.fit(data)
    distances_w = nn_w.kneighbors(actual_samples)[0][:, 1]
    numerator = np.sum(distances_u)
    denominator = np.sum(distances_u) + np.sum(distances_w)

    if denominator == 0:
        return 0.5

    H = numerator / denominator
    return H
