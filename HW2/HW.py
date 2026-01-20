from __future__ import annotations

from typing import List, Tuple, Iterable
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt


# task_1.py

def load_data(path: str) -> pd.DataFrame:
    """
    Read the CSV dataset "Cust_Segmentation.csv" and return a pandas DataFrame.

    TODO:
      - Use pandas to read the CSV dataset "Cust_Segmentation.csv".
      - Return the DataFrame.

    Returns
    -------
    pd.DataFrame
    """
    # TODO: implement
    
    
    df = pd.read_csv(path)
    return df

    
    raise NotImplementedError("Implement load_data()")

def preprocess(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """
    Drop categorical columns, drop rows with NaN, keep numeric columns, and standardize.

    Steps:
      1) Drop columns: "Customer Id", "Defaulted", "Address"  (ignore if missing)
      2) Keep only numeric columns
      3) Drop rows containing NaNs
      4) Standardize remaining features with StandardScaler (mean≈0, std≈1)
      5) Return (X_scaled, feature_names, df_clean)

    Returns
    -------
    X_scaled : np.ndarray        # shape (n_samples, n_features), standardized
    feature_names : List[str]    # names of the numeric features used
    df_clean : pd.DataFrame      # cleaned numeric DataFrame (pre-standardization)

    Notes
    -----
    The tests expect the banned columns to be removed and no NaNs in X.
    """
    # TODO: implement:
    
    drop_cols = ["Customer Id", "Defaulted", "Address"]
        
    drop_cols_list = []
    
    for cols in drop_cols:
      if cols in df.columns:
        drop_cols_list.append(cols)
        
    df_without_drop_cols = df.drop(columns=drop_cols_list, errors="ignore")
    
    # the steps above drops the columns specified in the instructions
    # now we need to only keep the numeric columns as per step 2
    # we will try this: https://stackoverflow.com/questions/25039626/how-do-i-find-numeric-columns-in-pandas
    
    numeric_df = df_without_drop_cols.select_dtypes(include="number") # if errors arise, try include=[np.numeric]
    
    # in order to fully clean this dataframe, we need to remove the NaN values https://stackoverflow.com/questions/60537198/how-do-i-remove-nan-values-from-dataframe-in-python-dropna-does-not-seem-to-b
    
    df_clean = numeric_df.dropna() # maybe need to specify axis? to indicate columns and not rows
    
    feature_names = []
    
    for cols in df_clean:
      feature_names.append(cols)
    
    scaler = StandardScaler()
    
    X_scaled = scaler.fit_transform(df_clean.values)
    

    return X_scaled, feature_names, df_clean

    raise NotImplementedError("Implement preprocess(df)")
    
# task_2.py


def elbow_inertia(X: np.ndarray, k_min: int = 1, k_max: int = 10, random_state: int = 42) -> List[float]:
    """
    Fit KMeans for k in [k_min..k_max] and return the list of inertias.

    TODO:
      - Loop k from k_min to k_max (inclusive)
      - Fit KMeans(n_clusters=k, random_state=random_state)
      - Append km.inertia_ to a list
      - Return the list of inertias (length should be k_max - k_min + 1)
    """
    # TODO: implement
    
    # taken from the clustering lab notebook: 
    #inertias = []
    # K_range = range(1, 11)
    # for k in K_range:
    # kmeans = KMeans(n_clusters=k, init='k-means++', n_init=12, random_state=0)
    # kmeans.fit(X_scaled)
    # inertias.append(kmeans.inertia_)

    # we also need a way to make the inertia list consist of float values? maybe
    
    inertias = []
    
    for k in range(k_min, k_max + 1):
      kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
      kmeans.fit(X) # X = np.ndarray, passed as an argument to the function
      inertias.append(kmeans.inertia_)
    
    return inertias
    
    raise NotImplementedError("Implement elbow_inertia(X, k_min, k_max, random_state)")
  
def plot_elbow(X: np.ndarray, k_min: int = 1, k_max: int = 10, random_state: int = 42):
      ks = list(range(k_min, k_max + 1))
      inertias = elbow_inertia(X, k_min=k_min, k_max=k_max, random_state=random_state)

      plt.figure(figsize=(8, 4))
      plt.plot(ks, inertias, marker="o")
      plt.xlabel("Number of clusters (k)")
      plt.ylabel("Inertia (WCSS)")
      plt.title("Elbow method")
      plt.xticks(ks)
      plt.grid(True)
      plt.show()

df = load_data("Cust_Segmentation.csv")
X_scaled, feature_names, df_clean = preprocess(df)
plot_elbow(X_scaled, k_min=1, k_max=10, random_state=42)

def identify_elbow_k() -> int:
    """
    Identify the 'elbow' k from a list of inertias.
    
    TODO:
      - Return the chosen k (int)

    Notes
    -----
    The tests will assert the number you return for this dataset.
    """
    # TODO: implement heuristic and return k for this dataset
     
    return 2
  
  
    raise NotImplementedError("Implement identify_elbow_k()")    
    
# task_3.py



def kmeans_cluster(X: np.ndarray, n_clusters: int, random_state: int = 42) -> Tuple[np.ndarray, KMeans]:
    """
    Fit KMeans and return (labels, fitted_model).

    TODO:
      - Initialize KMeans with given n_clusters/random_state
      - labels = km.fit_predict(X)
      - Return (labels, km)
    """
    # TODO: implement
    
    # from the clustering lab notebooks:
    
    """
    - `k_means_Nelliptic = KMeans(init = "k-means++", n_clusters = 4, n_init = 12)`
   - `k_means_elliptic = KMeans(init = "k-means++", n_clusters = 4, n_init = 12)`
     - Two `KMeans` instances are created, one for each dataset. Both instances use the "k-means++" method for initialization, which helps in selecting initial cluster centers for k-means clustering in a smart way to speed up convergence.
     - `n_clusters=4`: Specifies the number of clusters to form as 4.
     - `n_init=12`: Number of time the k-means algorithm will be run with different centroid seeds. The final results will be the best output of n_init consecutive runs in terms of inertia.
    """
    
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    
    # as per the instructions in the todo
    
    labels = km.fit_predict(X)
    
    return labels, km

    
    raise NotImplementedError("Implement kmeans_cluster(X, n_clusters, random_state)")


def kmeans_add_labels_and_centroids(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    feature_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Add K-Means labels to df_clean and compute centroids per cluster.

    Output:
      - df_with_labels: df_clean + a new column 'cluster_kmeans'
      - centroids_df:   DataFrame of per-cluster means for the columns in feature_names
                        (rows indexed by cluster id, columns = feature_names)

    TODO:
      - Make a copy of df_clean
      - Add column 'cluster_kmeans' with the given labels
      - Group by 'cluster_kmeans' and compute mean over feature_names
      - Return (df_with_labels, centroids_df)
    """
    # TODO: implement
    
    
    df_with_labels = df_clean.copy()
    
    df_with_labels["cluster_kmeans"] = labels
    
    centroids_df = df_with_labels.groupby("cluster_kmeans")[feature_names].mean().sort_index()
    
    return df_with_labels, centroids_df
    
    raise NotImplementedError("Implement kmeans_add_labels_and_centroids(...)")
    

# task_4.py



def _count_clusters(labels: np.ndarray) -> int:
    """Helper: number of clusters excluding noise (-1)."""
    uniq = set(labels.tolist())
    if -1 in uniq:
        uniq.remove(-1)
    return len(uniq)


def dbscan_cluster_to_target_k(
    X: np.ndarray,
    target_k: int = 1,
) -> Tuple[np.ndarray, DBSCAN]:
    """
    Try a small grid of (eps, min_samples) values until you reach exactly target_k clusters
    (excluding noise). Return (labels, fitted_model).

    TODO:
      - Define a small grid, e.g. eps in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0], min_samples in [3, 5, 8]
      - For each pair, fit DBSCAN and check number of clusters via _count_clusters
      - If exactly target_k, return (labels, model). target_k should be equal to the elbow point in Task 2.
      - If none match, return the best/last attempt
    """
    # TODO: implement
    
    eps_small_gripd = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    min_samples_grid = [3, 5, 8]
    
    most_fitting_label = None
    most_fitting_model = None
    
    smallest_difference = 0
    
    for eps in eps_small_gripd:
      for min_samples in min_samples_grid:
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(X)
        k_found = _count_clusters(labels)
        
        if k_found == target_k:
          return labels, model
        
        
        difference = k_found - target_k
          
        if difference < smallest_difference:
          smallest_difference = difference
          most_fitting_label = labels
          most_fitting_model = model
    
    
    if smallest_difference != 0:
      return most_fitting_label, most_fitting_model
        
    raise NotImplementedError("Implement dbscan_cluster_to_target_k(X, target_k)")


def dbscan_add_labels(df_clean: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Return a copy of df_clean with a new column 'cluster_dbscan' containing the labels.

    TODO:
      - Copy df_clean
      - Add column 'cluster_dbscan' with the provided labels
      - Return the new DataFrame
    """
    # TODO: implement
    
    df_labels = df_clean.copy()
    
    df_labels["cluster_dbscan"] = labels
        
    return df_labels

    raise NotImplementedError("Implement dbscan_add_labels(df_clean, labels)")



# task_5.py



def compute_silhouettes(
    X: np.ndarray,
    km_labels: np.ndarray,
    db_labels: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute silhouette scores for K-Means and DBSCAN.

    Notes:
      - K-Means: use all samples
      - DBSCAN: ignore noise points (label == -1). Only compute if >=2 clusters remain.

    TODO:
      - km_sil = silhouette_score(X, km_labels)
      - For DBSCAN:
          mask out noise; if at least 2 clusters remain and >=2 samples, compute score on masked data
          else set db_sil = np.nan
      - Return (km_sil, db_sil) as floats
    """
    # TODO: implement

    km_sil = silhouette_score(X, km_labels)

    mask_out_noise = (db_labels != -1)
    
    db_sil = np.nan
    
    if np.count_nonzero(mask_out_noise) >= 2:
      clusters = np.unique(db_labels[mask_out_noise])
      if clusters.size >= 2:
        db_sil = silhouette_score(X[mask_out_noise], db_labels[mask_out_noise])
    
    return km_sil, db_sil
        

    raise NotImplementedError("Implement compute_silhouettes(X, km_labels, db_labels)")

