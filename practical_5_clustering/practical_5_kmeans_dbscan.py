"""
================================================================================
Practical 5 — Unsupervised Clustering: K-Means & DBSCAN (+ Hierarchical self-study)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 5)

Objective:
  Implement and compare K-Means and DBSCAN on a numerical dataset WITHOUT using
  class labels during training. Evaluate cluster quality with internal measures
  (Silhouette, Elbow, Davies-Bouldin) and external measures (ARI, NMI — true
  labels only for post-hoc validation). Hierarchical Clustering is self-study.

Dataset: Iris — sklearn.datasets.load_iris()
  150 samples, 4 numerical features, 3 true classes (Setosa, Versicolor,
  Virginica). True labels withheld during clustering; used only after
  clustering for ARI/NMI.

Parts:
  Part A — K-Means: K-Means++ init; Elbow Method (SSE vs K); Silhouette vs K;
             Silhouette, DBI, Calinski-Harabasz; 2D PCA scatter with centroids.
  Part B — DBSCAN: K-Distance Graph for optimal eps; MinPts = 2*n_features;
             Silhouette (ignoring noise), DBI, ARI, NMI.
  Self-Study — Hierarchical: AgglomerativeClustering (Ward linkage); dendrogram.

Preprocessing: StandardScaler (mandatory for K-Means & DBSCAN); PCA to 2D for viz.

Tools: Python, NumPy, Pandas, Matplotlib/Seaborn, scikit-learn, SciPy
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

from sklearn.datasets import load_iris, make_moons, make_circles, make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)
from scipy.cluster.hierarchy import linkage, dendrogram


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAVE_FIGURES = True
FIGURE_DIR = "."
RANDOM_SEED = 42


def save_fig(name):
    if SAVE_FIGURES:
        import os
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[Saved] {path}")


# ===========================================================================
# STEP 1 — Load dataset (Iris)
# ===========================================================================
print("=" * 70)
print("Practical 5 — K-Means & DBSCAN Clustering (+ Hierarchical self-study)")
print("=" * 70)

iris = load_iris()
X = iris.data
y_true = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Dataset: Iris")
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
print(f"Features: {feature_names}")
print(f"True classes: {list(target_names)}")
print(f"True class distribution: {np.bincount(y_true)}")
print("NOTE: True labels are WITHHELD during clustering; used only for "
      "post-hoc ARI/NMI validation.")

# ---------------------------------------------------------------------------
# STEP 2 — Preprocessing: StandardScaler + PCA to 2D
# ===========================================================================
print("\n" + "-" * 70)
print("STEP 2: Preprocessing — StandardScaler + PCA to 2D")
print("-" * 70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("StandardScaler applied (Z-score normalization).")

pca = PCA(n_components=2, random_state=RANDOM_SEED)
X_pca = pca.fit_transform(X_scaled)
print(f"PCA reduced to 2 components. Explained variance ratio: "
      f"{np.round(pca.explained_variance_ratio_, 4)}")
print(f"X_pca shape: {X_pca.shape}")

# ---------------------------------------------------------------------------
# Helper: cluster evaluation
# ===========================================================================
def evaluate_clustering(X_data, labels, y_true=None, model_name="Model"):
    """
    Compute internal + external clustering metrics.
    Silhouette/DBI/CH ignore noise points for DBSCAN (label == -1).
    """
    # Internal metrics (ignore noise points for silhouette/DBI).
    mask = labels != -1
    X_valid = X_data[mask]
    labels_valid = labels[mask]
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))

    metrics = {
        "model": model_name,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
    }

    if len(set(labels_valid)) > 1:
        metrics["silhouette"] = silhouette_score(X_valid, labels_valid)
        metrics["dbi"] = davies_bouldin_score(X_valid, labels_valid)
        metrics["calinski_harabasz"] = calinski_harabasz_score(X_valid, labels_valid)
    else:
        metrics["silhouette"] = None
        metrics["dbi"] = None
        metrics["calinski_harabasz"] = None

    # External metrics (need true labels; computed on all points).
    if y_true is not None:
        metrics["ari"] = adjusted_rand_score(y_true, labels)
        metrics["nmi"] = normalized_mutual_info_score(y_true, labels)

    print(f"\n--- {model_name} ---")
    print(f"  Clusters found: {n_clusters}, Noise points: {n_noise}")
    print(f"  Silhouette Score: {metrics['silhouette']}")
    print(f"  Davies-Bouldin Index: {metrics['dbi']}")
    print(f"  Calinski-Harabasz Index: {metrics['calinski_harabasz']}")
    if y_true is not None:
        print(f"  Adjusted Rand Index (ARI): {metrics['ari']}")
        print(f"  Normalised Mutual Information (NMI): {metrics['nmi']}")
    return metrics


def plot_clusters_2d(X_2d, labels, centroids=None, title="Clusters", fname="",
                     noise_color="lightgray"):
    """2D scatter plot of clusters (PCA space)."""
    plt.figure(figsize=(7, 6))
    unique_labels = set(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique_labels), 1)))
    for k, color in zip(unique_labels, colors):
        if k == -1:
            color = noise_color
            label = "Noise"
        else:
            label = f"Cluster {k}"
        mask = labels == k
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1],
                    c=[color], label=label, s=40, alpha=0.7,
                    edgecolor="k", linewidth=0.3)
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X",
                    s=200, label="Centroids", edgecolor="k", linewidth=1.5)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if fname:
        save_fig(fname)
    plt.show()


# All evaluation results for the comparison table.
all_results = []

# ===========================================================================
# PART A — K-Means
# ===========================================================================
print("\n" + "=" * 70)
print("PART A — K-Means Clustering")
print("=" * 70)

# Elbow Method: SSE (inertia) vs K for K = 2..10.
k_range = range(2, 11)
inertias = []
silhouettes = []
dbis = []
chis = []

for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                random_state=RANDOM_SEED)
    km.fit(X_scaled)
    labels = km.labels_
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))
    dbis.append(davies_bouldin_score(X_scaled, labels))
    chis.append(calinski_harabasz_score(X_scaled, labels))

# Elbow plot.
plt.figure(figsize=(7, 4))
plt.plot(k_range, inertias, marker="o", color="steelblue")
plt.xlabel("K (number of clusters)")
plt.ylabel("SSE / Inertia")
plt.title("K-Means — Elbow Method (SSE vs K)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical5_kmeans_elbow.png")
plt.show()

# Silhouette vs K.
plt.figure(figsize=(7, 4))
plt.plot(k_range, silhouettes, marker="o", color="seagreen")
plt.xlabel("K (number of clusters)")
plt.ylabel("Silhouette Score")
plt.title("K-Means — Silhouette Score vs K")
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical5_kmeans_silhouette_vs_k.png")
plt.show()

# Choose optimal K: highest silhouette (with elbow as sanity check).
best_k = k_range[int(np.argmax(silhouettes))]
print(f"\nElbow method + Silhouette suggest K ≈ {best_k}")

# Final K-Means with best K.
kmeans = KMeans(n_clusters=best_k, init="k-means++", n_init=10,
                random_state=RANDOM_SEED)
kmeans_labels = kmeans.fit_predict(X_scaled)
res_km = evaluate_clustering(X_scaled, kmeans_labels, y_true, "K-Means")
all_results.append(res_km)

# Visualize K-Means clusters in PCA space.
plot_clusters_2d(
    X_pca, kmeans_labels, centroids=kmeans.cluster_centers_,
    title=f"K-Means (K={best_k}) Clusters — PCA Space",
    fname="practical5_kmeans_clusters.png"
)

# Compare K-Means metrics with true labels (external validation only).
print("\nK-Means cluster vs true class crosstab (post-hoc, not used in training):")
crosstab = pd.crosstab(pd.Series(kmeans_labels, name="Cluster"),
                       pd.Series(y_true, name="True Class"))
print(crosstab)

# ===========================================================================
# PART B — DBSCAN
# ===========================================================================
print("\n" + "=" * 70)
print("PART B — DBSCAN Clustering")
print("=" * 70)

# K-Distance Graph to find optimal eps: distance to Kth nearest neighbour
# where K = MinPts. Rule of thumb: MinPts = 2 * n_features.
n_features = X_scaled.shape[1]
min_pts = 2 * n_features
print(f"Rule of thumb: MinPts = 2 * n_features = {min_pts}")

# Compute distance to the min_pts-th nearest neighbour for each point.
from sklearn.neighbors import NearestNeighbors

nbrs = NearestNeighbors(n_neighbors=min_pts)
nbrs.fit(X_scaled)
distances, indices = nbrs.kneighbors(X_scaled)
k_distances = distances[:, -1]  # distance to the min_pts-th neighbour
k_distances_sorted = np.sort(k_distances)

# K-distance graph.
plt.figure(figsize=(7, 4))
plt.plot(k_distances_sorted, color="steelblue")
plt.xlabel("Points (sorted by distance to k-th neighbour)")
plt.ylabel(f"Distance to {min_pts}-th nearest neighbour")
plt.title("DBSCAN — K-Distance Graph (find knee = optimal eps)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_fig("practical5_dbscan_k_distance.png")
plt.show()

# Heuristic knee detection: point of maximum curvature (simple approximation).
# Find the index with the largest second-difference (elbow/knee).
if len(k_distances_sorted) > 2:
    second_diff = np.diff(k_distances_sorted, n=2)
    knee_idx = int(np.argmax(np.abs(second_diff))) + 1
    eps_optimal = k_distances_sorted[knee_idx]
else:
    eps_optimal = 0.5
print(f"Heuristic knee point -> optimal eps ≈ {eps_optimal:.4f}")

# Run DBSCAN with chosen eps and min_pts.
dbscan = DBSCAN(eps=eps_optimal, min_samples=min_pts)
dbscan_labels = dbscan.fit_predict(X_scaled)
res_db = evaluate_clustering(X_scaled, dbscan_labels, y_true, "DBSCAN")
all_results.append(res_db)

# Visualize DBSCAN clusters in PCA space (noise highlighted).
plot_clusters_2d(
    X_pca, dbscan_labels,
    title=f"DBSCAN (eps={eps_optimal:.3f}, MinPts={min_pts}) — PCA Space",
    fname="practical5_dbscan_clusters.png"
)

# ===========================================================================
# Supplementary: Non-convex datasets (make_moons, make_circles)
# ===========================================================================
print("\n" + "=" * 70)
print("Supplementary — Non-convex datasets: K-Means vs DBSCAN")
print("=" * 70)

moons_X, moons_y = make_moons(n_samples=300, noise=0.05, random_state=RANDOM_SEED)
circles_X, circles_y = make_circles(n_samples=300, noise=0.05,
                                    factor=0.5, random_state=RANDOM_SEED)

moons_scaled = StandardScaler().fit_transform(moons_X)
circles_scaled = StandardScaler().fit_transform(circles_X)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

titles = ["make_moons — True labels", "make_moons — K-Means", "make_moons — DBSCAN",
          "make_circles — True labels", "make_circles — K-Means", "make_circles — DBSCAN"]
datasets = [
    (moons_X, moons_y, None),
    (moons_scaled, None, KMeans(n_clusters=2, n_init=10, random_state=RANDOM_SEED).fit_predict(moons_scaled)),
    (moons_scaled, None, DBSCAN(eps=0.3, min_samples=5).fit_predict(moons_scaled)),
    (circles_X, circles_y, None),
    (circles_scaled, None, KMeans(n_clusters=2, n_init=10, random_state=RANDOM_SEED).fit_predict(circles_scaled)),
    (circles_scaled, None, DBSCAN(eps=0.3, min_samples=5).fit_predict(circles_scaled)),
]

for ax, (data2d, true_lbl, pred_lbl), title in zip(axes.ravel(), datasets, titles):
    if true_lbl is not None:
        ax.scatter(data2d[:, 0], data2d[:, 1], c=true_lbl, cmap="tab10", s=30, edgecolor="k", linewidth=0.3)
    else:
        ax.scatter(data2d[:, 0], data2d[:, 1], c=pred_lbl, cmap="tab10", s=30, edgecolor="k", linewidth=0.3)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
save_fig("practical5_nonconvex_comparison.png")
plt.show()

print("""
Why DBSCAN succeeds where K-Means fails on non-convex data:
  - K-Means assumes spherical (convex) clusters and assigns every point to
    the nearest centroid; it cannot capture interleaving half-circles or
    concentric rings.
  - DBSCAN grows clusters from dense regions via density-reachability, so it
    can find arbitrarily shaped clusters and label sparse points as noise.
""")

# ===========================================================================
# Self-Study — Hierarchical Clustering
# ===========================================================================
print("\n" + "=" * 70)
print("SELF-STUDY — Hierarchical Clustering (Agglomerative, Ward linkage)")
print("=" * 70)

# Dendrogram (full) using scipy linkage.
Z = linkage(X_scaled, method="ward")
plt.figure(figsize=(10, 5))
dendrogram(Z, labels=y_true, leaf_rotation=90, leaf_font_size=8,
           color_threshold=0.7 * max(Z[:, 2]))
plt.title("Hierarchical Clustering — Dendrogram (Ward linkage, Iris)")
plt.xlabel("Sample index")
plt.ylabel("Distance")
plt.tight_layout()
save_fig("practical5_hierarchical_dendrogram.png")
plt.show()

# Agglomerative clustering with Ward linkage, K=3.
hier = AgglomerativeClustering(n_clusters=3, linkage="ward")
hier_labels = hier.fit_predict(X_scaled)
res_hier = evaluate_clustering(X_scaled, hier_labels, y_true, "Hierarchical (Ward)")
all_results.append(res_hier)

plot_clusters_2d(
    X_pca, hier_labels,
    title="Hierarchical Clustering (Ward, K=3) — PCA Space",
    fname="practical5_hierarchical_clusters.png"
)

print("""
Linkage methods:
  - Single:  distance between closest points of two clusters (can chain).
  - Complete: distance between farthest points (compact clusters).
  - Average: average pairwise distance.
  - Ward:    minimises within-cluster variance (recommended; tends to
             produce balanced, spherical clusters).
""")

# ===========================================================================
# FINAL COMPARISON TABLE
# ===========================================================================
print("\n" + "=" * 70)
print("FINAL COMPARISON TABLE")
print("=" * 70)

table_rows = []
for res in all_results:
    table_rows.append({
        "Model": res["model"],
        "Silhouette": f"{res['silhouette']:.4f}" if res["silhouette"] is not None else "N/A",
        "DBI": f"{res['dbi']:.4f}" if res["dbi"] is not None else "N/A",
        "ARI": f"{res['ari']:.4f}" if res["ari"] is not None else "N/A",
        "NMI": f"{res['nmi']:.4f}" if res["nmi"] is not None else "N/A",
        "# Clusters": res["n_clusters"],
        "# Noise": res["n_noise"],
    })
comparison_df = pd.DataFrame(table_rows)
print(comparison_df.to_string(index=False))
comparison_df.to_csv("practical5_comparison_table.csv", index=False)
print("\n[Saved] practical5_comparison_table.csv")

# Best params summary.
print("\nBest parameters:")
print(f"  K-Means:        K={best_k}, init=k-means++")
print(f"  DBSCAN:         eps={eps_optimal:.4f}, MinPts={min_pts}")
print(f"  Hierarchical:   K=3, linkage=ward")

print("""
Interpretation:
  - Silhouette close to 1 = compact, well-separated clusters.
  - Lower DBI = better clustering.
  - ARI/NMI near 1 = clusters match true labels well (external validation).
  - DBSCAN automatically detects noise (label = -1) and finds arbitrary shapes;
    K-Means requires K upfront and assumes spherical clusters.
""")

print("\n" + "=" * 70)
print("Practical 5 complete.")
print("=" * 70)
