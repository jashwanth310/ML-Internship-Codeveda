# ============================================================
#  Level 2 - Task 3: K-Means Clustering
#  Dataset : Customer Churn Dataset (Customer Segmentation)
#  Tools   : Python, pandas, scikit-learn, matplotlib, seaborn
#  Author  : [Your Name]
# ============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                  # saves plots as files (works in PyCharm)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# -------------------------------------------------------
# STEP 1: Load the Dataset
#
# K-Means is UNSUPERVISED learning — it finds hidden
# groups in data WITHOUT using any labels.
#
# We use the churn dataset to segment customers into
# groups based on their behaviour — even though we
# already know who churned, K-Means discovers natural
# groupings on its own without seeing those labels.
#
# NOTE: Update filename below to match your actual file.
# -------------------------------------------------------
print("=" * 50)
print("STEP 1: Loading the Customer Dataset")
print("=" * 50)

df = pd.read_csv("churn_data.csv")

print("\n  First 5 rows:")
print(df.head())
print(f"\n  Shape   : {df.shape}")
print(f"\n  Columns : {df.columns.tolist()}")
print("\n  Data Types:")
print(df.dtypes)


# -------------------------------------------------------
# STEP 2: Handle Missing Values
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 2: Handling Missing Values")
print("=" * 50)

print("\n  Missing values before cleaning:")
print(df.isnull().sum())

fill_values = {}
for col in df.columns:
    if not pd.api.types.is_numeric_dtype(df[col]):
        fill_values[col] = df[col].mode()[0]
    else:
        fill_values[col] = (
            df[col].median() if df[col].skew() > 1 else df[col].mean()
        )

df = df.fillna(fill_values)
print("\n  All missing values handled.")


# -------------------------------------------------------
# STEP 3: Prepare Data for Clustering
#
# K-Means only works on NUMBERS — not text.
# Steps:
#   1. Drop ID columns (not useful)
#   2. Drop the target column (Churn) — K-Means is
#      unsupervised so it should NOT see labels
#   3. Encode remaining text columns
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 3: Preparing Data for Clustering")
print("=" * 50)

# Drop ID columns
id_cols = [col for col in df.columns
           if any(word in col.lower() for word in ["id", "customerid", "rownum"])]
if id_cols:
    df = df.drop(columns=id_cols)
    print(f"\n  Dropped ID columns: {id_cols}")

# Store churn labels separately (for interpretation later)
col_lower_map  = {col.lower(): col for col in df.columns}
churn_col      = col_lower_map.get("churn", None)

if churn_col:
    churn_labels = df[churn_col].copy()
    df_cluster   = df.drop(columns=[churn_col])
    print(f"\n  Stored '{churn_col}' for later interpretation.")
    print(f"  Clustering will NOT use this column.")
else:
    churn_labels = None
    df_cluster   = df.copy()

# Encode text columns
cat_cols = df_cluster.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    print(f"\n  Encoding text columns: {cat_cols}")
    df_cluster = pd.get_dummies(df_cluster, columns=cat_cols, drop_first=True)

# Fix bool columns (pandas 2.0)
bool_cols = df_cluster.select_dtypes(include=["bool"]).columns
df_cluster[bool_cols] = df_cluster[bool_cols].astype(int)

print(f"\n  Features used for clustering: {df_cluster.shape[1]}")
print(f"  {df_cluster.columns.tolist()}")


# -------------------------------------------------------
# STEP 4: Scale the Features
#
# K-Means calculates DISTANCE between data points.
# Without scaling, features with large values (like
# monthly charges in hundreds) will dominate over
# features with small values (like tenure in months).
# Scaling puts all features on equal footing.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 4: Scaling Features")
print("=" * 50)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df_cluster)
X_scaled = pd.DataFrame(X_scaled, columns=df_cluster.columns)

print("\n  Scaling complete. All features have mean=0, std=1.")


# -------------------------------------------------------
# STEP 5: Find Optimal K Using the Elbow Method
#
# K-Means needs us to tell it HOW MANY clusters (K)
# to find. We don't always know this in advance.
#
# Elbow Method:
#   We run K-Means for K = 1 to 10.
#   Each time we record INERTIA — the total distance
#   of each point from its cluster center.
#
#   As K increases, inertia always drops.
#   But at some point, adding more clusters gives
#   very little improvement — that's the ELBOW.
#   The elbow point is the optimal K.
#
# Silhouette Score:
#   Measures how well each point fits its cluster
#   vs the neighbouring cluster.
#   Range: -1 to 1 (higher = better separated clusters)
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 5: Finding Optimal K (Elbow Method)")
print("=" * 50)

k_range    = range(2, 11)
inertias   = []
sil_scores = []

print(f"\n  {'K':<6} {'Inertia':<15} {'Silhouette Score'}")
print("  " + "-" * 35)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    inertia = kmeans.inertia_
    sil     = silhouette_score(X_scaled, kmeans.labels_)

    inertias.append(inertia)
    sil_scores.append(sil)

    print(f"  {k:<6} {inertia:<15.2f} {sil:.4f}")

# Best K by silhouette score
best_k = list(k_range)[np.argmax(sil_scores)]
print(f"\n  Best K by Silhouette Score = {best_k}")
print(f"  Best Silhouette Score      = {max(sil_scores):.4f}")


# -------------------------------------------------------
# STEP 6: Plot the Elbow Curve
#
# The bend in the curve shows where adding more
# clusters stops being useful.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 6: Plotting Elbow Curve")
print("=" * 50)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow curve
axes[0].plot(list(k_range), inertias, marker="o",
             color="blue", linewidth=2)
axes[0].axvline(x=best_k, color="red", linestyle="--",
                label=f"Best K = {best_k}")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia")
axes[0].set_title("Elbow Method")
axes[0].legend()
axes[0].grid(True)

# Silhouette scores
axes[1].plot(list(k_range), sil_scores, marker="s",
             color="orange", linewidth=2)
axes[1].axvline(x=best_k, color="red", linestyle="--",
                label=f"Best K = {best_k}")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score vs K")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("Finding Optimal Number of Clusters", fontsize=14)
plt.tight_layout()
plt.savefig("Task3_L2_elbow_curve.png", dpi=150)
plt.close()

print("\n  Elbow curve saved as 'Task3_L2_elbow_curve.png'")


# -------------------------------------------------------
# STEP 7: Train Final K-Means with Best K
#
# Now we train K-Means using the optimal K we found.
# Each customer gets assigned a cluster label (0, 1, 2...)
# -------------------------------------------------------
print("\n" + "=" * 50)
print(f"STEP 7: Training Final K-Means (K={best_k})")
print("=" * 50)

final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
final_kmeans.fit(X_scaled)

cluster_labels = final_kmeans.labels_
df_cluster["Cluster"] = cluster_labels

print(f"\n  K-Means trained successfully with K={best_k}")
print("\n  Customers per cluster:")
print(pd.Series(cluster_labels).value_counts().sort_index()
      .rename(lambda x: f"Cluster {x}"))


# -------------------------------------------------------
# STEP 8: Visualize Clusters Using PCA
#
# Our data has many features — we can't plot it directly.
# PCA (Principal Component Analysis) reduces it to
# just 2 dimensions so we can make a 2D scatter plot.
#
# Think of it like taking a photo (2D) of a 3D object
# — we lose some detail but can now SEE the clusters.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 8: Visualizing Clusters (2D Scatter Plot)")
print("=" * 50)

pca        = PCA(n_components=2, random_state=42)
X_pca      = pca.fit_transform(X_scaled)
pca_df     = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["Cluster"] = cluster_labels.astype(str)

explained  = pca.explained_variance_ratio_
print(f"\n  PCA explained variance:")
print(f"  PC1 = {explained[0]*100:.1f}%")
print(f"  PC2 = {explained[1]*100:.1f}%")
print(f"  Total = {sum(explained)*100:.1f}% of data captured")

# Scatter plot of clusters
plt.figure(figsize=(10, 7))
colors = sns.color_palette("Set2", best_k)

for i in range(best_k):
    mask = pca_df["Cluster"] == str(i)
    plt.scatter(
        pca_df.loc[mask, "PC1"],
        pca_df.loc[mask, "PC2"],
        label=f"Cluster {i}",
        color=colors[i],
        alpha=0.6,
        s=50
    )

plt.xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
plt.title(f"Customer Segments - K-Means (K={best_k})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Task3_L2_clusters_scatter.png", dpi=150)
plt.close()

print("\n  Cluster scatter plot saved as 'Task3_L2_clusters_scatter.png'")


# -------------------------------------------------------
# STEP 9: Interpret the Clustering Results
#
# We look at the average value of each feature
# per cluster to understand WHAT makes each cluster
# different from the others.
#
# This is called a Cluster Profile — it tells you:
#   Cluster 0 = young, low-spending customers
#   Cluster 1 = long-term, high-value customers
#   etc.
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 9: Interpreting Cluster Profiles")
print("=" * 50)

# Use original (unscaled) data + cluster labels
df_original          = df_cluster.drop(columns=["Cluster"]).copy()
df_original          = pd.DataFrame(
    scaler.inverse_transform(X_scaled.drop(columns=["Cluster"])
                             if "Cluster" in X_scaled.columns
                             else X_scaled),
    columns=df_cluster.drop(columns=["Cluster"]).columns
)
df_original["Cluster"] = cluster_labels

cluster_profile = df_original.groupby("Cluster").mean().round(2)

print("\n  Average feature values per cluster:")
print(cluster_profile.T.to_string())

# If churn labels exist, show churn rate per cluster
if churn_labels is not None:
    churn_series = churn_labels.copy()
    if churn_series.dtype == "object":
        churn_series = (churn_series.str.lower()
                        .map({"yes": 1, "no": 0, "true": 1, "false": 0})
                        .fillna(churn_series))
    churn_series = pd.to_numeric(churn_series, errors="coerce").fillna(0)

    churn_by_cluster = pd.DataFrame({
        "Cluster"       : cluster_labels,
        "Churn"         : churn_series.values
    }).groupby("Cluster")["Churn"].mean().round(4) * 100

    print("\n  Churn Rate per Cluster (%):")
    for cluster_id, rate in churn_by_cluster.items():
        risk = "HIGH RISK" if rate > 30 else "MEDIUM RISK" if rate > 15 else "LOW RISK"
        print(f"  Cluster {cluster_id} : {rate:.1f}% churn  ->  {risk}")


# -------------------------------------------------------
# STEP 10: Cluster Distribution Bar Chart
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 10: Plotting Cluster Distribution")
print("=" * 50)

cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()

plt.figure(figsize=(8, 5))
bars = plt.bar(
    [f"Cluster {i}" for i in cluster_counts.index],
    cluster_counts.values,
    color=sns.color_palette("Set2", best_k),
    edgecolor="black"
)
for bar, count in zip(bars, cluster_counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 5,
             str(count), ha="center", fontsize=11)

plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.title(f"Customers per Cluster (K={best_k})")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("Task3_L2_cluster_distribution.png", dpi=150)
plt.close()

print("\n  Cluster distribution chart saved as 'Task3_L2_cluster_distribution.png'")


# -------------------------------------------------------
# STEP 11: Save All Results
# -------------------------------------------------------
print("\n" + "=" * 50)
print("STEP 11: Saving Results")
print("=" * 50)

# K comparison table
k_comparison = pd.DataFrame({
    "K"                : list(k_range),
    "Inertia"          : [round(i, 2) for i in inertias],
    "Silhouette_Score" : [round(s, 4) for s in sil_scores]
})
k_comparison.to_csv("Task3_L2_k_comparison.csv", index=False)

# Cluster assignments
df_with_clusters          = df.copy()
df_with_clusters["Cluster"] = cluster_labels
df_with_clusters.to_csv("Task3_L2_clustered_data.csv", index=False)

# Cluster profile
cluster_profile.to_csv("Task3_L2_cluster_profile.csv")

print("\n  Files saved:")
print("  Task3_L2_k_comparison.csv")
print("  Task3_L2_clustered_data.csv")
print("  Task3_L2_cluster_profile.csv")
print("  Task3_L2_elbow_curve.png")
print("  Task3_L2_clusters_scatter.png")
print("  Task3_L2_cluster_distribution.png")


# -------------------------------------------------------
# DONE
# -------------------------------------------------------
print("\n" + "=" * 50)
print("Level 2 - Task 3 Complete!")
print("K-Means Clustering Implemented Successfully.")
print(f"Optimal K          : {best_k}")
print(f"Best Silhouette    : {max(sil_scores):.4f}")
print(f"Customers Clustered: {len(cluster_labels)}")
print("=" * 50)