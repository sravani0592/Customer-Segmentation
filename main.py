# main.py

import matplotlib
matplotlib.use('Agg')

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from src.data_preprocessing import preprocess_data
from src.rfm_analysis import create_rfm
from src.pca_analysis import apply_pca
from src.clustering import find_clusters
from src.visualization import (
    plot_elbow,
    plot_clusters,
    plot_pca
)

print("Loading Dataset...")

# Load Dataset
df = preprocess_data("dataset/Mall_Customers.csv")

print("Dataset Loaded Successfully!")

# Create RFM Features
rfm = create_rfm(df)

print("RFM Analysis Completed!")

# Feature Scaling
scaler = StandardScaler()

X = scaler.fit_transform(
    rfm[['Recency', 'Frequency', 'Monetary']]
)

print("Data Scaling Completed!")

# -------------------------
# Elbow Method
# -------------------------

inertia = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    inertia.append(kmeans.inertia_)

plot_elbow(inertia)

print("Elbow Graph Saved!")

# -------------------------
# Final Clustering
# -------------------------

model, labels = find_clusters(X, n_clusters=5)

rfm["Cluster"] = labels
df["Cluster"] = labels

print("Clustering Completed!")

# -------------------------
# Cluster Visualization
# -------------------------

plot_clusters(df)

print("Customer Cluster Graph Saved!")

# -------------------------
# PCA Analysis
# -------------------------

pca_data = apply_pca(X)

plot_pca(pca_data, labels)

print("PCA Graph Saved!")

# -------------------------
# Save Report
# -------------------------

rfm.to_csv(
    "outputs/cluster_report.csv",
    index=False
)

print("Cluster Report Saved!")

print("\n================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("================================")

print("\nGenerated Files:")
print("1. outputs/elbow_method.png")
print("2. outputs/customer_clusters.png")
print("3. outputs/pca_clusters.png")
print("4. outputs/cluster_report.csv")