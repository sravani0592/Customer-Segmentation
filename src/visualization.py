# src/visualization.py

import os
import matplotlib.pyplot as plt


# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)


def plot_elbow(inertia):

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(inertia) + 1),
        inertia,
        marker='o'
    )

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")

    plt.grid(True)

    plt.savefig(
        "outputs/elbow_method.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_clusters(df):

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        df["Annual Income (k$)"],
        df["Spending Score (1-100)"],
        c=df["Cluster"]
    )

    plt.title("Customer Segmentation")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")

    plt.colorbar(scatter)

    plt.savefig(
        "outputs/customer_clusters.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_pca(pca_data, labels):

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        pca_data[:, 0],
        pca_data[:, 1],
        c=labels
    )

    plt.title("PCA Cluster Visualization")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.colorbar(scatter)

    plt.savefig(
        "outputs/pca_clusters.png",
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()