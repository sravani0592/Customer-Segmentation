# src/clustering.py

from sklearn.cluster import KMeans

def find_clusters(X, n_clusters=5):

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42
    )

    labels = model.fit_predict(X)

    return model, labels