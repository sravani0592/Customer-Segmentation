# src/pca_analysis.py

from sklearn.decomposition import PCA

def apply_pca(X):

    pca = PCA(n_components=2)

    principal_components = pca.fit_transform(X)

    return principal_components