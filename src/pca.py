"""PCA lewat SVD. n_components: jml komponen (int) atau proporsi varians (0-1)."""
import numpy as np


class PCA:
    def __init__(self, n_components=0.95):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # tanda komponen dibuat tetap (elemen terbesar positif)
        signs = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])
        signs[signs == 0] = 1.0
        Vt = Vt * signs[:, None]
        var = (S ** 2) / (len(X) - 1)
        ratio = var / var.sum()
        if isinstance(self.n_components, float) and 0 < self.n_components < 1:
            k = int(np.searchsorted(np.cumsum(ratio), self.n_components) + 1)
        else:
            k = int(self.n_components)
        k = max(1, min(k, Vt.shape[0]))
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.n_components_ = k
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
