"""Binning fitur numerik untuk Naive Bayes: 'width' (lebar sama) atau 'freq' (isi ~sama).
Kolom <= 2 nilai unik ga dibin. Batas bin dari data latih.
"""
import numpy as np


class Discretizer:
    def __init__(self, n_bins=10, strategy="freq"):
        if strategy not in ("width", "freq"):
            raise ValueError("strategy harus 'width' atau 'freq'")
        self.n_bins = int(n_bins)
        self.strategy = strategy

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.edges_ = []
        self.is_binary_ = []
        self.n_categories_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col[~np.isnan(col)])
            if len(uniq) <= 2:
                self.is_binary_.append(True)
                self.edges_.append(uniq)
                self.n_categories_.append(max(len(uniq), 1))
                continue
            if self.strategy == "width":
                edges = np.linspace(uniq.min(), uniq.max(), self.n_bins + 1)[1:-1]
            else:
                edges = np.quantile(col[~np.isnan(col)], np.linspace(0, 1, self.n_bins + 1)[1:-1])
            edges = np.unique(edges)           
            self.is_binary_.append(False)
            self.edges_.append(edges)
            self.n_categories_.append(len(edges) + 1)
        self.n_categories_ = np.array(self.n_categories_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros(X.shape, dtype=int)
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.is_binary_[j]:
                # nilai di luar data latih dipetakan ke kode terdekat
                u = self.edges_[j]
                out[:, j] = np.argmin(np.abs(col[:, None] - u[None, :]), axis=1) if len(u) else 0
            else:
                out[:, j] = np.searchsorted(self.edges_[j], col, side="right")
        return out

    def fit_transform(self, X):
        return self.fit(X).transform(X)
