"""
fit cuma nyimpen data, predict = voting k tetangga terdekat.
Jarak: hamming (kategorikal), manhattan/euclidean/minkowski (numerik).
weighted=True: voting 1/jarak (di luar materi, default mati). Seri: ambil label terkecil.
"""
import numpy as np


class KNNClassifier:
    def __init__(self, k=5, metric="euclidean", p=3, weighted=False, chunk_size=500):
        if metric not in ("euclidean", "manhattan", "minkowski", "hamming"):
            raise ValueError("metric harus euclidean, manhattan, minkowski, atau hamming")
        self.k = int(k)
        self.metric = metric
        self.p = float(p)
        self.weighted = bool(weighted)
        self.chunk_size = int(chunk_size)

    def fit(self, X, y):
        """Cuma nyimpen data latih."""
        self.X_ = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, self.y_idx_ = np.unique(y, return_inverse=True)
        if self.k > len(self.X_):
            raise ValueError("k lebih besar dari jumlah data latih")
        return self

    def _distances(self, A):
        """Matriks jarak (n_A, n_latih)."""
        X = self.X_
        if self.metric == "euclidean":
            sq = (A ** 2).sum(axis=1)[:, None] + (X ** 2).sum(axis=1)[None, :] - 2 * A @ X.T
            return np.sqrt(np.maximum(sq, 0.0))
        D = np.zeros((A.shape[0], X.shape[0]))
        for j in range(X.shape[1]):
            diff = A[:, j][:, None] - X[:, j][None, :]
            if self.metric == "manhattan":
                D += np.abs(diff)
            elif self.metric == "minkowski":
                D += np.abs(diff) ** self.p
            else:
                D += (diff != 0)
        if self.metric == "minkowski":
            D = D ** (1.0 / self.p)
        return D

    def kneighbors(self, X, k=None):
        """Jarak dan indeks k tetangga terdekat, urut dari yang terdekat."""
        k = self.k if k is None else int(k)
        A = np.asarray(X, dtype=float)
        dist = np.empty((len(A), k))
        idx = np.empty((len(A), k), dtype=int)
        for s in range(0, len(A), self.chunk_size):
            D = self._distances(A[s:s + self.chunk_size])
            order = np.argsort(D, axis=1, kind="stable")[:, :k]
            idx[s:s + self.chunk_size] = order
            dist[s:s + self.chunk_size] = np.take_along_axis(D, order, axis=1)
        return dist, idx

    def vote(self, dist, idx, k=None):
        """Voting k tetangga pertama (dist dan idx sudah urut). Hasil (n, n_kelas)."""
        k = self.k if k is None else int(k)
        labels = self.y_idx_[idx[:, :k]]
        w = 1.0 / (dist[:, :k] + 1e-12) if self.weighted else np.ones_like(dist[:, :k])
        out = np.zeros((len(labels), len(self.classes_)))
        for c in range(len(self.classes_)):
            out[:, c] = (w * (labels == c)).sum(axis=1)
        return out / out.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X, self.k)
        return self.vote(dist, idx, self.k)

    def predict(self, X):
        """Kelas mayoritas dr k tetangga."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def save(self, path):
        """Simpan ke .npz."""
        np.savez(path, X=self.X_, y_idx=self.y_idx_, classes=self.classes_, k=self.k,
                 metric=self.metric, p=self.p, weighted=self.weighted)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        obj = cls(k=int(d["k"]), metric=str(d["metric"]), p=float(d["p"]), weighted=bool(d["weighted"]))
        obj.X_ = d["X"]
        obj.y_idx_ = d["y_idx"]
        obj.classes_ = d["classes"]
        return obj
