"""Naive Bayes from scratch.

Kategorikal: frekuensi nilai atribut per kelas. alpha=0 = frekuensi murni,
alpha>0 = smoothing (di luar materi; Mitchell, Machine Learning 1997, bab 6).
Fitur numerik dibin dulu (discretizer.py). Hitungan pake log biar ga underflow.
GaussianNaiveBayes cuma pembanding.
"""
import numpy as np


class CategoricalNaiveBayes:
    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError("alpha tidak boleh negatif")
        self.alpha = float(alpha)

    def fit(self, X, y, n_categories=None):
        """X: kode kategori (int >= 0), y: label kelas."""
        X = np.asarray(X).astype(int)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        C, d = len(self.classes_), X.shape[1]
        if n_categories is None:
            n_categories = X.max(axis=0) + 1
        self.n_categories_ = np.asarray(n_categories, dtype=int)
        kmax = int(self.n_categories_.max())
        # counts_[j, c, v]: frekuensi atribut j bernilai v di kelas c
        self.counts_ = np.zeros((d, C, kmax))
        for j in range(d):
            for c in range(C):
                self.counts_[j, c, : self.n_categories_[j]] = np.bincount(
                    X[y_idx == c, j], minlength=self.n_categories_[j])[: self.n_categories_[j]]
        self.class_counts_ = np.bincount(y_idx, minlength=C).astype(float)
        self.priors_ = self.class_counts_ / self.class_counts_.sum()
        return self

    def _log_likelihood_table(self):
        """log P(atribut j = v | kelas c) untuk semua (j, c, v)."""
        a = self.alpha
        K = self.n_categories_[:, None, None].astype(float)
        num = self.counts_ + a
        den = self.class_counts_[None, :, None] + a * K
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(num) - np.log(den)

    def joint_log_likelihood(self, X):
        """log P(c) + sum log P(a_i | c), bentuk (n, n_kelas). Bisa -inf kalo alpha = 0."""
        X = np.asarray(X).astype(int)
        table = self._log_likelihood_table()
        kmax = table.shape[2]
        jll = np.tile(np.log(self.priors_), (len(X), 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            for j in range(X.shape[1]):
                codes = X[:, j]
                inrange = codes < self.n_categories_[j]
                safe = np.where(inrange, codes, 0)
                lp = table[j][:, safe].T
                # nilai yg belum pernah muncul dianggap count 0
                unseen = np.log(self.alpha) - np.log(self.class_counts_ + self.alpha * self.n_categories_[j])
                lp = np.where(inrange[:, None], lp, unseen[None, :])
                jll += lp
        return jll

    def joint_scores(self, X):
        """P(c) * prod P(a_i | c) tanpa log, persis rumus. Buat contoh kecil."""
        return np.exp(self.joint_log_likelihood(X))

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        dead = np.isneginf(jll).all(axis=1)# semua kelas nol (alpha=0): pakai prior
        jll[dead] = np.log(self.priors_)
        jll = jll - jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def mutual_information(self):
        """Informasi mutual (bit) tiap atribut dengan kelas."""
        out = np.zeros(self.counts_.shape[0])
        total = self.class_counts_.sum()
        for j in range(len(out)):
            joint = self.counts_[j, :, : self.n_categories_[j]] / total
            pc = joint.sum(axis=1, keepdims=True)
            pv = joint.sum(axis=0, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                term = joint * np.log2(joint / (pc * pv))
            out[j] = np.nansum(term)
        return out

    def save(self, path):
        np.savez(path, counts=self.counts_, class_counts=self.class_counts_, classes=self.classes_,
                 n_categories=self.n_categories_, alpha=self.alpha)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        obj = cls(alpha=float(d["alpha"]))
        obj.counts_ = d["counts"]
        obj.class_counts_ = d["class_counts"]
        obj.classes_ = d["classes"]
        obj.n_categories_ = d["n_categories"]
        obj.priors_ = obj.class_counts_ / obj.class_counts_.sum()
        return obj


class GaussianNaiveBayes:
    """NB utk fitur numerik, asumsi normal per kelas (pembanding)."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        eps = self.var_smoothing * np.var(X, axis=0).max()
        pri, mu, var = [], [], []
        for c in range(len(self.classes_)):
            Xc = X[y_idx == c]
            pri.append(len(Xc) / len(X))
            mu.append(Xc.mean(axis=0))
            var.append(Xc.var(axis=0) + eps)
        self.priors_, self.means_, self.vars_ = np.array(pri), np.array(mu), np.array(var)
        return self

    def joint_log_likelihood(self, X):
        X = np.asarray(X, dtype=float)
        jll = np.empty((len(X), len(self.classes_)))
        for i in range(len(self.classes_)):
            lp = -0.5 * np.log(2 * np.pi * self.vars_[i]) - (X - self.means_[i]) ** 2 / (2 * self.vars_[i])
            jll[:, i] = np.log(self.priors_[i]) + lp.sum(axis=1)
        return jll

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def save(self, path):
        np.savez(path, classes=self.classes_, priors=self.priors_, means=self.means_,
                 vars=self.vars_, var_smoothing=self.var_smoothing)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        obj = cls(var_smoothing=float(d["var_smoothing"]))
        obj.classes_, obj.priors_, obj.means_, obj.vars_ = d["classes"], d["priors"], d["means"], d["vars"]
        return obj
