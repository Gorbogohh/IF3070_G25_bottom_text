"""Train-only CSV preprocessing and NumPy batch gradient descent."""
import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np

CATS = ['posisi_utama', 'kaki_dominan', 'tipe_badan']
MISSING = {'', 'na', 'nan', 'null', 'none', 'n/a'}

class Row:
    __slots__ = ('values', 'index')
    def __init__(self, values, index):
        self.values, self.index = values, index
    def __getitem__(self, key): return self.values[self.index[key]]
    def __iter__(self): return iter(self.index)

def read_data(path, member):
    import sys
    with zipfile.ZipFile(path) as z:
        with z.open(member) as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig'))
            index = {k:i for i,k in enumerate(next(reader))}
            return [Row([sys.intern(v) for v in row], index) for row in reader]

def number(v):
    if v.strip().lower() in MISSING:
        return np.nan
    x = float(v)
    if not np.isfinite(x):
        raise ValueError('Nonfinite input')
    return x

class Preprocess:
    def fit(self, rows):
        self.numeric = [k for k in rows[0] if k not in CATS + ['id', 'target']]
        x = np.array([[number(r[k]) for k in self.numeric] for r in rows])
        self.median = np.nanmedian(x, axis=0)
        if not np.isfinite(self.median).all():
            raise ValueError('All-missing numeric column')
        x = np.where(np.isnan(x), self.median, x)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.levels = {k: sorted({self.category(r[k]) for r in rows}) for k in CATS}
        self.features = self.numeric + [k + '=' + v for k in CATS for v in self.levels[k][1:]]
        return self

    @staticmethod
    def category(v):
        return '__MISSING__' if v.strip().lower() in MISSING else v

    def transform(self, rows):
        x = np.array([[number(r[k]) for k in self.numeric] for r in rows])
        x = (np.where(np.isnan(x), self.median, x) - self.mean) / self.scale
        cols = [np.array([self.category(r[k]) == v for r in rows], dtype=float) for k in CATS for v in self.levels[k][1:]]
        return np.column_stack([x] + cols) if cols else x

    def save(self, path):
        state = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}
        Path(path).write_text(json.dumps(state, indent=2))

    @classmethod
    def load(cls, path):
        p = cls()
        p.__dict__.update(json.loads(Path(path).read_text()))
        for k in ['median', 'mean', 'scale']:
            setattr(p, k, np.array(getattr(p, k)))
        return p

class Scratch:
    """OLS/L2 batch GD; L1 supports basic subgradient GD and proximal GD.

    J = mean(residual**2)/2 + lambda*||w||²/2 (L2),
    or lambda*||w||_1 (L1). Intercept is never penalized.
    Gram products exactly equal full-batch data gradients, avoiding repeated
    passes over X. Centering analytically minimizes the unpenalized intercept.
    """
    def __init__(self, penalty='ols', lam=0., algorithm='proximal', max_iter=1000000, tol=1e-8):
        self.penalty, self.lam, self.algorithm = penalty, lam, algorithm
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y):
        if self.penalty not in ['ols', 'l1', 'l2'] or self.lam < 0:
            raise ValueError('Invalid penalty')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite training input')
        n, d = X.shape
        xm, ym = X.mean(axis=0), float(y.mean())
        G = X.T @ X / n - np.outer(xm, xm)
        c = X.T @ y / n - xm * ym
        yy = float(np.mean((y-ym)**2))
        ridge = self.lam if self.penalty == 'l2' else 0.
        self.lr = 1 / max(float(np.linalg.eigvalsh(G)[-1]) + ridge, 1e-12)
        w = np.zeros(d)
        self.history = []
        self.converged = False
        for i in range(self.max_iter):
            grad = G @ w - c + ridge * w
            step = self.lr
            if self.penalty == 'l1' and self.algorithm == 'subgradient':
                grad += self.lam * np.sign(w)
                step /= np.sqrt(1 + i / 100)
            new = w - step * grad
            if self.penalty == 'l1' and self.algorithm == 'proximal':
                new = np.sign(new) * np.maximum(np.abs(new) - step*self.lam, 0)
            delta = np.max(np.abs(new-w)) / step
            w = new
            if i % 100 == 0 or delta < self.tol or i == self.max_iter-1:
                loss = .5*(w @ G @ w - 2*c @ w + yy)
                loss += ridge*.5*(w @ w)
                if self.penalty == 'l1':
                    loss += self.lam*np.abs(w).sum()
                self.history.append([i+1, float(loss)])
            if delta < self.tol:
                self.converged = True
                break
        self.w, self.b = w, ym-xm@w
        self.iterations, self.stationarity = i+1, float(delta)
        return self

    def predict(self, X):
        return X @ self.w + self.b

    def save(self, path):
        state = {k: v.tolist() if isinstance(v, np.ndarray) else v for k,v in vars(self).items()}
        Path(path).write_text(json.dumps(state))

    @classmethod
    def load(cls, path):
        m = cls()
        m.__dict__.update(json.loads(Path(path).read_text()))
        m.w = np.array(m.w)
        return m
