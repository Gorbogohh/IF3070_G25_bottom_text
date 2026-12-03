"""Pembagian data: stratified split dan k-fold, seed tetap."""
import numpy as np


def stratified_split(y, test_size=0.2, seed=42):
    """Bagi indeks jadi (train, val) dengan proporsi kelas sama."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    train_parts, val_parts = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * test_size))
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(val_parts))


def random_split(n, test_size=0.2, seed=42):
    """Bagi indeks acak (buat regresi)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(n * test_size))
    return np.sort(idx[n_val:]), np.sort(idx[:n_val])


def kfold_indices(n, k=5, seed=42, y=None):
    """Daftar (train_idx, val_idx) utk k-fold CV; stratified kalo y diberikan."""
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    if y is None:
        idx = rng.permutation(n)
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i] = chunk
    else:
        y = np.asarray(y)
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            for i, chunk in enumerate(np.array_split(idx, k)):
                folds[i].append(chunk)
        folds = [np.concatenate(f) for f in folds]
    out = []
    for i in range(k):
        val = np.sort(np.asarray(folds[i]))
        train = np.sort(np.concatenate([np.asarray(folds[j]) for j in range(k) if j != i]))
        out.append((train, val))
    return out
