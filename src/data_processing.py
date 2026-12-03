"""Cleaning, transformasi, seleksi fitur, reduksi dimensi.

Semua statistik cuma dihitung dr data latih (fit). Data uji cuma di-transform (aturan spek).
"""
import os

import numpy as np
import pandas as pd

from .pca import PCA

ID_COL = "id"
TARGET_COL = "target"


def load_split(data_dir):
    """Muat train.csv dan test.csv. String kosong dibaca NaN."""
    train = pd.read_csv(os.path.join(data_dir, "train.csv"), na_values=[""], keep_default_na=False)
    test = pd.read_csv(os.path.join(data_dir, "test.csv"), na_values=[""], keep_default_na=False)
    return train, test


def feature_columns(df):
    return [c for c in df.columns if c not in (ID_COL, TARGET_COL)]


def quality_report(df, sentinel_cols=()):
    """Laporan kualitas per fitur: tipe, unik, missing, sentinel -1, pencilan (IQR)."""
    rows = []
    for c in feature_columns(df):
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        is_num = num.notna().sum() >= 0.95 * max(s.notna().sum(), 1)
        n_out = None
        if is_num:
            q1, q3 = num.quantile(0.25), num.quantile(0.75)
            iqr = q3 - q1
            n_out = int(((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum()) if iqr > 0 else None
        rows.append({
            "fitur": c,
            "tipe": ("kategorikal" if not is_num else ("biner" if s.nunique() <= 2 else "numerik")),
            "unik": int(s.nunique()),
            "missing": int(s.isna().sum()),
            "sentinel_-1": int((num == -1).sum()) if (c in sentinel_cols and is_num) else 0,
            "outlier_iqr": n_out,
        })
    return pd.DataFrame(rows)


def drop_duplicate_rows(df):
    """Hapus baris duplikat (kolom id diabaikan). Cuma utk data latih."""
    cols = [c for c in df.columns if c != ID_COL]
    return df.drop_duplicates(subset=cols).reset_index(drop=True)


def class_balance(y):
    """Proporsi tiap kelas buat cek apakah seimbang."""
    y = np.asarray(y)
    vals, cnt = np.unique(y, return_counts=True)
    return {int(v) if float(v).is_integer() else float(v): int(c) for v, c in zip(vals, cnt)}


def random_oversample(X, y, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max()
    idx = []
    for c, n in zip(classes, counts):
        members = np.where(y == c)[0]
        extra = rng.choice(members, size=target - n, replace=True) if n < target else np.array([], dtype=int)
        idx.append(np.concatenate([members, extra]))
    idx = np.sort(np.concatenate(idx))
    return X[idx], y[idx]


class Preprocessor:
    """Pipeline preprocessing: fit di data latih, transform untuk data lain.

    sentinel_cols : kolom bernilai -1 (tidak diketahui) jadi NaN
    outlier       : None, 'iqr' (pangkas ke pagar IQR), 'log1p' (kolom skew > skew_threshold).
                    log1p di luar materi, praktik umum untuk ekor panjang (numpy.log1p), dipilih lewat CV
    imputer       : 'median'/'mean' (numerik), kategorikal selalu modus
    scaler        : 'minmax', 'standard', None
    corr_threshold: pasangan fitur dgn |korelasi| di atas ini, buang satu
    select_k      : ambil k fitur dengan |korelasi dgn target| terbesar
    pca           : None, jml komponen (int), atau proporsi varians (float)
    """

    def __init__(self, sentinel_cols=(), outlier=None, imputer="median", scaler="minmax",
                 add_missing_indicator=False, drop_first=False, corr_threshold=None,
                 select_k=None, pca=None, skew_threshold=2.0, numeric_ratio=0.95):
        if outlier not in (None, "iqr", "log1p"):
            raise ValueError("outlier harus None, 'iqr', atau 'log1p'")
        if scaler not in (None, "minmax", "standard"):
            raise ValueError("scaler harus None, 'minmax', atau 'standard'")
        if imputer not in ("median", "mean"):
            raise ValueError("imputer harus 'median' atau 'mean'")
        self.sentinel_cols = list(sentinel_cols)
        self.outlier = outlier
        self.imputer = imputer
        self.scaler = scaler
        self.add_missing_indicator = add_missing_indicator
        self.drop_first = drop_first
        self.corr_threshold = corr_threshold
        self.select_k = select_k
        self.pca = pca
        self.skew_threshold = skew_threshold
        self.numeric_ratio = numeric_ratio

    def _numeric_clean(self, df):
        """Numerik ke float, sentinel jadi NaN, lalu tangani pencilan."""
        block = pd.DataFrame(index=df.index)
        for c in self.num_cols_:
            v = pd.to_numeric(df[c], errors="coerce").astype(float)
            if c in self.sentinel_cols:
                v = v.mask(v == -1)
            if self.outlier == "iqr" and c in self.iqr_bounds_:
                lo, hi = self.iqr_bounds_[c]
                v = v.clip(lower=lo, upper=hi)
            elif self.outlier == "log1p" and c in self.log_cols_:
                v = np.log1p(v.clip(lower=0))
            block[c] = v
        return block

    def _assemble(self, df, impute, encode):
        """Susun matriks fitur (sebelum seleksi dan skala)."""
        num = self._numeric_clean(df)
        parts, names = [], []
        indicators = {}
        for c in self.missing_cols_:
            src_na = num[c].isna() if c in self.num_cols_ else df[c].isna()
            indicators[f"{c}__missing"] = src_na.astype(float).values
        if impute:
            num = num.fillna(self.fill_)
        parts.append(num.values.astype(float))
        names += list(self.num_cols_)

        cat_index = []
        for c in self.cat_cols_:
            s = df[c]
            if impute:
                s = s.fillna(self.mode_[c])
            if encode == "ordinal":
                code_map = {lv: i for i, lv in enumerate(self.levels_[c])}
                codes = s.map(code_map).astype(float).values   # nilai ga dikenal jadi NaN
                cat_index.append(len(names))
                parts.append(codes[:, None])
                names.append(c)
            else:
                levels = self.levels_[c][1:] if self.drop_first else self.levels_[c]
                for lv in levels:
                    col = (s == lv).astype(float).values
                    if not impute:
                        col = np.where(s.isna().values, np.nan, col)
                    parts.append(col[:, None])
                    names.append(f"{c}={lv}")
        if self.add_missing_indicator:
            for k, v in indicators.items():
                parts.append(v[:, None])
                names.append(k)
        self.cat_index_ = cat_index
        return np.hstack(parts), names

    def fit(self, df):
        feats = feature_columns(df)
        self.num_cols_, self.cat_cols_ = [], []
        for c in feats:
            nonnull = df[c].notna().sum()
            ok = pd.to_numeric(df[c], errors="coerce").notna().sum()
            (self.num_cols_ if nonnull and ok >= self.numeric_ratio * nonnull else self.cat_cols_).append(c)

        # statistik pencilan (setelah sentinel jadi NaN)
        raw = pd.DataFrame(index=df.index)
        for c in self.num_cols_:
            v = pd.to_numeric(df[c], errors="coerce").astype(float)
            raw[c] = v.mask(v == -1) if c in self.sentinel_cols else v
        self.iqr_bounds_, self.log_cols_, self.outlier_counts_ = {}, [], {}
        for c in self.num_cols_:
            v = raw[c].dropna()
            if v.nunique() <= 2:
                continue
            q1, q3 = v.quantile(0.25), v.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                self.iqr_bounds_[c] = (float(lo), float(hi))
                self.outlier_counts_[c] = int(((v < lo) | (v > hi)).sum())
            if (v >= 0).all() and v.skew() > self.skew_threshold:
                self.log_cols_.append(c)

        # imputasi: median/mean buat numerik (setelah pencilan), modus buat kategorikal
        cleaned = self._numeric_clean(df)
        self.fill_ = (cleaned.median() if self.imputer == "median" else cleaned.mean()).to_dict()
        self.mode_ = {c: df[c].mode(dropna=True).iloc[0] for c in self.cat_cols_}
        self.levels_ = {c: sorted(df[c].dropna().unique().tolist()) for c in self.cat_cols_}
        # kolom yang punya nilai kosong di data latih
        self.missing_cols_ = [c for c in feats
                              if (cleaned[c].isna().any() if c in self.num_cols_ else df[c].isna().any())]

        X, names = self._assemble(df, impute=True, encode="onehot")
        self.names_all_ = names

        # slect fitur (dr data latih)
        keep = np.arange(X.shape[1])
        if self.corr_threshold is not None:
            keep = self._drop_correlated(X, keep, self.corr_threshold)
        if self.select_k is not None:
            if TARGET_COL not in df.columns:
                raise ValueError("select_k membutuhkan kolom target di data latih")
            keep = self._filter_top_k(X, df[TARGET_COL].values.astype(float), keep, self.select_k)
        self.keep_ = keep
        Xk = X[:, keep]
        self.names_ = [names[i] for i in keep]

        # skala
        if self.scaler == "minmax":
            self.lo_ = Xk.min(axis=0)
            rng = Xk.max(axis=0) - self.lo_
            self.rng_ = np.where(rng == 0, 1.0, rng)
        elif self.scaler == "standard":
            self.lo_ = Xk.mean(axis=0)
            sd = Xk.std(axis=0)
            self.rng_ = np.where(sd == 0, 1.0, sd)
        else:
            self.lo_, self.rng_ = np.zeros(Xk.shape[1]), np.ones(Xk.shape[1])

        # reduksi dimensi
        self.pca_ = None
        if self.pca is not None:
            self.pca_ = PCA(self.pca).fit((Xk - self.lo_) / self.rng_)
        return self

    @staticmethod
    def _drop_correlated(X, keep, thr):
        kept = []
        Xs = X[:, keep]
        std = Xs.std(axis=0)
        for a in range(Xs.shape[1]):
            if std[a] == 0:
                continue
            drop = False
            for b in kept:
                r = np.corrcoef(Xs[:, a], Xs[:, b])[0, 1]
                if abs(r) > thr:
                    drop = True
                    break
            if not drop:
                kept.append(a)
        return keep[np.array(kept, dtype=int)]

    @staticmethod
    def _filter_top_k(X, y, keep, k):
        Xs = X[:, keep]
        yc = y - y.mean()
        xc = Xs - Xs.mean(axis=0)
        denom = np.sqrt((xc ** 2).sum(axis=0) * (yc ** 2).sum())
        corr = np.abs((xc * yc[:, None]).sum(axis=0) / np.where(denom == 0, np.inf, denom))
        top = np.argsort(-corr, kind="mergesort")[:k]
        return keep[np.sort(top)]

    def transform(self, df, impute=True, scale=True, encode="onehot"):
        """Kembalikan (X, nama_fitur). impute=False biarkan NaN; scale=False lewati skala dan
        PCA (buat Naive Bayes); encode: 'onehot' atau 'ordinal'."""
        X, names = self._assemble(df, impute=impute, encode=encode)
        if encode == "ordinal":
            return X, names
        Xk = X[:, self.keep_]
        if impute and scale:
            Xk = (Xk - self.lo_) / self.rng_
            if self.pca_ is not None:
                Xk = self.pca_.transform(Xk)
                return Xk, [f"PC{i + 1}" for i in range(Xk.shape[1])]
        return Xk, list(self.names_)

    @staticmethod
    def ids(df):
        return df[ID_COL].values

    @staticmethod
    def targets(df):
        return df[TARGET_COL].values


def target_correlation_weights(X, y, power=0.5):
    """Bobot fitur KNN = |korelasi Pearson dgn target| ** power, dr data latih saja.

    Di luar materi. Bentuk bobotnya pilihan sendiri, dipilih lewat CV."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        if X[:, j].std() > 0 and y.std() > 0:
            r[j] = abs(np.corrcoef(X[:, j], y)[0, 1])
    return np.nan_to_num(r) ** power
