import pickle

import numpy as np
import pandas as pd

_EPS = 1e-12


def _entropy_rows(counts):
    """Entropy untuk setiap baris matriks jumlah-kelas berbobot."""
    counts = np.atleast_2d(counts)
    totals = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(totals > 0, counts / totals, 0.0)
        logp = np.where(p > 0, np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -(p * logp).sum(axis=1)


def _split_info(parts, total):
    """Split information dari bobot tiap cabang (termasuk grup missing)."""
    parts = np.asarray([p for p in parts if p > _EPS], dtype=float)
    if total <= _EPS or len(parts) == 0:
        return 0.0
    p = parts / total
    return float(-(p * np.log2(p)).sum())


class _Node:
    __slots__ = ("dist", "feature", "threshold", "children", "branch_frac",
                 "child_map", "is_leaf", "val_dist")

    def __init__(self, dist):
        self.dist = dist              # jumlah berbobot tiap kelas di node ini
        self.val_dist = None          # jumlah kelas data validasi
        self.feature = None           # indeks fitur untuk split
        self.threshold = None         # threshold (fitur numerik)
        self.children = []            # list _Node
        self.branch_frac = None       # proporsi p_i tiap cabang (untuk missing)
        self.child_map = None         # kode kategori -> indeks child (kategorikal)
        self.is_leaf = True


class DecisionTreeC45:

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 min_gain=0.0, prune="rep", validation_fraction=1/3,
                 threshold_criterion="gain", categorical_features="auto",
                 random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.prune = prune
        self.validation_fraction = validation_fraction
        self.threshold_criterion = threshold_criterion
        self.categorical_features = categorical_features
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # Persiapan data
    # ------------------------------------------------------------------ #
    def _resolve_categorical(self, X):
        n_features = X.shape[1]
        is_cat = np.zeros(n_features, dtype=bool)
        spec = self.categorical_features
        if spec is None:
            return is_cat
        if isinstance(spec, str) and spec == "auto":
            if isinstance(X, pd.DataFrame):
                for j, col in enumerate(X.columns):
                    is_cat[j] = not pd.api.types.is_numeric_dtype(X[col])
            else:
                arr = np.asarray(X)
                if arr.dtype == object:
                    for j in range(n_features):
                        is_cat[j] = not _column_is_numeric(arr[:, j])
            return is_cat
        for item in spec:
            if isinstance(item, (int, np.integer)):
                is_cat[int(item)] = True
            else:
                is_cat[self.feature_names_.index(item)] = True
        return is_cat

    def _to_matrix(self, X, fitting):
        """Ubah input jadi matriks float: numerik apa adanya, kategorikal jadi
        kode integer. Nilai hilang (dan kategori baru saat prediksi) = NaN."""
        if isinstance(X, pd.DataFrame):
            if not fitting:
                missing_cols = [c for c in self.feature_names_ if c not in X.columns]
                if missing_cols:
                    raise ValueError(f"Kolom tidak ditemukan: {missing_cols}")
                X = X[self.feature_names_]
            columns = [X.iloc[:, j] for j in range(X.shape[1])]
        else:
            arr = np.asarray(X, dtype=object)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            columns = [pd.Series(arr[:, j]) for j in range(arr.shape[1])]

        n = len(columns[0]) if columns else 0
        M = np.empty((n, len(columns)), dtype=float)
        for j, col in enumerate(columns):
            if self.is_categorical_[j]:
                values = col.astype(object).to_numpy()
                miss = pd.isna(col).to_numpy()
                if fitting:
                    cats = sorted({v for v, m in zip(values, miss) if not m}, key=str)
                    self.categories_[j] = cats
                lookup = {v: k for k, v in enumerate(self.categories_[j])}
                M[:, j] = [np.nan if m else lookup.get(v, np.nan)
                           for v, m in zip(values, miss)]
            else:
                M[:, j] = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
        return M

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self, X, y):
        if self.prune not in ("rep", None, False):
            raise ValueError("prune harus 'rep' atau None.")
        if self.threshold_criterion not in ("gain_ratio", "gain"):
            raise ValueError("threshold_criterion harus 'gain' atau 'gain_ratio'.")

        if isinstance(X, pd.DataFrame):
            self.feature_names_ = [str(c) for c in X.columns]
            X = X.copy()
            X.columns = self.feature_names_
        else:
            n_feat = np.asarray(X).reshape(len(X), -1).shape[1]
            self.feature_names_ = [f"x{j}" for j in range(n_feat)]

        self.n_features_in_ = len(self.feature_names_)
        self.is_categorical_ = self._resolve_categorical(X)
        self.categories_ = [None] * self.n_features_in_
        self._X = self._to_matrix(X, fitting=True)

        y = np.asarray(y)
        if pd.isna(y).any():
            raise ValueError("Target y tidak boleh mengandung nilai kosong.")
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)

        all_idx = np.arange(len(self._y))
        w = np.ones(len(self._y))
        if self.prune == "rep":
            train_idx, val_idx = self._stratified_split(all_idx)
        else:
            train_idx, val_idx = all_idx, None

        # grow until fit (dibatasi parameter early stopping), lalu prune
        self.root_ = self._build(train_idx, w[train_idx], depth=0)
        if self.prune == "rep":
            self._reduced_error_prune(val_idx, w[val_idx])

        del self._X, self._y          # data training tidak ikut disimpan
        return self

    def _build(self, idx, w, depth):
        dist = np.bincount(self._y[idx], weights=w, minlength=self.n_classes_)
        node = _Node(dist)
        n_w = dist.sum()

        # berhenti jika sudah terklasifikasi sempurna atau kena batas early stop
        if (dist.max() >= n_w - _EPS
                or n_w < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        best = self._best_split(idx, w, dist)
        if best is None:
            return node

        f, kind, payload = best
        x = self._X[idx, f]
        miss = np.isnan(x)

        if kind == "num":
            thr, branch_w = payload
            masks = [(~miss) & (x <= thr), (~miss) & (x > thr)]
            node.threshold = thr
        else:
            codes, branch_w = payload
            masks = [(~miss) & (x == c) for c in codes]
            node.child_map = {int(c): k for k, c in enumerate(codes)}

        branch_w = np.asarray(branch_w, dtype=float)
        frac = branch_w / branch_w.sum()      
        node.feature = f
        node.branch_frac = frac
        node.is_leaf = False

        for k, mask in enumerate(masks):
            child_idx = np.concatenate([idx[mask], idx[miss]])
            child_w = np.concatenate([w[mask], w[miss] * frac[k]])
            keep = child_w > _EPS
            node.children.append(self._build(child_idx[keep], child_w[keep], depth + 1))
        return node

    def _best_split(self, idx, w, dist):
        total_w = dist.sum()
        candidates = []   # (fitur, gain, gain_ratio, payload)

        for f in range(self.n_features_in_):
            x = self._X[idx, f]
            known = ~np.isnan(x)
            w_known = w[known].sum()
            if w_known < 2 * self.min_samples_leaf:
                continue
            xk, yk, wk = x[known], self._y[idx][known], w[known]
            w_miss = total_w - w_known
            known_counts = np.bincount(yk, weights=wk, minlength=self.n_classes_)
            h_known = _entropy_rows(known_counts)[0]

            if self.is_categorical_[f]:
                res = self._eval_categorical(f, xk, yk, wk, h_known, w_known)
            else:
                res = self._eval_numeric(xk, yk, wk, h_known, w_known, total_w)
            if res is None:
                continue
            info_known, branch_w, payload = res

            # gain hanya dari sampel yang nilainya diketahui, dikali proporsinya
            gain = (w_known / total_w) * info_known
            if gain <= _EPS:
                continue
            si = _split_info(list(branch_w) + [w_miss], total_w)
            if si <= _EPS:
                continue
            candidates.append((f, gain, gain / si, payload))

        if not candidates:
            return None

        # heuristik: gain ratio hanya untuk atribut dengan gain di atas rata-rata
        avg_gain = np.mean([c[1] for c in candidates])
        eligible = [c for c in candidates if c[1] >= avg_gain - _EPS]
        f, gain, _, payload = max(eligible, key=lambda c: c[2])
        if gain <= self.min_gain:
            return None
        kind = "cat" if self.is_categorical_[f] else "num"
        return f, kind, payload

    def _eval_numeric(self, xk, yk, wk, h_known, w_known, total_w):
        #urutkan nilai atribut
        order = np.argsort(xk, kind="mergesort")
        xs, ys, ws = xk[order], yk[order], wk[order]

        onehot = np.zeros((len(xs), self.n_classes_))
        onehot[np.arange(len(xs)), ys] = ws
        cum = np.cumsum(onehot, axis=0)

        left = cum[:-1]
        right = cum[-1] - left
        wl, wr = left.sum(axis=1), right.sum(axis=1)
        distinct = xs[:-1] < xs[1:]
        valid = distinct & (wl >= self.min_samples_leaf) & (wr >= self.min_samples_leaf)
        if not valid.any():
            return None

        #setiap batas antar nilai berbeda adalah kandidat partisi
        # (<= c dan > c); hitung gain (dan gain ratio) tiap kandidat
        cand = np.flatnonzero(valid)
        cond = (wl[cand] * _entropy_rows(left[cand])
                + wr[cand] * _entropy_rows(right[cand])) / w_known
        info = h_known - cond

        #pilih kandidat dengan gain (atau gain ratio) terbesar
        if self.threshold_criterion == "gain_ratio":
            w_miss = total_w - w_known
            parts = np.stack([wl[cand], wr[cand],
                              np.full(len(cand), w_miss)], axis=1) / total_w
            with np.errstate(divide="ignore", invalid="ignore"):
                si = -np.where(parts > 0, parts * np.log2(np.where(parts > 0, parts, 1)), 0).sum(1)
            gain = (w_known / total_w) * info
            score = np.where((info > _EPS) & (si > _EPS), gain / np.maximum(si, _EPS), -np.inf)
        else:
            score = info
        best = int(np.argmax(score))
        info_best = info[best]
        if info_best <= _EPS:
            return None

        i = cand[best]
        thr = (xs[i] + xs[i + 1]) / 2.0      # titik tengah dua nilai berurutan
        return info_best, (wl[i], wr[i]), (thr, (wl[i], wr[i]))

    def _eval_categorical(self, f, xk, yk, wk, h_known, w_known):
        n_cat = len(self.categories_[f])
        codes = xk.astype(int)
        counts = np.zeros((n_cat, self.n_classes_))
        np.add.at(counts, (codes, yk), wk)
        branch_w = counts.sum(axis=1)
        present = np.flatnonzero(branch_w > _EPS)
        # split harus menghasilkan minimal dua cabang yang cukup besar
        if (branch_w[present] >= self.min_samples_leaf).sum() < 2:
            return None
        cond = (branch_w[present] * _entropy_rows(counts[present])).sum() / w_known
        info = h_known - cond
        if info <= _EPS:
            return None
        return info, branch_w[present], (present, branch_w[present])

    # ------------------------------------------------------------------ #
    # Reduced Error Pruning
    # ------------------------------------------------------------------ #
    def _stratified_split(self, idx):
        """Bagi data jadi training (2/3) dan validation (1/3) per kelas."""
        rng = np.random.default_rng(self.random_state)
        train, val = [], []
        for c in range(self.n_classes_):
            members = idx[self._y[idx] == c]
            members = members[rng.permutation(len(members))]
            n_val = int(round(len(members) * self.validation_fraction))
            val.append(members[:n_val])
            train.append(members[n_val:])
        return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))

    def _collect_validation(self, node, X, y, idx, w):
        """Catat jumlah kelas data validasi yang sampai di setiap node."""
        node.val_dist += np.bincount(y[idx], weights=w, minlength=self.n_classes_)
        if node.is_leaf:
            return
        for k, mask, miss in self._branch_masks(node, X[idx, node.feature]):
            if mask.any():
                self._collect_validation(node.children[k], X, y, idx[mask], w[mask])
            if miss.any():
                self._collect_validation(node.children[k], X, y, idx[miss],
                                         w[miss] * node.branch_frac[k])

    def _reduced_error_prune(self, val_idx, val_w):
        def reset(n):
            n.val_dist = np.zeros(self.n_classes_)
            for c in n.children:
                reset(c)
        reset(self.root_)
        self._collect_validation(self.root_, self._X, self._y, val_idx, val_w)

        def leaf_err(n):
            # error validasi jika node dijadikan leaf dengan kelas mayoritas
            return n.val_dist.sum() - n.val_dist[int(np.argmax(n.dist))]

        # Do until further pruning is harmful:
        # 1. evaluasi dampak pruning setiap node pada validation set
        # 2. buang node yang paling memperbaiki akurasi validasi
        while True:
            best_node, best_gain = None, -np.inf

            def subtree_err(n):
                nonlocal best_node, best_gain
                if n.is_leaf:
                    return leaf_err(n)
                err = sum(subtree_err(c) for c in n.children)
                gain = err - leaf_err(n)
                if gain > best_gain + _EPS:
                    best_node, best_gain = n, gain
                return err

            subtree_err(self.root_)
            if best_node is None or best_gain < -_EPS:
                break
            best_node.is_leaf = True
            best_node.children = []
            best_node.feature = best_node.threshold = None
            best_node.branch_frac = best_node.child_map = None

    # ------------------------------------------------------------------ #
    # Prediksi
    # ------------------------------------------------------------------ #
    @staticmethod
    def _branch_masks(node, x):
        """Untuk setiap cabang k: (k, mask sampel yang masuk cabang k, mask
        sampel missing yang dibagi ke semua cabang)."""
        if node.child_map is None:                      # numerik
            miss = np.isnan(x)
            masks = [(~miss) & (x <= node.threshold), (~miss) & (x > node.threshold)]
        else:                                           # kategorikal
            child_of = np.array([node.child_map.get(int(v), -1) if not np.isnan(v) else -1
                                 for v in x], dtype=int)
            # kategori yang tidak ada di node ini diperlakukan seperti missing
            miss = child_of < 0
            masks = [child_of == k for k in range(len(node.children))]
        return [(k, masks[k], miss) for k in range(len(node.children))]

    def _route(self, node, X, idx, w, out):
        if node.is_leaf:
            out[idx] += w[:, None] * (node.dist / node.dist.sum())
            return
        for k, mask, miss in self._branch_masks(node, X[idx, node.feature]):
            child = node.children[k]
            if mask.any():
                self._route(child, X, idx[mask], w[mask], out)
            if miss.any():
                self._route(child, X, idx[miss], w[miss] * node.branch_frac[k], out)

    def predict_proba(self, X):
        M = self._to_matrix(X, fitting=False)
        out = np.zeros((M.shape[0], self.n_classes_))
        self._route(self.root_, M, np.arange(M.shape[0]), np.ones(M.shape[0]), out)
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ------------------------------------------------------------------ #
    # Info tree
    # ------------------------------------------------------------------ #
    def get_depth(self):
        def depth(n):
            return 0 if n.is_leaf else 1 + max(depth(c) for c in n.children)
        return depth(self.root_)

    def get_n_leaves(self):
        def leaves(n):
            return 1 if n.is_leaf else sum(leaves(c) for c in n.children)
        return leaves(self.root_)

    def export_text(self, max_depth=None, decimals=3):
        lines = []

        def fmt_dist(n):
            return "[" + ", ".join(f"{v:.1f}" for v in n.dist) + "]"

        def walk(n, prefix, d):
            if n.is_leaf:
                cls = self.classes_[int(np.argmax(n.dist))]
                lines.append(f"{prefix}-> kelas {cls} {fmt_dist(n)}")
                return
            if max_depth is not None and d >= max_depth:
                lines.append(f"{prefix}... (subtree) {fmt_dist(n)}")
                return
            name = self.feature_names_[n.feature]
            if n.child_map is None:
                conds = [f"{name} <= {n.threshold:.{decimals}f}",
                         f"{name} >  {n.threshold:.{decimals}f}"]
            else:
                inv = {k: c for c, k in n.child_map.items()}
                conds = [f"{name} = {self.categories_[n.feature][inv[k]]}"
                         for k in range(len(n.children))]
            for cond, child in zip(conds, n.children):
                lines.append(f"{prefix}|--- {cond}")
                walk(child, prefix + "|   ", d + 1)

        walk(self.root_, "", 0)
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Save / load
    # ------------------------------------------------------------------ #
    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            model = pickle.load(fh)
        if not isinstance(model, DecisionTreeC45):
            raise TypeError("File bukan model DecisionTreeC45.")
        return model


def _column_is_numeric(col):
    try:
        pd.to_numeric(pd.Series(col), errors="raise")
        return True
    except (ValueError, TypeError):
        return False