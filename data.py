"""Shared data setup so run_experiment.py and demo.py use the exact same split."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEED = 42
SIGMA = 0.20


def add_noise(X, seed=SEED):
    """Fresh generator each call, so the same input always gets the same noise."""
    rng = np.random.default_rng(seed)
    return np.clip(X + rng.normal(0.0, SIGMA, X.shape), 0.0, 1.0)


def _sort(Xs, ys, idx):
    order = np.argsort(idx)
    return Xs[order], ys[order], idx[order]


def get_splits():
    """Stratified 60/20/20 split. Case ID = original row index. Sorted by case ID."""
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target
    ids = np.arange(len(y))
    X_tmp, X_te, y_tmp, y_te, id_tmp, id_te = train_test_split(
        X, y, ids, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va, id_tr, id_va = train_test_split(
        X_tmp, y_tmp, id_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return {"train": _sort(X_tr, y_tr, id_tr),
            "val": _sort(X_va, y_va, id_va),
            "test": _sort(X_te, y_te, id_te)}
