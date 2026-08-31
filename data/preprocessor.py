"""
Preprocessing pipeline: normalization, train/val/test splitting.
Handles the ORNL (TR) and NASA (healthy) data consistently.
"""

import numpy as np
import os
import pickle
from typing import Tuple, Dict, List
from sklearn.model_selection import train_test_split


class Normalizer:
    """Per-feature min-max normalization. Fit on training data only."""

    def __init__(self):
        self.min_ = None
        self.max_ = None
        self.fitted = False

    def fit(self, X: np.ndarray) -> "Normalizer":
        """X: (N, T, F)"""
        flat = X.reshape(-1, X.shape[-1])
        self.min_ = flat.min(axis=0)
        self.max_ = flat.max(axis=0)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Normalizer not fitted"
        range_ = self.max_ - self.min_
        range_[range_ == 0] = 1.0   # avoid div-by-zero
        return (X - self.min_) / range_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"min": self.min_, "max": self.max_}, f)

    def load(self, path: str) -> "Normalizer":
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.min_ = d["min"]
        self.max_ = d["max"]
        self.fitted = True
        return self


def split_ornl_stratified(
    sequences: List[np.ndarray],
    labels: List[np.ndarray],
    paths: List[str],
    n_test_tr: int = 3,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List, List, List, List, List, List]:
    """
    Stratified split preserving TR file balance.
    - Test set: n_test_tr TR files + equal normal files (held out entirely)
    - Remaining: train/val split
    Returns: train_seq, train_lbl, val_seq, val_lbl, test_seq, test_lbl
    """
    rng = np.random.RandomState(seed)

    # Separate TR and normal files by max TC1
    tr_idx = [i for i, l in enumerate(labels) if l.max() > 0]
    norm_idx = [i for i, l in enumerate(labels) if l.max() == 0]

    rng.shuffle(tr_idx)
    rng.shuffle(norm_idx)

    # Hold out test set
    test_tr_idx = tr_idx[:n_test_tr]
    test_norm_idx = norm_idx[:n_test_tr]    # equal balance
    test_idx = test_tr_idx + test_norm_idx

    remaining_tr = tr_idx[n_test_tr:]
    remaining_norm = norm_idx[n_test_tr:]
    remaining_idx = remaining_tr + remaining_norm

    # Train / val split on remaining
    val_n = max(1, int(len(remaining_idx) * val_split))
    rng.shuffle(remaining_idx)
    val_idx = remaining_idx[:val_n]
    train_idx = remaining_idx[val_n:]

    def gather(idx_list):
        return ([sequences[i] for i in idx_list],
                [labels[i] for i in idx_list])

    tr_seq, tr_lbl = gather(train_idx)
    va_seq, va_lbl = gather(val_idx)
    te_seq, te_lbl = gather(test_idx)

    print(f"[Split] Train={len(tr_seq)} Val={len(va_seq)} Test={len(te_seq)}")
    print(f"  Train TR files: {sum(1 for l in tr_lbl if l.max()>0)}")
    print(f"  Val   TR files: {sum(1 for l in va_lbl if l.max()>0)}")
    print(f"  Test  TR files: {sum(1 for l in te_lbl if l.max()>0)}")

    return tr_seq, tr_lbl, va_seq, va_lbl, te_seq, te_lbl


def build_dataset(
    ornl_windows: np.ndarray,
    ornl_labels: np.ndarray,
    nasa_windows: np.ndarray,
    val_split: float = 0.2,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Combine ORNL and NASA windows into train/val sets for the PINN.
    NASA windows get label=0 (healthy).
    Returns dict with keys: X_train, y_train, X_val, y_val
    """
    rng = np.random.RandomState(seed)

    # Combine
    X_all = np.concatenate([ornl_windows, nasa_windows], axis=0)
    y_all = np.concatenate([
        ornl_labels,
        np.zeros(len(nasa_windows), dtype=np.float32)
    ], axis=0)

    # Align feature dimensions if different
    f_ornl = ornl_windows.shape[-1]
    f_nasa = nasa_windows.shape[-1]
    if f_ornl != f_nasa:
        min_f = min(f_ornl, f_nasa)
        X_all = np.concatenate([
            ornl_windows[:, :, :min_f],
            nasa_windows[:, :, :min_f]
        ], axis=0)

    # Shuffle
    idx = rng.permutation(len(X_all))
    X_all, y_all = X_all[idx], y_all[idx]

    # Split
    n_val = int(len(X_all) * val_split)
    X_train, y_train = X_all[n_val:], y_all[n_val:]
    X_val, y_val = X_all[:n_val], y_all[:n_val]

    print(f"[Dataset] Train={X_train.shape}  Val={X_val.shape}")
    print(f"  TR ratio — train: {y_train.mean():.3f}  val: {y_val.mean():.3f}")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
    }
