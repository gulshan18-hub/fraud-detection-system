"""
Minimal SMOTE (Synthetic Minority Over-sampling Technique) implementation
using only scikit-learn + numpy.

This exists purely as a fallback for environments where the real
`imbalanced-learn` package isn't installed (e.g. this offline sandbox).
train.py always tries `from imblearn.over_sampling import SMOTE` first and
only falls back to this class if that import fails — so anyone running
this project with `pip install -r requirements.txt` on a machine with
internet access transparently gets the real, more feature-complete
implementation instead.

The public interface — fit_resample(X, y) -> (X_resampled, y_resampled) —
matches imblearn's so calling code doesn't need to know which is in use.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


class SimpleSMOTE:
    def __init__(self, k_neighbors: int = 5, random_state: int | None = None):
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)

        classes, counts = np.unique(y, return_counts=True)
        if len(classes) != 2:
            raise ValueError("SimpleSMOTE only supports binary classification.")

        minority_class = classes[np.argmin(counts)]
        n_to_generate = int(counts.max() - counts.min())
        X_min = X[y == minority_class]

        k = min(self.k_neighbors, len(X_min) - 1)
        if n_to_generate <= 0 or k < 1:
            return X.copy(), y.copy()

        neighbors = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
        _, neighbor_idx = neighbors.kneighbors(X_min)

        synthetic = np.empty((n_to_generate, X.shape[1]), dtype=float)
        base_indices = rng.integers(0, len(X_min), size=n_to_generate)
        for row, base_idx in enumerate(base_indices):
            candidates = neighbor_idx[base_idx][1:]  # drop self (nearest neighbor of itself)
            neighbor_pick = candidates[rng.integers(0, len(candidates))]
            gap = rng.random()
            synthetic[row] = X_min[base_idx] + gap * (X_min[neighbor_pick] - X_min[base_idx])

        X_resampled = np.vstack([X, synthetic])
        y_resampled = np.concatenate([y, np.full(n_to_generate, minority_class, dtype=y.dtype)])
        return X_resampled, y_resampled
