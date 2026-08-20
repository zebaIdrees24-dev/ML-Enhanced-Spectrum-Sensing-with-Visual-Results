"""Optional ML extension; not part of the 2015 paper's proposed LPC detector."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .detectors import covariance


def eigen_features(iq: np.ndarray, smoothing: int = 6) -> np.ndarray:
    values = np.maximum(np.linalg.eigvalsh(covariance(iq, smoothing)), 1e-12)
    normalized = values / values.sum()
    return np.r_[normalized, values[-1] / values[0], -np.sum(normalized * np.log(normalized))]


def train_rf(iq_examples: list[np.ndarray], labels: list[int], smoothing: int = 6) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(np.vstack([eigen_features(x, smoothing) for x in iq_examples]), labels)
    return model

