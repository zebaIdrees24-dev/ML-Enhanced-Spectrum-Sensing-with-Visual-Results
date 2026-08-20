from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh


def lag_matrix(iq: np.ndarray, smoothing: int) -> np.ndarray:
    _, samples = iq.shape
    if smoothing < 2 or samples <= smoothing:
        raise ValueError("Need smoothing >= 2 and more samples than smoothing")
    windows = [iq[:, offset : samples - smoothing + offset + 1] for offset in range(smoothing)]
    return np.concatenate(windows, axis=0)


def covariance(iq: np.ndarray, smoothing: int) -> np.ndarray:
    x = lag_matrix(iq, smoothing)
    return x @ x.conj().T / x.shape[1]


@dataclass
class DetectionResult:
    statistic: float
    elapsed_ms: float


def mme(iq: np.ndarray, smoothing: int = 4) -> DetectionResult:
    start = time.perf_counter()
    values = np.linalg.eigvalsh(covariance(iq, smoothing))
    statistic = float(values[-1] / max(values[0], 1e-12))
    return DetectionResult(statistic, (time.perf_counter() - start) * 1000)


def principal_component(iq: np.ndarray, smoothing: int = 4, components: int = 2) -> DetectionResult:
    start = time.perf_counter()
    x = lag_matrix(iq, smoothing)
    _, vectors = np.linalg.eigh(x @ x.conj().T / x.shape[1])
    basis = vectors[:, -components:]
    projected = basis.conj().T @ x
    statistic = float(np.sum(np.abs(projected) ** 2) / x.shape[1])
    return DetectionResult(statistic, (time.perf_counter() - start) * 1000)


def lanczos_pc(iq: np.ndarray, smoothing: int = 6, components: int = 2) -> DetectionResult:
    """Compute only dominant eigenvectors using ARPACK's restarted Lanczos solver."""
    start = time.perf_counter()
    x = lag_matrix(iq, smoothing)
    matrix = x @ x.conj().T / x.shape[1]
    dimension = matrix.shape[0]
    if components >= dimension:
        raise ValueError("components must be smaller than covariance dimension")
    _, basis = eigsh(matrix, k=components, which="LM")
    projected = basis.conj().T @ x
    statistic = float(np.sum(np.abs(projected) ** 2) / x.shape[1])
    return DetectionResult(statistic, (time.perf_counter() - start) * 1000)
