from __future__ import annotations

import numpy as np


def complex_awgn(samples: int, antennas: int, rng: np.random.Generator) -> np.ndarray:
    return (rng.normal(size=(antennas, samples)) + 1j * rng.normal(size=(antennas, samples))) / np.sqrt(2)


def correlated_primary(samples: int, antennas: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic oversampled narrow-band primary-user signal."""
    innovations = complex_awgn(samples, 1, rng)[0]
    base = np.empty(samples, dtype=complex)
    base[0] = innovations[0]
    for index in range(1, samples):
        base[index] = 0.96 * base[index - 1] + np.sqrt(1 - 0.96**2) * innovations[index]
    fading = (rng.normal(size=antennas) + 1j * rng.normal(size=antennas)) / np.sqrt(2)
    return fading[:, None] * base[None, :]


def generate_iq(samples: int, snr_db: float, antennas: int = 1, present: bool = True, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = complex_awgn(samples, antennas, rng)
    if not present:
        return noise
    signal = correlated_primary(samples, antennas, rng)
    signal_power = np.mean(np.abs(signal) ** 2)
    scale = np.sqrt(10 ** (snr_db / 10) / max(signal_power, 1e-12))
    return noise + scale * signal


def load_iq(path: str) -> np.ndarray:
    values = np.load(path)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or not np.iscomplexobj(values):
        raise ValueError("IQ file must be a complex NumPy array shaped [antennas, samples]")
    return values

