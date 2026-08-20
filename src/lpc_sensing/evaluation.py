from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .detectors import DetectionResult
from .signals import generate_iq


def calibrate_threshold(detector: Callable[..., DetectionResult], pfa: float, trials: int, samples: int, seed: int, **kwargs) -> float:
    statistics = [detector(generate_iq(samples, -20, present=False, seed=seed + i), **kwargs).statistic for i in range(trials)]
    return float(np.quantile(statistics, 1 - pfa))


def snr_sweep(detectors: dict[str, tuple[Callable, dict]], snrs: list[float], samples: int = 4000, trials: int = 100, pfa: float = 0.1, seed: int = 42) -> pd.DataFrame:
    records = []
    for name, (detector, kwargs) in detectors.items():
        threshold = calibrate_threshold(detector, pfa, trials, samples, seed, **kwargs)
        for snr in snrs:
            results = [detector(generate_iq(samples, snr, present=True, seed=seed + 10_000 + i), **kwargs) for i in range(trials)]
            records.append({"detector": name, "snr_db": snr, "pd": np.mean([r.statistic > threshold for r in results]), "target_pfa": pfa, "threshold": threshold, "mean_latency_ms": np.mean([r.elapsed_ms for r in results])})
    return pd.DataFrame(records)

