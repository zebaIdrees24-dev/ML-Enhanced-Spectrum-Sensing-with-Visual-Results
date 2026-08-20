from __future__ import annotations

import argparse
from pathlib import Path

from .detectors import lanczos_pc, mme, principal_component
from .evaluation import snr_sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/snr_sweep.csv")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args()
    detectors = {"MME": (mme, {"smoothing": 4}), "PC": (principal_component, {"smoothing": 4, "components": 2}), "LPC": (lanczos_pc, {"smoothing": 6, "components": 2})}
    results = snr_sweep(detectors, [-25, -20, -15, -12, -10, -5], samples=args.samples, trials=args.trials)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True); results.to_csv(output, index=False)
    print(results.to_string(index=False))

