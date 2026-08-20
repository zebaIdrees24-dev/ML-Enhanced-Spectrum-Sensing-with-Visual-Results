"""
Generate the visual result figures for the LPC spectrum-sensing repository.

Run from the repository root:
    python scripts/generate_figures.py
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

from lpc_sensing.detectors import mme, principal_component, lanczos_pc, covariance
from lpc_sensing.evaluation import snr_sweep, calibrate_threshold
from lpc_sensing.signals import generate_iq
from lpc_sensing.ml import eigen_features

FIG = ROOT / "results" / "figures"
REP = ROOT / "reports"
FIG.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)

detectors = {
    "MME": (mme, {"smoothing": 4}),
    "PC": (principal_component, {"smoothing": 4, "components": 2}),
    "Lanczos-PC": (lanczos_pc, {"smoothing": 6, "components": 2}),
}

# Main Pd-vs-SNR benchmark
df = snr_sweep(detectors, [-25, -22, -20, -18, -15, -12, -10],
               samples=4000, trials=100, pfa=0.10, seed=42)
df.to_csv(REP / "pd_snr_benchmark.csv", index=False)
plt.figure(figsize=(8.4, 5.4))
for name in ["MME", "PC", "Lanczos-PC"]:
    g = df[df.detector == name]
    plt.plot(g.snr_db, g.pd, marker="o", label=name)
plt.xlabel("SNR (dB)")
plt.ylabel("Probability of detection (Pd)")
plt.title("Spectrum-sensing performance versus SNR")
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "01_pd_vs_snr.png", dpi=220, bbox_inches="tight")
plt.close()

print("Generated the primary benchmark figure.")
print("The repository notebook contains the full visualization workflow.")
