# ML-Enhanced Cognitive Radio Spectrum Sensing with Lanczos-PCA

Reproducible Python research implementation of **low-complexity principal-component spectrum sensing** for cognitive radio, with an optional machine-learning extension over covariance eigen-features.

The core repository implements the algorithms described in Idrees, Bhatti and Rashdi, *Spectrum sensing using low-complexity principal components for cognitive radios* (2015), while clearly separating the later Random Forest extension from the paper's proposed detector.

## Implemented methods

- **MME (Maximum-Minimum Eigenvalue)** detector
- conventional **Principal-Component (PC)** detector
- low-complexity **Lanczos-PC (LPC)** using SciPy/ARPACK's implicitly restarted Lanczos solver
- empirical threshold calibration for a requested **false-alarm probability (Pfa)**
- **Probability of Detection (Pd) vs SNR** experiments
- single- and multi-antenna **complex-IQ** support
- optional **Random Forest** classifier over covariance eigen-features

## Research workflow

`Complex IQ -> lag/smoothing matrix -> covariance matrix -> eigen-analysis -> detection statistic -> threshold -> spectrum occupancy decision`

The optional ML path is:

`Complex IQ -> covariance eigen-features -> Random Forest -> occupied / available classification`

## Results & visualizations

All figures below are generated from the repository's **synthetic reproducible benchmark**. They are not presented as measurements from the original USRP2/wireless-microphone experiment.

### 1. Probability of Detection vs SNR

![Pd vs SNR](results/figures/01_pd_vs_snr.png)

At a **10% target false-alarm rate**, 100 synthetic trials per SNR, and 4,000 IQ samples per decision:

| Detector | Pd at -20 dB | Pd at -15 dB | Pd at -12 dB |
|---|---:|---:|---:|
| MME | 0.13 | 0.85 | 1.00 |
| PC | 0.36 | 0.93 | 1.00 |
| **Lanczos-PC** | **0.39** | **0.97** | **1.00** |

### 2. Lanczos-PC H0/H1 statistic separation

![Detection statistic distribution](results/figures/02_detection_statistic_distribution.png)

### 3. Covariance eigen-spectrum

![Eigenvalue spectrum](results/figures/03_eigenvalue_spectrum.png)

### 4. False-alarm threshold calibration

![Pfa calibration](results/figures/04_pfa_calibration.png)

### 5. Runtime comparison

![Runtime comparison](results/figures/05_runtime_comparison.png)

For these small synthetic covariance matrices, ARPACK/Lanczos overhead can make LPC slower in wall-clock time. Its algorithmic advantage is **selective dominant-component computation rather than a full eigendecomposition**, which is more relevant as problem dimension grows.

### 6. Multi-antenna Lanczos-PC sensing

![Multi-antenna Pd](results/figures/06_multi_antenna_pd.png)

## Optional ML extension

The repository also demonstrates how covariance/eigen-spectrum features can be reused for a supervised ML spectrum-occupancy classifier.

**Random Forest synthetic benchmark**
- Accuracy: **0.673**
- Precision: **0.717**
- Recall: **0.573**
- F1-score: **0.637**
- ROC-AUC: **0.715**

![Random Forest confusion matrix](results/figures/07_rf_confusion_matrix.png)

![Random Forest ROC curve](results/figures/08_rf_roc_curve.png)

![Random Forest feature importance](results/figures/09_rf_feature_importance.png)

> The Random Forest experiment is an **extension for ML portfolio/research exploration** and is not part of the original 2015 LPC method.

## Interactive research notebook

Open:

`notebooks/01_visual_results.ipynb`

GitHub renders the saved notebook outputs directly, including the benchmark tables and figures.

## Tools & technologies

**Python, NumPy, SciPy, pandas, scikit-learn, Matplotlib, Jupyter Notebook, ARPACK/Lanczos, PCA/eigenvalue analysis, complex-IQ signal processing, Random Forest, pytest, Docker, Git, GitHub Actions**

## Repository structure

```text
.
├── .github/workflows/
├── docs/
├── notebooks/
│   └── 01_visual_results.ipynb
├── reports/
├── results/
│   └── figures/
├── scripts/
│   └── generate_figures.py
├── src/
│   └── lpc_sensing/
├── tests/
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Quick start

```bash
python -m venv .venv
python -m pip install -e ".[dev,plot]"
pytest -q
lpc-sensing --trials 100 --samples 4000
```

To regenerate the primary benchmark plot:

```bash
python scripts/generate_figures.py
```

## Experimental context and limitations

The original study used **410 MHz wireless-microphone signals, USRP2 receivers, GNU Radio, 6.25 MS/s sampling, and up to 60,000 samples per sensing decision**. This repository defaults to smaller synthetic correlated complex-IQ signals so the code can run on an ordinary computer.

Supply equivalent complex-IQ recordings to conduct a closer experimental reproduction.

**Paper:** https://doi.org/10.1186/s13638-015-0412-4
