# Reproducible Results

These results are generated from synthetic complex-IQ data using the repository code.

## Classical detectors

At target Pfa = 0.10:

- Lanczos-PC Pd at -15 dB: 0.97
- Conventional PC Pd at -15 dB: 0.93
- MME Pd at -15 dB: 0.85

## Optional Random Forest extension

- Accuracy: 0.6733
- Precision: 0.7167
- Recall: 0.5733
- F1: 0.6370
- ROC-AUC: 0.7152

The ML results use a balanced synthetic dataset with signal-present SNR sampled uniformly from -25 to -5 dB.
