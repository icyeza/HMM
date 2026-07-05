# Modeling Human Activity States Using a Hidden Markov Model

Individual formative assignment: infer hidden human activity states (Standing, Walking,
Jumping, Still) from smartphone accelerometer + gyroscope signals, using a from-scratch,
log-space Gaussian Hidden Markov Model (Viterbi decoding + Baum-Welch training).

**Author:** Lorita Sesame Icyeza — iPhone 13 Pro, Sensor Logger app

## Repository structure

```
Lorita_Human_Activity_HMM.ipynb   Main notebook: data loading, feature extraction,
                                   HMM implementation, training, and evaluation.
data/
  Lorita/                          Training data (15 recordings/activity).
    Standing/  Walking/  Jumping/  Still/
      Accelerometer_N.csv          Raw accelerometer stream (time, seconds_elapsed, x, y, z).
      Gyroscope_N.csv              Raw gyroscope stream (same schema).
    Sample_Metadata.csv            Device/app metadata for the recording session.
  Lorita_Test/                     Unseen test data (5 recordings/activity), never used
                                   for training, internal validation, or scaler fitting.
    Standing/  Walking/  Jumping/  Still/
reports/
  figures/                         Auto-exported plots (raw signals, transition matrix,
                                   confusion matrix, emission parameters, decoded sequences,
                                   Baum-Welch convergence) — regenerated on every notebook run.
  tables/                          Auto-exported CSVs (recording manifest, transition matrix,
                                   emission means/stds, confusion matrix, per-activity metrics,
                                   Baum-Welch log-likelihood history) — same source-of-truth
                                   numbers used in the written report.
```

## Data

- **Sensors:** accelerometer + gyroscope (x, y, z), recorded with the Sensor Logger app.
- **Activities:** Standing, Walking, Jumping, Still — 20 recordings each (5–10s per recording):
  15 for training (14 to fit the HMM, 1 held out per activity as an internal sanity check)
  and 5 held out entirely as unseen test data.
- **Sampling rate:** never trusted from the app's configured metadata. It's measured directly
  from each recording's own timestamps — most recordings run at ~59.44Hz, but a subset were
  genuinely captured at ~79.24Hz, and the notebook detects and handles this explicitly
  (see Section 2 of the notebook).

## Method summary

- Accelerometer + gyroscope streams are merged per recording via nearest-timestamp matching
  into a single 6-axis observation stream (not two parallel sequences).
- 2-second windows, 50% overlap, sized from the measured sampling rate.
- 46 features per window: time-domain (mean, std, RMS, signal magnitude area, 3D magnitude,
  cross-axis correlation) and frequency-domain (dominant frequency, spectral energy, spectral
  entropy via FFT), across all 6 channels. Z-score normalized, scaler fit on training data only.
- `GaussianHMM`: diagonal-covariance Gaussian emissions, log-space Viterbi decoding and
  Baum-Welch training (`scipy.special.logsumexp`), with a genuine log-likelihood convergence
  check (not a fixed iteration cap).

## Results

Evaluated on the held-out unseen test set (131 feature windows across 20 recordings):

| State (Activity) | Number of Samples | Sensitivity | Specificity | Overall Accuracy |
|---|---|---|---|---|
| Standing | 32 | 0.9688 | 1.0000 | 0.9924 |
| Walking | 33 | 1.0000 | 1.0000 | 0.9924 |
| Jumping | 31 | 1.0000 | 1.0000 | 0.9924 |
| Still | 35 | 1.0000 | 0.9896 | 0.9924 |

**Overall accuracy: 99.24%** (130/131 windows correct). The only error is one Standing window
misclassified as Still — the two hardest activities to tell apart, since both are low-motion
states differing mainly in whether the phone is held or resting on a surface.

## Running the notebook

Open `Lorita_Human_Activity_HMM.ipynb` in Jupyter or VS Code and run all cells top to bottom.
Requires: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`. Figures and
tables are regenerated into `reports/figures/` and `reports/tables/` on every run.

If `data/Lorita_Test/` is missing or incomplete for an activity, the unseen-evaluation section
prints setup instructions and skips gracefully rather than raising an error — the rest of the
notebook still runs end to end.
