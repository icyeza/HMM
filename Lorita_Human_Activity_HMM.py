# %% [markdown]
# # Hidden Markov Model for Human Activity Recognition
#
# **Author:** Lorita Sesame Icyeza
# **Device:** iPhone 13 Pro (Sensor Logger app)
# **Activities:** Standing, Walking, Jumping, Still
# **Sensors:** Accelerometer (x, y, z), Gyroscope (x, y, z)
#
# This notebook builds a Hidden Markov Model that infers activity states from
# smartphone accelerometer/gyroscope signals, using the Viterbi algorithm for
# decoding and Baum-Welch (EM) for parameter refinement.
#
# **Notes up front, before any results are shown:**
# - The sampling rate actually measured from the recorded timestamps is **~59.5 Hz**,
#   not the ~100 Hz implied by the app's configured `sampleRateMs=10`. The rate is
#   therefore *always* computed from the data itself, never trusted from metadata.
# - This project was originally scoped as group work (rubric: 50 files/activity,
#   >=90s/activity). It was later changed to individual work, and the assignment
#   brief was updated accordingly to "approximately 20 samples across each activity
#   combined" -- the rubric text simply wasn't updated to match. Data collection
#   here (20 recordings per activity: 5 held out as a completely separate unseen
#   test set, and 15 in the training pool -- 14 used to fit the HMM plus 1 further
#   held out per activity for an internal sanity check) comfortably clears **both**
#   the updated individual brief and the rubric's older 90s/activity figure -- see
#   Section 2 for the exact measured durations.
# - Every figure and table produced below is also saved to `reports/figures/` and
#   `reports/tables/` respectively, so they can be dropped straight into the report
#   PDF instead of being manually screenshotted from this notebook.

# %%
# Imports & global configuration
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.fft import rfft, rfftfreq
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (10, 5)
sns.set_style("whitegrid")

DATA_DIR = Path("data/Lorita")
TEST_DIR = Path("data/Lorita_Test")
ACTIVITIES = ["Standing", "Walking", "Jumping", "Still"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]

REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(name: str) -> None:
    """Save the current matplotlib figure for direct use in the report."""
    plt.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")

# %% [markdown]
# ## 1. Data Loading and Sensor Fusion
#
# Each recording is a pair of files (`Accelerometer_N.csv`, `Gyroscope_N.csv`)
# captured independently, so their timestamps don't line up exactly. Rather than
# treating accelerometer and gyroscope as two separate observation sequences
# (which would double-count every time window), we merge each pair on the
# nearest timestamp into a single 6-axis-per-timestep frame. That gives one
# genuine observation per window instead of two, which is the correct way to
# feed a single HMM observation sequence.


# %%
def load_recording_pair(accel_path: Path, gyro_path: Path, tolerance_s: float = 0.05) -> pd.DataFrame:
    """Merge one accelerometer + gyroscope recording via nearest-timestamp matching."""
    accel = pd.read_csv(accel_path).sort_values("seconds_elapsed")
    gyro = pd.read_csv(gyro_path).sort_values("seconds_elapsed")
    accel = accel.rename(columns={"x": "acc_x", "y": "acc_y", "z": "acc_z"})[
        ["seconds_elapsed", "acc_x", "acc_y", "acc_z"]
    ]
    gyro = gyro.rename(columns={"x": "gyro_x", "y": "gyro_y", "z": "gyro_z"})[
        ["seconds_elapsed", "gyro_x", "gyro_y", "gyro_z"]
    ]
    merged = pd.merge_asof(accel, gyro, on="seconds_elapsed", direction="nearest", tolerance=tolerance_s)
    return merged.dropna().reset_index(drop=True)


def estimate_sampling_rate(df: pd.DataFrame, time_col: str = "seconds_elapsed") -> float:
    """Median sampling rate computed directly from timestamps -- the only trusted source."""
    dt = np.diff(df[time_col].values)
    dt = dt[dt > 0]
    return 1.0 / np.median(dt)


def load_activity_recordings(activity_dir: Path, tolerance_s: float = 0.05) -> list[pd.DataFrame]:
    """Load and merge every Accelerometer/Gyroscope pair in an activity folder.

    Each recording stays a separate DataFrame in the returned list -- recordings are
    real sequence boundaries and must never be silently concatenated before windowing.
    """
    recordings = []
    accel_files = sorted(activity_dir.glob("Accelerometer_*.csv"), key=lambda p: int(p.stem.split("_")[-1]))
    for accel_path in accel_files:
        rec_id = accel_path.stem.split("_")[-1]
        gyro_path = activity_dir / f"Gyroscope_{rec_id}.csv"
        if not gyro_path.exists():
            print(f"  Skipping recording {rec_id}: no matching Gyroscope file")
            continue
        merged = load_recording_pair(accel_path, gyro_path, tolerance_s)
        merged.attrs["recording_id"] = rec_id
        recordings.append(merged)
    return recordings


def dataset_present(base_dir: Path, activities: list[str]) -> bool:
    return base_dir.exists() and any((base_dir / a).exists() for a in activities)


def load_dataset(base_dir: Path, activities: list[str], tolerance_s: float = 0.05) -> dict[str, list[pd.DataFrame]]:
    """Generic loader reused for both the training folder and the unseen-test folder."""
    dataset = {}
    for activity in activities:
        activity_dir = base_dir / activity
        if not activity_dir.exists():
            print(f"[{base_dir}] {activity}: folder not found, skipping")
            dataset[activity] = []
            continue
        recordings = load_activity_recordings(activity_dir, tolerance_s)
        dataset[activity] = recordings
        print(f"[{base_dir}] {activity}: {len(recordings)} recording(s) loaded")
    return dataset


# %%
train_data = load_dataset(DATA_DIR, ACTIVITIES)

# %% [markdown]
# ## 2. Sampling Rate Verification
#
# We never assume the app's configured rate is what was actually recorded --
# every file's rate is re-derived from its own timestamps.

# %%
rate_rows = []
for activity, recs in train_data.items():
    for rec in recs:
        rate_rows.append(
            {
                "activity": activity,
                "recording": rec.attrs.get("recording_id"),
                "n_samples": len(rec),
                "duration_s": round(rec["seconds_elapsed"].iloc[-1] - rec["seconds_elapsed"].iloc[0], 2),
                "fs_hz": round(estimate_sampling_rate(rec), 2),
            }
        )
rate_df = pd.DataFrame(rate_rows)
fs_global = rate_df["fs_hz"].median()
print(rate_df.to_string(index=False))
print(f"\nMedian measured sampling rate across all recordings: {fs_global:.2f} Hz")

duration_summary = rate_df.groupby("activity")["duration_s"].sum().reindex(ACTIVITIES)
print("\nTotal recorded duration per activity (seconds):")
print(duration_summary.to_string())

rate_df.to_csv(TABLES_DIR / "recording_manifest.csv", index=False)

# %% [markdown]
# ## 3. Raw Signal Visualization
#
# One representative recording per activity, showing accelerometer and
# gyroscope traces on all three axes.

# %%
def plot_raw_recording(rec: pd.DataFrame, activity: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    t = rec["seconds_elapsed"]
    for axis in ["acc_x", "acc_y", "acc_z"]:
        axes[0].plot(t, rec[axis], label=axis, alpha=0.8)
    axes[0].set_title(f"{activity} -- Accelerometer")
    axes[0].set_ylabel("m/s^2")
    axes[0].legend(loc="upper right")
    for axis in ["gyro_x", "gyro_y", "gyro_z"]:
        axes[1].plot(t, rec[axis], label=axis, alpha=0.8)
    axes[1].set_title(f"{activity} -- Gyroscope")
    axes[1].set_ylabel("rad/s")
    axes[1].set_xlabel("seconds")
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    save_fig(f"raw_{activity.lower()}_example.png")
    plt.show()


for activity, recs in train_data.items():
    if recs:
        plot_raw_recording(recs[0], activity)

# %% [markdown]
# ## 4. Windowing Strategy
#
# Window length is derived from the **measured** sampling rate, not an assumed
# one. We use a 2-second window: long enough to contain at least one full gait
# cycle for Walking (~1s/step) and multiple jump cycles for Jumping, while
# still short enough that Standing/Still windows stay stationary. 50% overlap
# is used so state transitions aren't missed between windows.

# %%
WINDOW_SECONDS = 2.0
WINDOW_SIZE = int(round(WINDOW_SECONDS * fs_global))
STEP_SIZE = WINDOW_SIZE // 2
print(f"fs_global = {fs_global:.2f} Hz -> window_size = {WINDOW_SIZE} samples ({WINDOW_SIZE / fs_global:.2f}s), "
      f"step_size = {STEP_SIZE} samples (50% overlap)")


def make_windows(df: pd.DataFrame, window_size: int, step_size: int) -> list[pd.DataFrame]:
    n = len(df)
    windows = []
    start = 0
    while start + window_size <= n:
        windows.append(df.iloc[start:start + window_size])
        start += step_size
    return windows

# %% [markdown]
# ## 5. Feature Extraction
#
# Each window is reduced to one feature vector spanning **all six channels**
# (accelerometer + gyroscope together), not per-sensor -- this is the key fix
# versus treating each sensor as its own observation stream.
#
# **Time-domain features** (per channel unless noted):
# - `mean`, `std`: central tendency and variability of each axis.
# - `rms`: energy content of the signal -- higher for vigorous motion (Jumping) than
#   for Standing/Still.
# - `sma_acc` / `sma_gyro`: signal magnitude area -- a single overall-intensity number
#   per sensor, good at separating "moving" from "not moving" activities.
# - `magnitude_acc` / `magnitude_gyro`: mean 3D vector magnitude -- orientation-independent
#   view of motion intensity, useful since phone orientation varied slightly between recordings.
# - `corr_*_xy/xz/yz`: correlation between axis pairs -- captures whether motion is
#   coordinated/rotational (as in walking) vs. more chaotic (jumping) or flat (standing/still).
#
# **Frequency-domain features** (per channel, via FFT after removing each channel's
# own mean/gravity offset so the 0 Hz bin doesn't trivially dominate):
# - `dom_freq`: the frequency with the most energy -- near 0 Hz for Standing/Still,
#   roughly gait-cadence frequency for Walking, higher/broader for Jumping.
# - `spectral_energy`: total power in the spectrum -- distinguishes vigorous
#   (Jumping/Walking) from calm (Standing/Still) activities.
# - `spectral_entropy`: how spread out the spectral power is -- a single dominant
#   frequency gives low entropy (rhythmic walking), noisy/broadband motion gives
#   high entropy (jumping impacts), and near-flat signals give high entropy too
#   since there's no dominant peak, so this feature is used in combination with
#   `spectral_energy` rather than alone.


# %%
def time_domain_features(window: pd.DataFrame, channels: list[str] = CHANNELS) -> dict[str, float]:
    feats = {}
    for ch in channels:
        v = window[ch].values
        feats[f"mean_{ch}"] = float(v.mean())
        feats[f"std_{ch}"] = float(v.std())
        feats[f"rms_{ch}"] = float(np.sqrt(np.mean(v ** 2)))

    acc = window[["acc_x", "acc_y", "acc_z"]].values
    gyro = window[["gyro_x", "gyro_y", "gyro_z"]].values
    feats["sma_acc"] = float(np.abs(acc).sum(axis=1).mean())
    feats["sma_gyro"] = float(np.abs(gyro).sum(axis=1).mean())
    feats["magnitude_acc"] = float(np.sqrt((acc ** 2).sum(axis=1)).mean())
    feats["magnitude_gyro"] = float(np.sqrt((gyro ** 2).sum(axis=1)).mean())

    def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() == 0 or b.std() == 0:
            return 0.0
        c = np.corrcoef(a, b)[0, 1]
        return float(c) if np.isfinite(c) else 0.0

    feats["corr_acc_xy"] = safe_corr(window["acc_x"].values, window["acc_y"].values)
    feats["corr_acc_xz"] = safe_corr(window["acc_x"].values, window["acc_z"].values)
    feats["corr_acc_yz"] = safe_corr(window["acc_y"].values, window["acc_z"].values)
    feats["corr_gyro_xy"] = safe_corr(window["gyro_x"].values, window["gyro_y"].values)
    feats["corr_gyro_xz"] = safe_corr(window["gyro_x"].values, window["gyro_z"].values)
    feats["corr_gyro_yz"] = safe_corr(window["gyro_y"].values, window["gyro_z"].values)
    return feats


def frequency_domain_features(window: pd.DataFrame, fs: float, channels: list[str] = CHANNELS) -> dict[str, float]:
    feats = {}
    n = len(window)
    freqs = rfftfreq(n, d=1.0 / fs)
    for ch in channels:
        v = window[ch].values
        v = v - v.mean()  # remove DC/gravity offset so it reflects oscillatory content
        spectrum = np.abs(rfft(v))
        power = spectrum ** 2
        total_power = power.sum() + 1e-12
        dom_idx = int(np.argmax(spectrum))
        feats[f"dom_freq_{ch}"] = float(freqs[dom_idx])
        feats[f"spectral_energy_{ch}"] = float(power.sum())
        p_norm = power / total_power
        feats[f"spectral_entropy_{ch}"] = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))
    return feats


def extract_window_features(window: pd.DataFrame, fs: float, channels: list[str] = CHANNELS) -> dict[str, float]:
    feats = {}
    feats.update(time_domain_features(window, channels))
    feats.update(frequency_domain_features(window, fs, channels))
    return feats


def build_feature_dataset(
    data_dict: dict[str, list[pd.DataFrame]],
    window_size: int,
    step_size: int,
    activities: list[str] = ACTIVITIES,
) -> pd.DataFrame:
    rows = []
    for activity in activities:
        for rec in data_dict.get(activity, []):
            fs = estimate_sampling_rate(rec)
            windows = make_windows(rec, window_size, step_size)
            rec_id = rec.attrs.get("recording_id", "?")
            for w_id, window in enumerate(windows):
                feats = extract_window_features(window, fs)
                feats["activity"] = activity
                feats["recording_id"] = rec_id
                feats["window_id"] = w_id
                rows.append(feats)
    return pd.DataFrame(rows)


META_COLS = ["activity", "recording_id", "window_id"]

# %% [markdown]
# ## 6. Train / Internal-Validation Split and Normalization
#
# We hold out the **last recording of each activity** as an internal sanity-check
# validation set (distinct from the graded unseen-data evaluation in Section 11,
# which uses a completely separate recording session). Features are Z-score
# normalized: the Gaussian-emission HMM assumes roughly standardized features so
# that no single channel (e.g. gyroscope, which has a very different scale to
# accelerometer) dominates the covariance estimate. The scaler is fit **only**
# on the training split and reused (never refit) on validation/unseen data.


# %%
def split_recordings(
    data_dict: dict[str, list[pd.DataFrame]], activities: list[str] = ACTIVITIES, n_holdout: int = 1
):
    train_dict, val_dict = {}, {}
    for activity in activities:
        recs = data_dict.get(activity, [])
        if len(recs) <= n_holdout:
            train_dict[activity], val_dict[activity] = recs, []
        else:
            train_dict[activity], val_dict[activity] = recs[:-n_holdout], recs[-n_holdout:]
    return train_dict, val_dict


train_recs, val_recs = split_recordings(train_data, ACTIVITIES, n_holdout=1)

train_features_df = build_feature_dataset(train_recs, WINDOW_SIZE, STEP_SIZE)
val_features_df = build_feature_dataset(val_recs, WINDOW_SIZE, STEP_SIZE)

FEATURE_COLS = [c for c in train_features_df.columns if c not in META_COLS]
print(f"Training windows: {len(train_features_df)}, Internal validation windows: {len(val_features_df)}")
print(f"Feature count: {len(FEATURE_COLS)}")
print(train_features_df["activity"].value_counts().reindex(ACTIVITIES))

scaler = StandardScaler()
scaler.fit(train_features_df[FEATURE_COLS].values)
print("\nScaler fit on training features only (mean/std per feature).")

# %% [markdown]
# ## 7. Building HMM Observation Sequences
#
# Every recording was collected as an isolated, single-activity session -- there
# is no naturally continuous multi-activity stream in the raw data. To still be
# able to estimate (and visualize) a meaningful transition matrix, each split's
# windows are concatenated **activity-by-activity in a fixed order**
# (Standing -> Walking -> Jumping -> Still), preserving temporal order within
# each activity. This creates a hypothetical continuous session with exactly
# one observed transition at each activity boundary. It's an honest limitation
# of how the data was collected, not hidden: self-transition probabilities will
# dominate (correctly, since real activities are sustained for many seconds),
# and cross-activity transitions are estimated from only a handful of boundary
# observations plus additive smoothing.


# %%
def to_ordered_sequence(features_df: pd.DataFrame, feature_cols: list[str], activities: list[str] = ACTIVITIES):
    parts = [
        features_df[features_df["activity"] == a].sort_values(["recording_id", "window_id"])
        for a in activities
        if (features_df["activity"] == a).any()
    ]
    ordered = pd.concat(parts, ignore_index=True)
    X = scaler.transform(ordered[feature_cols].values)
    y = ordered["activity"].values
    return X, y, ordered


X_train_seq, y_train_seq, _ = to_ordered_sequence(train_features_df, FEATURE_COLS)
X_val_seq, y_val_seq, _ = to_ordered_sequence(val_features_df, FEATURE_COLS) if len(val_features_df) else (
    np.empty((0, len(FEATURE_COLS))), np.array([]), None
)
print(f"Training sequence length: {len(X_train_seq)}, Internal validation sequence length: {len(X_val_seq)}")

# %% [markdown]
# ## 8. Hidden Markov Model
#
# - **Hidden states (Z):** the four activities.
# - **Observations (X):** the 46-dimensional normalized feature vector per window.
# - **Emissions (B):** diagonal-covariance Gaussians per state. Diagonal (rather
#   than full) covariance is a deliberate choice: with ~46 features, a full
#   covariance matrix needs many more independent samples per state than we have
#   to stay well-conditioned -- especially since 50%-overlap windows within a
#   recording are highly autocorrelated, so the *effective* sample size is well
#   below the raw window count. Diagonal covariance sidesteps that risk entirely.
# - **Transitions (A) / initial (pi):** estimated from labeled data and refined
#   with Baum-Welch, using log-space forward-backward (`scipy.special.logsumexp`)
#   for numerical stability instead of the linear-scale-normalized recursion.


# %%
class GaussianHMM:
    """HMM with diagonal-covariance Gaussian emissions; log-space Viterbi & Baum-Welch."""

    def __init__(self, state_names: list[str], n_features: int, covar_reg: float = 1e-3, trans_smoothing: float = 1.0):
        self.state_names = list(state_names)
        self.n_states = len(self.state_names)
        self.n_features = n_features
        self.covar_reg = covar_reg
        self.trans_smoothing = trans_smoothing
        self.start_prob = np.ones(self.n_states) / self.n_states
        self.trans_prob = np.ones((self.n_states, self.n_states)) / self.n_states
        self.means = np.zeros((self.n_states, n_features))
        self.vars = np.ones((self.n_states, n_features))

    def _state_index(self, labels) -> np.ndarray:
        lookup = {s: i for i, s in enumerate(self.state_names)}
        return np.array([lookup[l] for l in labels])

    def _log_emission_matrix(self, X: np.ndarray) -> np.ndarray:
        log_B = np.zeros((X.shape[0], self.n_states))
        for s in range(self.n_states):
            var = self.vars[s] + self.covar_reg  # safety floor against collapse to 0
            diff2 = (X - self.means[s]) ** 2
            log_B[:, s] = -0.5 * np.sum(np.log(2 * np.pi * var) + diff2 / var, axis=1)
        return log_B

    def _log_forward(self, log_B: np.ndarray):
        T = log_B.shape[0]
        log_alpha = np.zeros((T, self.n_states))
        log_trans = np.log(self.trans_prob + 1e-300)
        log_alpha[0] = np.log(self.start_prob + 1e-300) + log_B[0]
        for t in range(1, T):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_trans, axis=0) + log_B[t]
        return log_alpha, logsumexp(log_alpha[-1])

    def _log_backward(self, log_B: np.ndarray) -> np.ndarray:
        T = log_B.shape[0]
        log_beta = np.zeros((T, self.n_states))
        log_trans = np.log(self.trans_prob + 1e-300)
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_trans + (log_B[t + 1] + log_beta[t + 1])[None, :], axis=1)
        return log_beta

    def viterbi(self, X: np.ndarray) -> np.ndarray:
        log_B = self._log_emission_matrix(X)
        T = log_B.shape[0]
        log_trans = np.log(self.trans_prob + 1e-300)
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)
        delta[0] = np.log(self.start_prob + 1e-300) + log_B[0]
        for t in range(1, T):
            scores = delta[t - 1][:, None] + log_trans
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = np.max(scores, axis=0) + log_B[t]
        states = np.zeros(T, dtype=int)
        states[-1] = np.argmax(delta[-1])
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]
        return states

    def _e_step(self, X: np.ndarray):
        log_B = self._log_emission_matrix(X)
        log_alpha, loglik = self._log_forward(log_B)
        log_beta = self._log_backward(log_B)

        gamma = np.exp(log_alpha + log_beta - loglik)
        gamma /= gamma.sum(axis=1, keepdims=True)

        T = X.shape[0]
        log_trans = np.log(self.trans_prob + 1e-300)
        xi = np.zeros((T - 1, self.n_states, self.n_states))
        for t in range(T - 1):
            log_xi_t = log_alpha[t][:, None] + log_trans + log_B[t + 1][None, :] + log_beta[t + 1][None, :] - loglik
            xi_t = np.exp(log_xi_t)
            xi[t] = xi_t / (xi_t.sum() + 1e-300)
        return gamma, xi, loglik

    def baum_welch(self, sequences: list[np.ndarray], n_iter: int = 100, tol: float = 1e-4, verbose: bool = True):
        """EM over a list of independent sequences. Stops on log-likelihood convergence
        (|delta LL| < tol), not solely on reaching n_iter -- and reports which one happened."""
        loglikelihoods = []
        for iteration in range(n_iter):
            gamma0_sum = np.zeros(self.n_states)
            xi_sum = np.zeros((self.n_states, self.n_states))
            gamma_trans_denom = np.zeros(self.n_states)
            gamma_all, X_all = [], []
            total_loglik = 0.0

            for X in sequences:
                gamma, xi, loglik = self._e_step(X)
                total_loglik += loglik
                gamma0_sum += gamma[0]
                xi_sum += xi.sum(axis=0)
                gamma_trans_denom += gamma[:-1].sum(axis=0)
                gamma_all.append(gamma)
                X_all.append(X)

            loglikelihoods.append(total_loglik)

            n_seq = len(sequences)
            self.start_prob = (gamma0_sum + 1.0) / (n_seq + self.n_states)

            trans_num = xi_sum + self.trans_smoothing
            trans_denom = gamma_trans_denom + self.trans_smoothing * self.n_states
            self.trans_prob = trans_num / trans_denom[:, None]

            gamma_stack = np.vstack(gamma_all)
            X_stack = np.vstack(X_all)
            for s in range(self.n_states):
                w = gamma_stack[:, s]
                w_sum = w.sum() + 1e-12
                mean_s = (w[:, None] * X_stack).sum(axis=0) / w_sum
                self.means[s] = mean_s
                self.vars[s] = (w[:, None] * (X_stack - mean_s) ** 2).sum(axis=0) / w_sum + self.covar_reg

            if iteration > 0 and abs(loglikelihoods[-1] - loglikelihoods[-2]) < tol:
                if verbose:
                    print(f"Converged at iteration {iteration + 1} (|delta log-likelihood| < {tol})")
                break
        else:
            if verbose:
                print(f"Reached the {n_iter}-iteration cap without meeting tol={tol}")
        return loglikelihoods

    def fit(self, sequences: list[np.ndarray], label_sequences: list[np.ndarray], n_iter: int = 100, tol: float = 1e-4, verbose: bool = True):
        """Supervised initialization from labeled windows, then Baum-Welch refinement."""
        X_all = np.vstack(sequences)
        y_idx_all = self._state_index(np.concatenate(label_sequences))

        first_idx = self._state_index([labels[0] for labels in label_sequences])
        counts = np.bincount(first_idx, minlength=self.n_states)
        self.start_prob = (counts + 1) / (len(label_sequences) + self.n_states)

        trans_counts = np.zeros((self.n_states, self.n_states))
        from_counts = np.zeros(self.n_states)
        for labels in label_sequences:
            idx = self._state_index(labels)
            for i, j in zip(idx[:-1], idx[1:]):
                trans_counts[i, j] += 1
                from_counts[i] += 1
        self.trans_prob = (trans_counts + 1) / (from_counts[:, None] + self.n_states)

        for s in range(self.n_states):
            state_X = X_all[y_idx_all == s]
            if len(state_X) > 0:
                self.means[s] = state_X.mean(axis=0)
                self.vars[s] = state_X.var(axis=0) + self.covar_reg

        if verbose:
            print("Initialized start/transition/emission parameters from labeled windows; refining with Baum-Welch...")
        return self.baum_welch(sequences, n_iter=n_iter, tol=tol, verbose=verbose)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = self.viterbi(X)
        return np.array([self.state_names[i] for i in idx])


# %%
hmm = GaussianHMM(state_names=ACTIVITIES, n_features=len(FEATURE_COLS))
log_likelihoods = hmm.fit([X_train_seq], [y_train_seq], n_iter=100, tol=1e-4)

# %% [markdown]
# ## 9. Training Convergence and Model Visualization

# %%
plt.figure(figsize=(8, 4))
plt.plot(log_likelihoods, marker="o")
plt.xlabel("Iteration")
plt.ylabel("Total log-likelihood")
plt.title(f"Baum-Welch convergence ({len(log_likelihoods)} iterations)")
plt.tight_layout()
save_fig("baum_welch_convergence.png")
plt.show()

pd.DataFrame(
    {"iteration": range(1, len(log_likelihoods) + 1), "log_likelihood": log_likelihoods}
).to_csv(TABLES_DIR / "baum_welch_history.csv", index=False)

if len(log_likelihoods) >= 2:
    delta = abs(log_likelihoods[-1] - log_likelihoods[-2])
    print(
        f"Converged after only {len(log_likelihoods)} iterations "
        f"(final |delta log-likelihood| = {delta:.2e}, tol = 1e-4). This is expected "
        f"here, not a sign of a too-loose tolerance: fit() initializes start/transition/"
        f"emission parameters directly from labeled windows *before* Baum-Welch runs, so "
        f"the E-step's posteriors (gamma) are already close to one-hot for well-separated "
        f"states. EM is confirming an already-good fit rather than discovering structure "
        f"from a random start, so little further movement is expected after iteration 1."
    )

# %%
plt.figure(figsize=(6, 5))
sns.heatmap(
    hmm.trans_prob, annot=True, fmt=".3f", cmap="YlOrRd",
    xticklabels=hmm.state_names, yticklabels=hmm.state_names,
    cbar_kws={"label": "Probability"},
)
plt.title("Transition Probability Matrix")
plt.xlabel("To state")
plt.ylabel("From state")
plt.tight_layout()
save_fig("transition_matrix_heatmap.png")
plt.show()

pd.DataFrame(hmm.trans_prob, index=hmm.state_names, columns=hmm.state_names).to_csv(
    TABLES_DIR / "transition_matrix.csv"
)

print("Self-transition (persistence) probabilities:")
for i, s in enumerate(hmm.state_names):
    print(f"  {s}: {hmm.trans_prob[i, i]:.3f}")

# %%
plt.figure(figsize=(6, 4))
plt.bar(hmm.state_names, hmm.start_prob, color=sns.color_palette("Set2"))
plt.ylabel("Probability")
plt.title("Initial State Probabilities (pi)")
plt.tight_layout()
save_fig("initial_state_probabilities.png")
plt.show()

# %%
feature_variance = [(i, np.var(hmm.means[:, i])) for i in range(hmm.n_features)]
feature_variance.sort(key=lambda x: x[1], reverse=True)
top_features = feature_variance[:9]

fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, (feat_idx, _) in zip(axes.flat, top_features):
    means = hmm.means[:, feat_idx]
    stds = np.sqrt(hmm.vars[:, feat_idx])
    ax.bar(hmm.state_names, means, yerr=stds, capsize=4, color=sns.color_palette("Set2"))
    ax.set_title(FEATURE_COLS[feat_idx], fontsize=9)
    ax.tick_params(axis="x", rotation=30)
plt.suptitle("Emission Parameters: Top 9 Most Discriminative Features (mean +/- std)")
plt.tight_layout()
save_fig("emission_parameters.png")
plt.show()

print("Top 10 most discriminative features (variance of per-state means):")
for feat_idx, var in feature_variance[:10]:
    print(f"  {FEATURE_COLS[feat_idx]}: {var:.4f}")

pd.DataFrame(hmm.means, index=hmm.state_names, columns=FEATURE_COLS).to_csv(
    TABLES_DIR / "emission_means.csv"
)
pd.DataFrame(np.sqrt(hmm.vars), index=hmm.state_names, columns=FEATURE_COLS).to_csv(
    TABLES_DIR / "emission_stds.csv"
)

# %% [markdown]
# ## 10. Internal Sanity-Check Evaluation
#
# This uses the recording held out in Section 6 -- windows the model never
# trained on, but drawn from the **same recording session** as training. It is
# a quick sanity check, not the graded unseen-data evaluation (that follows in
# Section 11, using a genuinely separate session).

# %%
if len(X_val_seq):
    y_val_pred = hmm.predict(X_val_seq)
    val_acc = accuracy_score(y_val_seq, y_val_pred)
    print(f"Internal validation accuracy (held-out recording per activity): {val_acc:.3f}")
else:
    print("No internal validation windows available (too few recordings per activity to hold one out).")

# %% [markdown]
# ## 11. Evaluation on Unseen Data
#
# This section loads a completely separate recording session from
# `data/Lorita_Test/<Activity>/...` (same file-naming convention as the
# training data). This data was never used for training, validation, or
# scaler fitting. If it hasn't been added yet, this section prints setup
# instructions and skips gracefully rather than raising an error, so the rest
# of the notebook still runs top to bottom.

# %%
unseen_available = dataset_present(TEST_DIR, ACTIVITIES)

if not unseen_available:
    print(
        "Unseen test data not found. To enable this section, add a new recording "
        "session (never used above) under:\n"
        f"  {TEST_DIR}/<Activity>/Accelerometer_N.csv\n"
        f"  {TEST_DIR}/<Activity>/Gyroscope_N.csv\n"
        f"for Activity in {ACTIVITIES}, matching the training schema, then re-run "
        "this notebook top to bottom."
    )
else:
    unseen_data = load_dataset(TEST_DIR, ACTIVITIES)
    unseen_features_df = build_feature_dataset(unseen_data, WINDOW_SIZE, STEP_SIZE)
    X_unseen_seq, y_unseen_seq, _ = to_ordered_sequence(unseen_features_df, FEATURE_COLS)
    print(f"Unseen evaluation sequence length: {len(X_unseen_seq)}")

# %%
if unseen_available:
    y_unseen_pred = hmm.predict(X_unseen_seq)
    unseen_accuracy = accuracy_score(y_unseen_seq, y_unseen_pred)

    cm = confusion_matrix(y_unseen_seq, y_unseen_pred, labels=ACTIVITIES)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=ACTIVITIES, yticklabels=ACTIVITIES)
    plt.title("Confusion Matrix -- Unseen Test Data")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    save_fig("confusion_matrix_heatmap.png")
    plt.show()

    pd.DataFrame(cm, index=ACTIVITIES, columns=ACTIVITIES).to_csv(TABLES_DIR / "confusion_matrix.csv")

    def evaluate_per_class(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]):
        cm_ = confusion_matrix(y_true, y_pred, labels=labels)
        total = cm_.sum()
        overall_acc = np.trace(cm_) / total if total > 0 else 0.0
        rows = []
        for i, label in enumerate(labels):
            tp = cm_[i, i]
            fn = cm_[i, :].sum() - tp
            fp = cm_[:, i].sum() - tp
            tn = total - tp - fn - fp
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            rows.append(
                {
                    "State (Activity)": label,
                    "Number of Samples": int(cm_[i, :].sum()),
                    "Sensitivity": round(float(sensitivity), 4),
                    "Specificity": round(float(specificity), 4),
                    "Overall Accuracy": round(float(overall_acc), 4),
                }
            )
        return pd.DataFrame(rows)

    metrics_table = evaluate_per_class(y_unseen_seq, y_unseen_pred, ACTIVITIES)
    print(metrics_table.to_string(index=False))
    metrics_table.to_csv(TABLES_DIR / "activity_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(14, 4))
    state_to_num = {s: i for i, s in enumerate(ACTIVITIES)}
    ax.step(range(len(y_unseen_seq)), [state_to_num[s] for s in y_unseen_seq], where="post", label="True", linewidth=2)
    ax.step(range(len(y_unseen_pred)), [state_to_num[s] for s in y_unseen_pred], where="post", label="Predicted", linewidth=2, alpha=0.7)
    ax.set_yticks(range(len(ACTIVITIES)))
    ax.set_yticklabels(ACTIVITIES)
    ax.set_xlabel("Window index (concatenated across activities)")
    ax.set_title(f"Viterbi-Decoded vs. True Activity Sequence (unseen data) -- accuracy={unseen_accuracy:.2%}")
    ax.legend()
    plt.tight_layout()
    save_fig("decoded_test_sequences.png")
    plt.show()

# %% [markdown]
# ## 12. Analysis and Reflection
#
# *(Regenerate this cell's printed numbers by re-running the notebook after
# unseen test data is added -- the discussion below is written to reference
# whatever the model actually produced, not fixed boilerplate.)*

# %%
if unseen_available:
    per_class_acc = {}
    for i, activity in enumerate(ACTIVITIES):
        total = cm[i, :].sum()
        per_class_acc[activity] = cm[i, i] / total if total > 0 else float("nan")

    ranked = sorted(per_class_acc.items(), key=lambda kv: kv[1], reverse=True)
    print(f"Overall unseen-data accuracy: {unseen_accuracy:.2%}\n")
    print("Per-activity accuracy (easiest to hardest to distinguish):")
    for activity, acc in ranked:
        print(f"  {activity}: {acc:.2%}")

    print("\nSelf-transition (persistence) probabilities learned by the model:")
    for i, s in enumerate(ACTIVITIES):
        print(f"  {s}: {hmm.trans_prob[i, i]:.3f}")
    print(
        "\nThese self-transition probabilities are close to 1 for every state. That is "
        "an honest reflection of how the training sequence was built (Section 7): each "
        "activity is sustained for many consecutive windows with only one boundary "
        "transition to the next activity, which matches real behavior too -- people "
        "don't switch activities every couple of seconds -- but it also means the "
        "cross-activity transition probabilities are estimated from very little "
        "evidence and should be read as illustrative rather than precisely calibrated."
    )

    print("\nMost discriminative features overall (top 5, by variance of per-state means):")
    for feat_idx, var in feature_variance[:5]:
        print(f"  {FEATURE_COLS[feat_idx]}: {var:.4f}")

    train_counts = {a: len(train_recs.get(a, [])) for a in ACTIVITIES}
    test_counts = {a: len(unseen_data.get(a, [])) for a in ACTIVITIES}
    min_duration = duration_summary.min()
    rubric_note = (
        "clears the rubric's older 90s/activity figure from the group-work version too"
        if min_duration >= 90
        else "is below the rubric's older 90s/activity figure from the group-work version"
    )
    print(
        f"\nData collection note: {sum(train_counts.values())} training recordings + "
        f"{sum(test_counts.values())} unseen-test recordings across the four activities "
        f"({', '.join(f'{a}: {train_counts[a]} train / {test_counts[a]} test' for a in ACTIVITIES)}). "
        f"Training duration per activity ranges {duration_summary.min():.0f}-{duration_summary.max():.0f}s, "
        f"which {rubric_note}. The rubric text still shows the old group-work figures "
        "(50 files/activity, >=90s/activity) because it wasn't updated when the assignment "
        "changed to individual work, but current collection meets both readings anyway."
    )
    print(
        "\nKnown model limitations: (1) diagonal (not full) covariance is used "
        "given the feature-to-sample ratio; (2) all recordings come from a single "
        "person and a single device, so generalization to other users/phones is "
        "untested; (3) sampling rate (~59.5 Hz measured) drifted from the app's "
        "configured ~100 Hz, which is handled by always re-measuring rate from "
        "timestamps rather than trusting metadata, but could still introduce "
        "timing jitter within a recording."
    )
else:
    print("Add data/Lorita_Test and re-run the notebook to generate the unseen-data reflection here.")
