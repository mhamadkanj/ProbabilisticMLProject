"""Monte Carlo Dropout on the already-trained FD001 1D-CNN.

Loads models/fd001_cnn_best.keras (no retraining) and runs T stochastic
forward passes with Dropout ACTIVE and BatchNormalization in INFERENCE mode.
The spread of the T predictions is the model's (epistemic) uncertainty.

Run from the project root:
    python -m models.cnn_mc_dropout
"""
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import SEED, PROCESSED_DIR, MODEL_DIR, FIG_DIR
from src.data_loading import load_fd001
from src.preprocessing import FEATURES, WINDOW, R_EARLY

N_SAMPLES = 100          # number of stochastic forward passes (T)
CI_LEVEL = 0.95          # prediction interval level

tf.keras.utils.set_random_seed(SEED)

# ---------------------------------------------------------------- data
data = np.load(PROCESSED_DIR / "fd001_windows.npz")
X_test = data["X_test"].reshape(-1, WINDOW, len(FEATURES))   # last window per test engine
y_test = data["y_test"]                                       # capped RUL (<= R_EARLY)
unit_test = data["unit_test"]
cycle_test = data["cycle_test"]

# Uncapped ground truth (RUL_FD001.txt), aligned by unit id
_, _, rul_test = load_fd001()
y_test_raw = (rul_test.set_index("unit").loc[unit_test, "RUL_end"]
              .to_numpy(dtype=np.float32))

print("X_test:", X_test.shape, " y_test:", y_test.shape)

# ---------------------------------------------------------------- model
checkpoint_path = MODEL_DIR / "fd001_cnn_best.keras"
model = tf.keras.models.load_model(checkpoint_path)
print("Loaded trained model from:", checkpoint_path)

n_dropout = sum(isinstance(l, tf.keras.layers.Dropout) for l in model.layers)
if n_dropout == 0:
    raise RuntimeError("The loaded model has no Dropout layer: MC Dropout is impossible.")
print(f"Dropout layers found: {n_dropout}")


def mc_forward(x):
    """One stochastic pass: only Dropout is in training mode.

    model(x, training=True) would also put BatchNormalization in training mode
    (batch statistics instead of the learned moving averages), which changes
    the model rather than sampling from it. So we walk the layers ourselves.
    """
    for layer in model.layers:
        x = layer(x, training=isinstance(layer, tf.keras.layers.Dropout))
    return x


mc_forward = tf.function(mc_forward)

# ---------------------------------------------------------------- MC sampling
X_tf = tf.convert_to_tensor(X_test)
samples = np.stack([mc_forward(X_tf).numpy().ravel() for _ in range(N_SAMPLES)])  # (T, N)
samples = np.clip(samples, 0, R_EARLY)

y_det = np.clip(model.predict(X_test, verbose=0).ravel(), 0, R_EARLY)  # deterministic, for reference

mc_mean = samples.mean(axis=0)
mc_std = samples.std(axis=0, ddof=1)
alpha = 1 - CI_LEVEL
lower = np.percentile(samples, 100 * alpha / 2, axis=0)
upper = np.percentile(samples, 100 * (1 - alpha / 2), axis=0)


# ---------------------------------------------------------------- metrics
def point_metrics(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def coverage(y_true, lo, hi):
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def gaussian_nll(y_true, mu, sigma, eps=1e-6):
    sigma = np.maximum(sigma, eps)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + (y_true - mu) ** 2 / (2 * sigma ** 2)))


abs_err = np.abs(y_test - mc_mean)
spearman = stats.spearmanr(mc_std, abs_err)

metrics = {
    "n_samples": N_SAMPLES,
    "ci_level": CI_LEVEL,
    "deterministic_vs_capped": point_metrics(y_test, y_det),
    "mc_mean_vs_capped": point_metrics(y_test, mc_mean),
    "mc_mean_vs_raw": point_metrics(y_test_raw, mc_mean),
    "picp_capped": coverage(y_test, lower, upper),      # prediction interval coverage probability
    "picp_raw": coverage(y_test_raw, lower, upper),
    "mpiw": float(np.mean(upper - lower)),              # mean prediction interval width (cycles)
    "mean_std": float(mc_std.mean()),
    "nll_capped": gaussian_nll(y_test, mc_mean, mc_std),
    "spearman_std_vs_abs_error": float(spearman.correlation),
    "spearman_p_value": float(spearman.pvalue),
}

print("\n========== CNN MC DROPOUT RESULTS ==========")
print(json.dumps(metrics, indent=2))

with open(PROCESSED_DIR / "fd001_cnn_mc_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

predictions = pd.DataFrame({
    "unit": unit_test,
    "last_observed_cycle": cycle_test,
    "actual_RUL": y_test,
    "actual_RUL_raw": y_test_raw,
    "deterministic_RUL": y_det,
    "mc_mean_RUL": mc_mean,
    "mc_std": mc_std,
    f"lower_{int(CI_LEVEL * 100)}": lower,
    f"upper_{int(CI_LEVEL * 100)}": upper,
    "absolute_error": abs_err,
    "inside_interval": (y_test >= lower) & (y_test <= upper),
})
predictions.to_csv(PROCESSED_DIR / "fd001_cnn_mc_predictions.csv", index=False)
np.save(PROCESSED_DIR / "fd001_cnn_mc_samples.npy", samples)
print("\nSaved metrics, predictions and raw samples to", PROCESSED_DIR)

# ---------------------------------------------------------------- figures
# 1) Predictions with intervals, engines sorted by true RUL
order = np.argsort(y_test)
x = np.arange(len(order))
plt.figure(figsize=(12, 5))
plt.fill_between(x, lower[order], upper[order], alpha=0.3, label=f"{int(CI_LEVEL * 100)}% MC interval")
plt.plot(x, mc_mean[order], "o-", ms=3, label="MC mean")
plt.plot(x, y_test[order], "k.", label="Actual RUL (capped)")
plt.xlabel("Test engine (sorted by actual RUL)")
plt.ylabel("RUL (cycles)")
plt.title("CNN + MC Dropout: predictions with uncertainty")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "fd001_cnn_mc_intervals.png", dpi=300)
plt.close()

# 2) Calibration: expected vs observed coverage of central intervals
levels = np.linspace(0.05, 0.95, 19)
observed = [coverage(y_test,
                     np.percentile(samples, 100 * (1 - l) / 2, axis=0),
                     np.percentile(samples, 100 * (1 + l) / 2, axis=0)) for l in levels]
plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
plt.plot(levels, observed, "o-", label="CNN + MC Dropout")
plt.xlabel("Expected coverage")
plt.ylabel("Observed coverage")
plt.title("Calibration of MC Dropout intervals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "fd001_cnn_mc_calibration.png", dpi=300)
plt.close()

# 3) Does the uncertainty track the error?
plt.figure(figsize=(7, 5))
plt.scatter(mc_std, abs_err, alpha=0.7)
plt.xlabel("MC std (cycles)")
plt.ylabel("|actual - MC mean| (cycles)")
plt.title(f"Uncertainty vs error (Spearman rho = {spearman.correlation:.2f})")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "fd001_cnn_mc_std_vs_error.png", dpi=300)
plt.close()

print("Figures saved to", FIG_DIR)
print("\n========== MC DROPOUT COMPLETED ==========")
