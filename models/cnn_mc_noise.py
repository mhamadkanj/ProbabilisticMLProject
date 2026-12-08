"""CNN MC Dropout + data noise: widen the intervals by the noise dropout cannot see.

MC Dropout alone only measures the model's own doubt. Here the missing data noise is
estimated on the VALIDATION engines (error not explained by the dropout spread) and
added to the test intervals. Nothing is retrained, and the original MC Dropout results
are left as they are. The test predictions are the saved ones from cnn_mc_dropout.

Run from the project root (after cnn_mc_dropout, before compare_uncertainty):
    python -m models.cnn_mc_noise
"""
import json

import numpy as np
import tensorflow as tf
from scipy import stats

from src.config import SEED, PROCESSED_DIR, MODEL_DIR
from src.preprocessing import FEATURES, WINDOW, R_EARLY
from models.lstm_ensemble_evaluation import summarize, CI_LEVEL

N_SAMPLES = 100


def mc_samples(model, X):
    """Only Dropout is random; BatchNormalization stays in inference mode."""
    out = []
    for _ in range(N_SAMPLES):
        x = tf.convert_to_tensor(X)
        for layer in model.layers:
            x = layer(x, training=isinstance(layer, tf.keras.layers.Dropout))
        out.append(x.numpy().ravel())
    return np.clip(np.stack(out), 0, R_EARLY)


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(SEED)
    data = np.load(PROCESSED_DIR / "fd001_windows.npz")
    model = tf.keras.models.load_model(MODEL_DIR / "fd001_cnn_best.keras")

    val = mc_samples(model, data["X_val"].reshape(-1, WINDOW, len(FEATURES)))
    noise_var = max(float(np.mean((data["y_val"] - val.mean(axis=0)) ** 2)
                          - np.mean(val.var(axis=0, ddof=1))), 0.0)

    test = np.load(PROCESSED_DIR / "fd001_cnn_mc_samples.npy")      # (100 passes, 100 engines)
    y = data["y_test"]
    mu, var = test.mean(axis=0), test.var(axis=0, ddof=1) + noise_var
    metrics = {"noise_std": float(np.sqrt(noise_var)), "ci_level": CI_LEVEL,
               **summarize(y, mu, var),
               "spearman_std_vs_abs_error":
                   float(stats.spearmanr(np.sqrt(var), np.abs(y - mu)).correlation)}

    with open(PROCESSED_DIR / "fd001_cnn_mc_noise_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print(json.dumps(metrics, indent=2))
