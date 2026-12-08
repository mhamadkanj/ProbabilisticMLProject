"""MC Dropout on the same LSTM as the deep ensemble, so only the uncertainty METHOD differs.

Same windows, engine split, layer sizes, (mean, variance) output and Gaussian NLL loss.
The one addition is Dropout. At prediction time Dropout stays ON and the network is run
100 times:
    mean        = average of the 100 means
    epistemic   = variance of the 100 means      (disagreement between dropout runs)
    aleatoric   = average of the 100 variances   (data noise)
The dropout rate is chosen on the validation engines only; the test engines are used once.

Run from the project root (before compare_uncertainty):
    python -m models.lstm_mc_dropout
"""
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from tensorflow.keras import layers, models

from src.config import PROCESSED_DIR, MODEL_DIR
from src.preprocessing import FEATURES, WINDOW, R_EARLY
from models.lstm import VAR_EPS, gaussian_nll, mu_mae
from models.lstm_ensemble_training import load_data, BATCH_SIZE, EPOCHS
from models.lstm_ensemble_evaluation import combine, summarize, interval, coverage, CI_LEVEL

RATES = [0.1, 0.2, 0.3]  # candidates; 0.3 is what the CNN uses
N_SAMPLES = 100          # same number of passes as CNN + MC Dropout
SEED = 0
MODEL_PATH = MODEL_DIR / "fd001_lstm_mc_dropout.keras"


def build(rate):
    inputs = layers.Input(shape=(WINDOW, len(FEATURES)))
    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(rate)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(rate)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(rate)(x)
    mu = layers.Dense(1, name="mu")(x)
    var = layers.Dense(1, activation="softplus", name="var")(x)
    model = models.Model(inputs, layers.Concatenate()([mu, var]), name="FD001_LSTM_MCDropout")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=gaussian_nll, metrics=[mu_mae])
    return model


def train(rate, seed, X_train, y_train, X_val, y_val):
    """Same training recipe as one ensemble member."""
    tf.keras.utils.set_random_seed(seed)
    model = build(rate)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ]
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCHS,
              batch_size=BATCH_SIZE, callbacks=callbacks, verbose=0)
    return model


def mc_predict(model, X, n=N_SAMPLES):
    """n forward passes with Dropout active -> means and variances, shape (n, N)."""
    out = np.stack([model(X, training=True).numpy() for _ in range(n)])
    return out[:, :, 0], out[:, :, 1] + VAR_EPS


def val_nll(model, X_val, y_val):
    mu, _, _, var = combine(*mc_predict(model, X_val))
    return float(np.mean(0.5 * np.log(var) + 0.5 * (y_val - mu) ** 2 / var))


def test_metrics(model, X_test, y_test):
    mus, vars_ = mc_predict(model, X_test)
    mus, vars_ = mus * R_EARLY, vars_ * R_EARLY ** 2          # back to cycles
    mu, aleatoric, epistemic, total = combine(mus, vars_)
    mu = np.clip(mu, 0, R_EARLY)
    metrics = summarize(y_test, mu, total)
    spearman = stats.spearmanr(np.sqrt(total), np.abs(y_test - mu))
    metrics["spearman_std_vs_abs_error"] = float(spearman.correlation)
    metrics["share_of_variance_epistemic"] = float(epistemic.sum() / total.sum())
    # interval built from the dropout disagreement alone, without the predicted noise
    metrics["picp_epistemic_only"] = coverage(y_test, *interval(mu, np.sqrt(epistemic), CI_LEVEL))
    return metrics, mu, aleatoric, epistemic, total


if __name__ == "__main__":
    X_train, y_train, X_val, y_val = load_data()

    search, best = [], None
    for rate in RATES:
        model = train(rate, SEED, X_train, y_train, X_val, y_val)
        score = val_nll(model, X_val, y_val)
        search.append({"rate": rate, "val_nll": score})
        print(f"dropout {rate}: validation NLL {score:.3f}")
        if best is None or score < best[0]:
            best = (score, rate, model)
    _, rate, model = best
    model.save(MODEL_PATH)

    data = np.load(PROCESSED_DIR / "fd001_windows.npz")
    X_test = data["X_test"].reshape(-1, WINDOW, len(FEATURES))
    y_test = data["y_test"]
    tf.keras.utils.set_random_seed(SEED)
    metrics, mu, aleatoric, epistemic, total = test_metrics(model, X_test, y_test)
    metrics = {"dropout_rate": rate, "n_samples": N_SAMPLES, "validation_search": search, **metrics}

    with open(PROCESSED_DIR / "fd001_lstm_mc_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    pd.DataFrame({"unit": data["unit_test"], "actual_RUL": y_test, "mc_mean_RUL": mu,
                  "total_std": np.sqrt(total), "aleatoric_std": np.sqrt(aleatoric),
                  "epistemic_std": np.sqrt(epistemic)}
                 ).to_csv(PROCESSED_DIR / "fd001_lstm_mc_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2))
