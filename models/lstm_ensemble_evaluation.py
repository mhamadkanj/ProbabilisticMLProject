"""Step 3 of the deep ensemble: combine the 5 trained LSTMs and measure the uncertainty.

For each test engine, every member m gives a guess mu_m and a noise variance var_m.
    final guess        mu*        = average of mu_m
    data noise         aleatoric  = average of var_m        ("the sensors are noisy here")
    model doubt        epistemic  = variance of the mu_m    ("the networks disagree")
    total uncertainty  var*       = aleatoric + epistemic

Run from the project root (after the training script):
    python -m models.lstm_ensemble_evaluation
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PROCESSED_DIR, MODEL_DIR, FIG_DIR
from src.data_loading import load_fd001
from src.preprocessing import FEATURES, WINDOW, R_EARLY
from models.lstm import VAR_EPS
import models.lstm  # noqa: F401  (registers gaussian_nll / mu_mae so the members can be loaded)

N_MEMBERS = 5
CI_LEVEL = 0.95


# ---------------------------------------------------------------- helpers
def point_metrics(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def interval(mu, sigma, level):
    """Central interval of a Gaussian: mu +/- z * sigma (z = 1.96 for 95%)."""
    z = stats.norm.ppf(0.5 + level / 2)
    return np.clip(mu - z * sigma, 0, None), mu + z * sigma


def coverage(y_true, lo, hi):
    """Share of engines whose true RUL falls inside the interval (PICP)."""
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def gaussian_nll(y_true, mu, var):
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + (y_true - mu) ** 2 / (2 * var)))


def combine(mus, vars_):
    """Mix M Gaussians with equal weight. mus, vars_: arrays of shape (M, N)."""
    mu = mus.mean(axis=0)
    aleatoric = vars_.mean(axis=0)
    epistemic = mus.var(axis=0)          # 0 when M = 1: a single network cannot disagree with itself
    return mu, aleatoric, epistemic, aleatoric + epistemic


def summarize(y_true, mu, var):
    mu = np.clip(mu, 0, R_EARLY)
    lo, hi = interval(mu, np.sqrt(var), CI_LEVEL)
    return {**point_metrics(y_true, mu),
            "picp": coverage(y_true, lo, hi),
            "mpiw": float(np.mean(hi - lo)),
            "nll": gaussian_nll(y_true, mu, var)}


# ---------------------------------------------------------------- main
def run(model_dir=MODEL_DIR, processed_dir=PROCESSED_DIR, fig_dir=FIG_DIR, n_members=N_MEMBERS):
    model_dir, processed_dir, fig_dir = Path(model_dir), Path(processed_dir), Path(fig_dir)

    # --- data: last window of each of the 100 test engines
    data = np.load(PROCESSED_DIR / "fd001_windows.npz")
    X_test = data["X_test"].reshape(-1, WINDOW, len(FEATURES))
    y_test = data["y_test"]                                  # capped at 125
    unit_test, cycle_test = data["unit_test"], data["cycle_test"]
    _, _, rul_test = load_fd001()
    y_test_raw = rul_test.set_index("unit").loc[unit_test, "RUL_end"].to_numpy(dtype=np.float32)

    # --- each member predicts (mu, var) on the 0..1 scale -> convert back to cycles
    mus, vars_ = [], []
    for seed in range(n_members):
        path = model_dir / f"fd001_lstm_member_{seed}.keras"
        member = tf.keras.models.load_model(path)
        out = member(X_test, training=False).numpy()   # shape (100, 2): [mu, var]
        mus.append(out[:, 0] * R_EARLY)                       # cycles
        vars_.append((out[:, 1] + VAR_EPS) * R_EARLY ** 2)    # a variance scales by 125^2
        print("Loaded", path.name)
    mus, vars_ = np.array(mus), np.array(vars_)               # shape (M, 100)

    mu, aleatoric, epistemic, total = combine(mus, vars_)
    mu = np.clip(mu, 0, R_EARLY)
    sigma = np.sqrt(total)
    lower, upper = interval(mu, sigma, CI_LEVEL)
    abs_err = np.abs(y_test - mu)
    spearman = stats.spearmanr(sigma, abs_err)

    # --- does adding members help? use the first M members, M = 1..n
    by_m = []
    for m in range(1, n_members + 1):
        _, _, _, var_m = combine(mus[:m], vars_[:m])
        by_m.append({"members": m, **summarize(y_test, mus[:m].mean(axis=0), var_m)})

    metrics = {
        "n_members": n_members,
        "ci_level": CI_LEVEL,
        "single_member_vs_capped": point_metrics(y_test, np.clip(mus[0], 0, R_EARLY)),
        "ensemble_vs_capped": point_metrics(y_test, mu),
        "ensemble_vs_raw": point_metrics(y_test_raw, mu),
        "picp_capped": coverage(y_test, lower, upper),
        "picp_raw": coverage(y_test_raw, lower, upper),
        "mpiw": float(np.mean(upper - lower)),
        "mean_total_std": float(sigma.mean()),
        "mean_aleatoric_std": float(np.sqrt(aleatoric).mean()),
        "mean_epistemic_std": float(np.sqrt(epistemic).mean()),
        "share_of_variance_epistemic": float(epistemic.sum() / total.sum()),
        "nll_capped": gaussian_nll(y_test, mu, total),
        "spearman_std_vs_abs_error": float(spearman.correlation),
        "spearman_p_value": float(spearman.pvalue),
        "by_number_of_members": by_m,
    }
    print("\n========== LSTM DEEP ENSEMBLE RESULTS ==========")
    print(json.dumps({k: v for k, v in metrics.items() if k != "by_number_of_members"}, indent=2))
    print(pd.DataFrame(by_m).round(3).to_string(index=False))

    with open(processed_dir / "fd001_lstm_ens_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    pred = pd.DataFrame({
        "unit": unit_test, "last_observed_cycle": cycle_test,
        "actual_RUL": y_test, "actual_RUL_raw": y_test_raw,
        "ens_mean_RUL": mu, "total_std": sigma,
        "aleatoric_std": np.sqrt(aleatoric), "epistemic_std": np.sqrt(epistemic),
        f"lower_{int(CI_LEVEL * 100)}": lower, f"upper_{int(CI_LEVEL * 100)}": upper,
        "absolute_error": abs_err, "inside_interval": (y_test >= lower) & (y_test <= upper),
    })
    for m in range(n_members):
        pred[f"member_{m}_RUL"] = mus[m]
    pred.to_csv(processed_dir / "fd001_lstm_ens_predictions.csv", index=False)

    # ---------------------------------------------------------------- figures
    order = np.argsort(y_test)
    x = np.arange(len(order))

    # 1) predictions with 95% interval, engines sorted by true RUL
    plt.figure(figsize=(12, 5))
    plt.fill_between(x, lower[order], upper[order], alpha=0.3, label=f"{int(CI_LEVEL * 100)}% interval")
    plt.plot(x, mu[order], "o-", ms=3, label="Ensemble mean")
    plt.plot(x, y_test[order], "k.", label="Actual RUL (capped)")
    plt.xlabel("Test engine (sorted by actual RUL)")
    plt.ylabel("RUL (cycles)")
    plt.title("LSTM deep ensemble: predictions with uncertainty")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(fig_dir / "fd001_lstm_ens_intervals.png", dpi=300); plt.close()

    # 2) where does the uncertainty come from? (variances add up, so stack them)
    plt.figure(figsize=(12, 5))
    plt.bar(x, aleatoric[order], label="Aleatoric (data noise)")
    plt.bar(x, epistemic[order], bottom=aleatoric[order], label="Epistemic (model doubt)")
    plt.xlabel("Test engine (sorted by actual RUL)")
    plt.ylabel("Variance (cycles²)")
    plt.title("LSTM deep ensemble: uncertainty split")
    plt.legend(); plt.grid(True, axis="y"); plt.tight_layout()
    plt.savefig(fig_dir / "fd001_lstm_ens_uncertainty_split.png", dpi=300); plt.close()

    # 3) calibration: expected vs observed coverage
    levels = np.linspace(0.05, 0.95, 19)
    observed = [coverage(y_test, *interval(mu, sigma, l)) for l in levels]
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.plot(levels, observed, "o-", label="LSTM deep ensemble")
    plt.xlabel("Expected coverage"); plt.ylabel("Observed coverage")
    plt.title("Calibration of deep ensemble intervals")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(fig_dir / "fd001_lstm_ens_calibration.png", dpi=300); plt.close()

    # 4) does the uncertainty follow the error?
    plt.figure(figsize=(7, 5))
    plt.scatter(sigma, abs_err, alpha=0.7)
    plt.xlabel("Total std (cycles)"); plt.ylabel("|actual - ensemble mean| (cycles)")
    plt.title(f"Uncertainty vs error (Spearman rho = {spearman.correlation:.2f})")
    plt.grid(True); plt.tight_layout()
    plt.savefig(fig_dir / "fd001_lstm_ens_std_vs_error.png", dpi=300); plt.close()

    # 5) effect of the number of members
    bm = pd.DataFrame(by_m)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, col, title in zip(ax, ["rmse", "picp", "nll"], ["RMSE (cycles)", "95% coverage", "NLL"]):
        a.plot(bm["members"], bm[col], "o-")
        a.set(xlabel="Number of members", title=title); a.grid(True)
    ax[1].axhline(CI_LEVEL, ls="--", color="gray")
    plt.tight_layout()
    plt.savefig(fig_dir / "fd001_lstm_ens_members_effect.png", dpi=300); plt.close()

    print("\nSaved metrics and predictions to", processed_dir, "and figures to", fig_dir)
    return metrics


if __name__ == "__main__":
    run()
