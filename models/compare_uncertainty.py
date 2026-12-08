"""Step 4: compare CNN + MC Dropout, LSTM + MC Dropout and the LSTM deep ensemble.

Reads the results the methods already saved (nothing is retrained or re-predicted)
and puts them side by side: one table and two figures.

Run from the project root (after cnn_mc_dropout, cnn_mc_noise, lstm_mc_dropout and lstm_ensemble_evaluation):
    python -m models.compare_uncertainty
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src.config import PROCESSED_DIR, FIG_DIR

CI_LEVEL = 0.95
LEVELS = np.linspace(0.05, 0.95, 19)   # interval sizes for the calibration curve


def load_json(path):
    with open(path) as f:
        return json.load(f)


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)))


def run(processed_dir=PROCESSED_DIR, fig_dir=FIG_DIR):
    processed_dir, fig_dir = Path(processed_dir), Path(fig_dir)
    mc = load_json(processed_dir / "fd001_cnn_mc_metrics.json")
    ens = load_json(processed_dir / "fd001_lstm_ens_metrics.json")
    lmc = load_json(processed_dir / "fd001_lstm_mc_metrics.json")
    noisy = load_json(processed_dir / "fd001_cnn_mc_noise_metrics.json")
    single = ens["by_number_of_members"][0]          # the LSTM with only 1 network

    # ---------------------------------------------------------------- table
    # One row per model. "-" where a model gives no uncertainty.
    rows = [
        {"model": "CNN (no uncertainty)",
         "rmse": mc["deterministic_vs_capped"]["rmse"],
         "mae": mc["deterministic_vs_capped"]["mae"],
         "r2": mc["deterministic_vs_capped"]["r2"]},
        {"model": "CNN + MC Dropout",
         "rmse": mc["mc_mean_vs_capped"]["rmse"],
         "rmse_raw": mc["mc_mean_vs_raw"]["rmse"],
         "mae": mc["mc_mean_vs_capped"]["mae"],
         "r2": mc["mc_mean_vs_capped"]["r2"],
         "coverage_95": mc["picp_capped"],
         "coverage_95_raw": mc["picp_raw"],
         "interval_width": mc["mpiw"],
         "nll": mc["nll_capped"],
         "spearman_std_error": mc["spearman_std_vs_abs_error"]},
        {"model": "CNN + MC Dropout + data noise",
         "rmse": noisy["rmse"],
         "mae": noisy["mae"],
         "r2": noisy["r2"],
         "coverage_95": noisy["picp"],
         "interval_width": noisy["mpiw"],
         "nll": noisy["nll"],
         "spearman_std_error": noisy["spearman_std_vs_abs_error"]},
        {"model": "LSTM, 1 network",
         "rmse": single["rmse"],
         "mae": single["mae"],
         "r2": single["r2"],
         "coverage_95": single["picp"],
         "interval_width": single["mpiw"],
         "nll": single["nll"]},
        {"model": "LSTM + MC Dropout",
         "rmse": lmc["rmse"],
         "mae": lmc["mae"],
         "r2": lmc["r2"],
         "coverage_95": lmc["picp"],
         "interval_width": lmc["mpiw"],
         "nll": lmc["nll"],
         "spearman_std_error": lmc["spearman_std_vs_abs_error"]},
        {"model": f"LSTM deep ensemble ({ens['n_members']} networks)",
         "rmse": ens["ensemble_vs_capped"]["rmse"],
         "rmse_raw": ens["ensemble_vs_raw"]["rmse"],
         "mae": ens["ensemble_vs_capped"]["mae"],
         "r2": ens["ensemble_vs_capped"]["r2"],
         "coverage_95": ens["picp_capped"],
         "coverage_95_raw": ens["picp_raw"],
         "interval_width": ens["mpiw"],
         "nll": ens["nll_capped"],
         "spearman_std_error": ens["spearman_std_vs_abs_error"]},
    ]
    columns = ["model", "rmse", "rmse_raw", "mae", "r2", "coverage_95", "coverage_95_raw",
               "interval_width", "nll", "spearman_std_error"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    table.to_csv(processed_dir / "fd001_uncertainty_comparison.csv", index=False)

    print("\n========== MC DROPOUT (CNN, LSTM)  vs  LSTM DEEP ENSEMBLE ==========")
    print("rmse/mae/r2 vs capped RUL | coverage_95: share of engines inside the 95% interval"
          " (target 0.95) | interval_width in cycles | nll: lower is better")
    print(table.round(3).astype(object).fillna("-").to_string(index=False))
    print(f"\nLSTM ensemble uncertainty: {ens['share_of_variance_epistemic']:.0%} model doubt (epistemic), "
          f"{1 - ens['share_of_variance_epistemic']:.0%} data noise (aleatoric)")

    # ---------------------------------------------------------------- calibration of both methods
    mc_pred = pd.read_csv(processed_dir / "fd001_cnn_mc_predictions.csv")
    samples = np.load(processed_dir / "fd001_cnn_mc_samples.npy")          # (T, 100)
    y_mc = mc_pred["actual_RUL"].to_numpy()
    mc_cov = [coverage(y_mc,
                       np.percentile(samples, 100 * (1 - l) / 2, axis=0),
                       np.percentile(samples, 100 * (1 + l) / 2, axis=0)) for l in LEVELS]

    ens_pred = pd.read_csv(processed_dir / "fd001_lstm_ens_predictions.csv")
    y_ens = ens_pred["actual_RUL"].to_numpy()
    mu, sd = ens_pred["ens_mean_RUL"].to_numpy(), ens_pred["total_std"].to_numpy()
    ens_cov = []
    for l in LEVELS:
        z = stats.norm.ppf(0.5 + l / 2)
        ens_cov.append(coverage(y_ens, np.clip(mu - z * sd, 0, None), mu + z * sd))

    lmc_pred = pd.read_csv(processed_dir / "fd001_lstm_mc_predictions.csv")
    y_l = lmc_pred["actual_RUL"].to_numpy()
    mu_l, sd_l = lmc_pred["mc_mean_RUL"].to_numpy(), lmc_pred["total_std"].to_numpy()
    lmc_cov = []
    for l in LEVELS:
        z = stats.norm.ppf(0.5 + l / 2)
        lmc_cov.append(coverage(y_l, np.clip(mu_l - z * sd_l, 0, None), mu_l + z * sd_l))

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.plot(LEVELS, mc_cov, "o-", label="CNN + MC Dropout")
    plt.plot(LEVELS, lmc_cov, "^-", label="LSTM + MC Dropout")
    plt.plot(LEVELS, ens_cov, "s-", label="LSTM deep ensemble")
    plt.xlabel("Expected coverage"); plt.ylabel("Observed coverage")
    plt.title("Calibration: below the diagonal = overconfident")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(fig_dir / "fd001_compare_calibration.png", dpi=300); plt.close()

    # ---------------------------------------------------------------- 95% coverage vs width
    names = ["CNN + MC Dropout", "LSTM + MC Dropout", "LSTM deep ensemble"]
    cov = [mc["picp_capped"], lmc["picp"], ens["picp_capped"]]
    width = [mc["mpiw"], lmc["mpiw"], ens["mpiw"]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].bar(names, cov, color=["C0", "C2", "C1"])
    ax[0].axhline(CI_LEVEL, ls="--", color="gray", label="target 95%")
    ax[0].set(title="Engines inside the 95% interval", ylim=(0, 1)); ax[0].legend()
    ax[1].bar(names, width, color=["C0", "C2", "C1"])
    ax[1].set(title="Average 95% interval width (cycles)")
    for a in ax:
        a.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(fig_dir / "fd001_compare_coverage_width.png", dpi=300); plt.close()

    print("\nSaved table to", processed_dir / "fd001_uncertainty_comparison.csv")
    print("Saved figures to", fig_dir)
    return table


if __name__ == "__main__":
    run()
