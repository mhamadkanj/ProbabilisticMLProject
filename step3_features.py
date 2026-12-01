"""Step 3: analyse sensor variability and select features."""
import pandas as pd
import matplotlib.pyplot as plt

from src.config import FIG_DIR
from src.data_loading import load_fd001
from src.preprocessing import add_rul_train, ALL_FEATURES, FEATURES, DROP

train, _, _ = load_fd001()
train = add_rul_train(train)

# --- 1. Variability table ---
summary = pd.DataFrame({
    "std": train[ALL_FEATURES].std(),
    "n_unique": train[ALL_FEATURES].nunique(),
    "corr_with_RUL": train[ALL_FEATURES].corrwith(train.RUL),
}).round(4)
print(summary)

# --- 2. Sensor trajectories aligned on failure (x = 0 is failure) ---
train["cycles_to_fail"] = train.groupby("unit").cycle.transform("max") - train.cycle
sensors = [f"s{i}" for i in range(1, 22)]
fig, axes = plt.subplots(7, 3, figsize=(14, 18), sharex=True)
for s, ax in zip(sensors, axes.ravel()):
    for u in [1, 20, 40, 60, 80, 100]:
        d = train[train.unit == u]
        ax.plot(-d.cycles_to_fail, d[s], lw=0.7)
    ax.set_title(s + ("  (dropped)" if s in DROP else ""), fontsize=10)
for ax in axes[-1]:
    ax.set_xlabel("cycles relative to failure")
plt.tight_layout()
plt.savefig(FIG_DIR / "step3_sensor_trajectories.png")
plt.show()

# --- 3. Correlation bar chart ---
corr = summary.corr_with_RUL.fillna(0)
fig, ax = plt.subplots(figsize=(10, 3.5))
corr.plot.bar(ax=ax, color=["tab:red" if c in DROP else "tab:blue" for c in corr.index])
ax.set(title="Correlation with RUL (red = dropped)", ylabel="Pearson r")
plt.tight_layout()
plt.savefig(FIG_DIR / "step3_feature_correlation.png")
plt.show()

print(f"\nDropped ({len(DROP)}):", DROP)
print(f"Kept ({len(FEATURES)}):", FEATURES)
