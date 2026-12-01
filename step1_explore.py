"""Step 1: load the raw data and explore its structure."""
import matplotlib.pyplot as plt

from src.config import FIG_DIR
from src.data_loading import load_fd001

train, test, rul_test = load_fd001()

print("Shapes   -> train:", train.shape, "| test:", test.shape, "| RUL:", rul_test.shape)
print("Engines  -> train:", train.unit.nunique(), "| test:", test.unit.nunique())
print("Missing  ->", train.isna().sum().sum(), "in train,", test.isna().sum().sum(), "in test")

life_train = train.groupby("unit").cycle.max()
len_test = test.groupby("unit").cycle.max()

print("\nTraining lifetimes (cycles until failure):")
print(life_train.describe().round(1))
print("\nObserved cycles per TEST engine (cut before failure):")
print(len_test.describe().round(1))
print("\nTrue RUL at the last cycle of each TEST engine:")
print(rul_test.RUL_end.describe().round(1))

print("\nFirst rows of train:")
print(train.head())

# --- Distributions of cycles ---
fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
ax[0].hist(life_train, bins=20, color="tab:blue", alpha=0.8)
ax[0].set(title="Train: total lifetime per engine", xlabel="cycles", ylabel="engines")
ax[1].hist(len_test, bins=20, color="tab:orange", alpha=0.8)
ax[1].set(title="Test: observed cycles per engine", xlabel="cycles")
ax[2].hist(rul_test.RUL_end, bins=20, color="tab:green", alpha=0.8)
ax[2].set(title="Test: true RUL at last cycle", xlabel="cycles")
plt.tight_layout()
plt.savefig(FIG_DIR / "step1_cycle_distributions.png")
plt.show()
