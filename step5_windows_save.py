"""Step 5: build 30-cycle windows and save the final datasets (full pipeline)."""
import json

import numpy as np
import matplotlib.pyplot as plt

from src.config import SEED, PROCESSED_DIR, FIG_DIR
from src.data_loading import load_fd001
from src.preprocessing import (add_rul_train, add_rul_test, FEATURES, DROP, R_EARLY,
                               split_by_engine, scale, make_windows, WINDOW)

# --- Full pipeline ---
train, test, rul_test = load_fd001()
train, test = add_rul_train(train), add_rul_test(test, rul_test)
tr_df, va_df = split_by_engine(train, seed=SEED)
tr_df, va_df, te_df, scaler = scale(tr_df, va_df, test.copy(), FEATURES)

X_tr, y_tr, u_tr, c_tr = make_windows(tr_df, FEATURES)
X_va, y_va, u_va, c_va = make_windows(va_df, FEATURES)
X_te, y_te, u_te, c_te = make_windows(te_df, FEATURES, last_only=True)  # official evaluation
X_ta, y_ta, u_ta, c_ta = make_windows(te_df, FEATURES)                  # all test windows

for name, X, y in [("train", X_tr, y_tr), ("val", X_va, y_va),
                   ("test (last)", X_te, y_te), ("test (all)", X_ta, y_ta)]:
    print(f"{name:12s} X={X.shape}  y in [{y.min():.0f}, {y.max():.0f}]")
assert len(X_te) == 100

# --- Target distribution per split ---
fig, ax = plt.subplots(figsize=(9, 3.5))
for y, lab in [(y_tr, "train"), (y_va, "val"), (y_te, "test (last window)")]:
    ax.hist(y, bins=25, alpha=0.5, density=True, label=lab)
ax.set(title="Capped RUL target distribution per split", xlabel="RUL (cycles)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "step5_target_distribution.png")
plt.show()

# --- Save arrays ---
np.savez_compressed(PROCESSED_DIR / "fd001_windows.npz",
                    X_train=X_tr, y_train=y_tr, unit_train=u_tr, cycle_train=c_tr,
                    X_val=X_va, y_val=y_va, unit_val=u_va, cycle_val=c_va,
                    X_test=X_te, y_test=y_te, unit_test=u_te, cycle_test=c_te,
                    X_test_all=X_ta, y_test_all=y_ta, unit_test_all=u_ta, cycle_test_all=c_ta)

# --- Save every decision (reproducibility requirement of the lab) ---
meta = {"seed": SEED, "window": WINDOW, "rul_cap": R_EARLY,
        "features": FEATURES, "dropped": DROP,
        "train_units": sorted(int(u) for u in tr_df.unit.unique()),
        "val_units": sorted(int(u) for u in va_df.unit.unique()),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()}
with open(PROCESSED_DIR / "fd001_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nSaved to", PROCESSED_DIR)
