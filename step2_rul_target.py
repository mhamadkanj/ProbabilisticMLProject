"""Step 2: build the RUL target for train and test."""
import matplotlib.pyplot as plt

from src.config import FIG_DIR
from src.data_loading import load_fd001
from src.preprocessing import add_rul_train, add_rul_test, R_EARLY

train, test, rul_test = load_fd001()
train = add_rul_train(train)
test = add_rul_test(test, rul_test)

# --- Sanity checks ---
assert (train.groupby("unit").RUL_raw.min() == 0).all(), "each train engine must end at RUL 0"
last_test = test.groupby("unit").tail(1)
assert (last_test.RUL_raw.values == rul_test.RUL_end.values).all(), "test RUL mismatch"
print("Checks passed")

print("\nEngine 1, first and last rows:")
print(train[train.unit == 1][["unit", "cycle", "RUL_raw", "RUL"]].iloc[[0, 1, -2, -1]])
print("\nTest engines affected by the cap at their last cycle:", (last_test.RUL_raw > R_EARLY).sum())

# --- Plot: target vs a sensor for engine 1 ---
d = train[train.unit == 1]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(d.cycle, d.RUL_raw, label="linear RUL")
ax[0].plot(d.cycle, d.RUL, label=f"capped at {R_EARLY}")
ax[0].set(title="Engine 1: RUL target", xlabel="cycle", ylabel="RUL")
ax[0].legend()
ax[1].plot(d.cycle, d.s11, color="tab:red")
ax[1].set(title="Engine 1: sensor s11", xlabel="cycle")
plt.tight_layout()
plt.savefig(FIG_DIR / "step2_rul_target.png")
plt.show()
