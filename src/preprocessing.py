"""Preprocessing pipeline: RUL target, feature selection, split, scaling, windows."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# ---------- Step 2: RUL target ----------
R_EARLY = 125  # RUL cap: early-life RUL is not observable from the sensors


def add_rul_train(train, cap=R_EARLY):
    """Training engines run to failure: RUL = last cycle - current cycle."""
    df = train.copy()
    last_cycle = df.groupby("unit").cycle.transform("max")
    df["RUL_raw"] = last_cycle - df.cycle
    df["RUL"] = df.RUL_raw.clip(upper=cap)
    return df


def add_rul_test(test, rul_test, cap=R_EARLY):
    """Test engines are cut early: RUL = RUL at last cycle + (last observed cycle - current cycle)."""
    df = test.merge(rul_test, on="unit")
    last_observed = df.groupby("unit").cycle.transform("max")
    df["RUL_raw"] = df.RUL_end + (last_observed - df.cycle)
    df["RUL"] = df.RUL_raw.clip(upper=cap)
    return df.drop(columns="RUL_end")


# ---------- Step 3: features ----------
DROP = ["op1", "op2", "op3",                            # single operating condition in FD001
        "s1", "s5", "s6", "s10", "s16", "s18", "s19"]   # constant / near-constant sensors
ALL_FEATURES = ["op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
FEATURES = [c for c in ALL_FEATURES if c not in DROP]   # 14 sensors kept


# ---------- Step 4: split + scale ----------
def split_by_engine(train, val_size=0.2, seed=42):
    """Whole engines go to train OR validation, never both (avoids leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(train, groups=train.unit))
    return train.iloc[tr_idx].copy(), train.iloc[va_idx].copy()


def scale(tr_df, va_df, te_df, features):
    """Fit the scaler on TRAIN engines only, then apply it to all sets."""
    scaler = StandardScaler().fit(tr_df[features])
    for df in (tr_df, va_df, te_df):
        df[features] = scaler.transform(df[features])
    return tr_df, va_df, te_df, scaler


# ---------- Step 5: sliding windows ----------
WINDOW = 30  # shortest test engine has 31 cycles -> no padding needed


def make_windows(df, features, w=WINDOW, last_only=False):
    """Each input = last w cycles x n_features, flattened. Label = RUL at the last cycle of the window."""
    X, y, units, cycles = [], [], [], []
    for u, d in df.groupby("unit"):
        vals, rul, cyc = d[features].values, d.RUL.values, d.cycle.values
        if len(d) < w:
            continue
        starts = [len(d) - w] if last_only else range(len(d) - w + 1)
        for s in starts:
            X.append(vals[s:s + w].reshape(-1))  # (30, 14) -> 420
            y.append(rul[s + w - 1])
            units.append(u)
            cycles.append(cyc[s + w - 1])
    return (np.array(X, dtype=np.float32), np.array(y, dtype=np.float32),
            np.array(units), np.array(cycles))
