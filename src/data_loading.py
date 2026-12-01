"""Read the raw NASA C-MAPSS FD001 files."""
import numpy as np
import pandas as pd

from src.config import RAW_DIR, COLUMNS


def load_fd001():
    """Return (train, test, rul_test) as DataFrames.

    rul_test has one row per test engine: the true RUL at its LAST observed cycle.
    """
    train = pd.read_csv(RAW_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
    test = pd.read_csv(RAW_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)

    rul_test = pd.read_csv(RAW_DIR / "RUL_FD001.txt", header=None, names=["RUL_end"])
    rul_test["unit"] = np.arange(1, len(rul_test) + 1)  # row i -> test engine i

    return train, test, rul_test
