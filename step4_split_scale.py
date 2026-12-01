"""Step 4: split train/validation BY ENGINE, then fit the scaler on train engines only."""
from src.config import SEED
from src.data_loading import load_fd001
from src.preprocessing import add_rul_train, add_rul_test, FEATURES, split_by_engine, scale

train, test, rul_test = load_fd001()
train, test = add_rul_train(train), add_rul_test(test, rul_test)

tr_df, va_df = split_by_engine(train, seed=SEED)
tr_units, va_units = set(tr_df.unit), set(va_df.unit)
assert tr_units.isdisjoint(va_units), "an engine is in both sets!"
print(f"Train: {len(tr_units)} engines, {len(tr_df)} rows")
print(f"Val:   {len(va_units)} engines, {len(va_df)} rows -> {sorted(int(u) for u in va_units)}")

tr_df, va_df, te_df, scaler = scale(tr_df, va_df, test.copy(), FEATURES)

print("\nMean of each feature after scaling:")
print("train:", tr_df[FEATURES].mean().round(3).values)
print("val:  ", va_df[FEATURES].mean().round(3).values)
print("test: ", te_df[FEATURES].mean().round(3).values)
