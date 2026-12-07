import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.losses import Huber
from src.config import PROCESSED_DIR, MODEL_DIR, FIG_DIR
from src.preprocessing import FEATURES, WINDOW

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(PROCESSED_DIR / "fd001_windows.npz")

X_test = data["X_test"]
y_test = data["y_test"]

unit_test = data["unit_test"]
cycle_test = data["cycle_test"]

n_features = len(FEATURES)

X_test = X_test.reshape(-1, WINDOW, n_features)

print("Test data loaded:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

checkpoint_path = MODEL_DIR / "fd001_cnn_best.keras"
best_model = tf.keras.models.load_model(checkpoint_path)
print("Best model loaded from:", checkpoint_path)

y_pred = best_model.predict(X_test, verbose=0).flatten()
y_pred = np.clip(y_pred, 0, 125)

test_loss = float(Huber()(y_test, y_pred).numpy())
test_mae = mean_absolute_error(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_r2 = r2_score(y_test, y_pred)

print("\n========== CNN OFFICIAL TEST RESULTS ==========")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test MAE:  {test_mae:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")
print(f"Test R2:   {test_r2:.4f}")

metrics = {
    "test_loss": float(test_loss),
    "test_mae": float(test_mae),
    "test_rmse": float(test_rmse),
    "test_r2": float(test_r2)
}

metrics_path = PROCESSED_DIR / "fd001_cnn_metrics.json"

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=4)

print("\nMetrics saved to:", metrics_path)

errors = y_test - y_pred

predictions = pd.DataFrame({
    "unit": unit_test,
    "last_observed_cycle": cycle_test,
    "actual_RUL": y_test,
    "predicted_RUL": y_pred,
    "error": errors,
    "absolute_error": np.abs(errors)
})

predictions_path = PROCESSED_DIR / "fd001_cnn_predictions.csv"
predictions.to_csv(predictions_path, index=False)

print("\nPredictions saved to:", predictions_path)

print("\nFirst 10 predictions:")
print(predictions.head(10).to_string(index=False))

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

minimum = min(np.min(y_test), np.min(y_pred))
maximum = max(np.max(y_test), np.max(y_pred))

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual RUL")
plt.ylabel("Predicted RUL")
plt.title("CNN: Actual vs Predicted RUL")
plt.grid(True)
plt.tight_layout()

actual_pred_path = FIG_DIR / "fd001_cnn_actual_vs_predicted.png"

plt.savefig(actual_pred_path, dpi=300)
plt.close()

print("\nActual vs predicted graph saved:", actual_pred_path)

plt.figure(figsize=(8, 6))
plt.hist(errors, bins=20, edgecolor="black")
plt.axvline(0, linestyle="--")
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Number of Engines")
plt.title("CNN: Prediction Error Distribution")
plt.grid(True)
plt.tight_layout()

error_path = FIG_DIR / "fd001_cnn_error_histogram.png"

plt.savefig(error_path, dpi=300)
plt.close()

print("\nError histogram saved:", error_path)

history_path = PROCESSED_DIR / "fd001_cnn_history.csv"

if history_path.exists():

    history_df = pd.read_csv(history_path)

    plt.figure(figsize=(8, 6))
    plt.plot(history_df["loss"], label="Training Loss")
    plt.plot(history_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.title("CNN: Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    loss_path = FIG_DIR / "fd001_cnn_loss.png"

    plt.savefig(loss_path, dpi=300)
    plt.close()

    print("\nTraining loss graph saved:", loss_path)

else:
    print(
        "\nTraining history CSV not found. "
        "Test evaluation graphs were still generated."
    )

print("\n========== CNN EVALUATION COMPLETED ==========")