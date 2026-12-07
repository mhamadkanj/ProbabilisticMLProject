import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PROCESSED_DIR, FIG_DIR, MODEL_DIR
from src.preprocessing import FEATURES, WINDOW
from models.cnn import build_cnn

SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

data = np.load(PROCESSED_DIR / "fd001_windows.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

unit_test = data["unit_test"]
cycle_test = data["cycle_test"]

n_features = len(FEATURES)

X_train = X_train.reshape(-1, WINDOW, n_features)
X_val = X_val.reshape(-1, WINDOW, n_features)
X_test = X_test.reshape(-1, WINDOW, n_features)

print("CNN input shapes:")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

model = build_cnn(
    input_shape=(WINDOW, n_features)
)
model.summary()

checkpoint_path = MODEL_DIR / "fd001_cnn_best.keras"

callbacks= [
    tf.keras.callbacks.EarlyStopping(
        monitor = "val_loss",
        patience = 15,
        restore_best_weights = True,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath = checkpoint_path,
        monitor = "val_loss",
        save_best_only = True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor = "val_loss",
        factor = 0.5,
        patience = 5,
        min_lr = 1e-6,
        verbose=1
    )
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=64,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)
