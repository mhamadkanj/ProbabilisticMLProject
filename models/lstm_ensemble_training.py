"""Step 2 of the deep ensemble: train the same LSTM 5 times with 5 different seeds.

Different seed = different random starting weights + different shuffle order,
so each member ends up as a slightly different network. Later, how much they
disagree tells us how uncertain the model is.

Run from the project root:
    python -m models.lstm_ensemble_training
"""
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import PROCESSED_DIR, MODEL_DIR
from src.preprocessing import FEATURES, WINDOW, R_EARLY
from models.lstm import build_lstm

N_MEMBERS = 5        # how many networks in the ensemble
EPOCHS = 150         # upper limit, early stopping usually ends sooner
BATCH_SIZE = 64


def load_data():
    """Same windows and same train/validation engines as the CNN."""
    data = np.load(PROCESSED_DIR / "fd001_windows.npz")
    X_train = data["X_train"].reshape(-1, WINDOW, len(FEATURES))
    X_val = data["X_val"].reshape(-1, WINDOW, len(FEATURES))

    # Scale RUL from 0..125 to 0..1 so the loss starts small and training is stable.
    # Predictions are scaled back to cycles in the evaluation step.
    y_train = data["y_train"] / R_EARLY
    y_val = data["y_val"] / R_EARLY
    return X_train, y_train, X_val, y_val


def train_member(seed, X_train, y_train, X_val, y_val, out_dir=MODEL_DIR,
                 history_dir=PROCESSED_DIR, epochs=EPOCHS):
    """Train one ensemble member and keep its best version (lowest validation loss)."""
    tf.keras.utils.set_random_seed(seed)   # this is the ONLY thing that changes between members

    model = build_lstm(input_shape=(WINDOW, len(FEATURES)))
    model_path = out_dir / f"fd001_lstm_member_{seed}.keras"

    callbacks = [
        # stop when validation loss has not improved for 15 epochs
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                         restore_best_weights=True, verbose=1),
        # save the best epoch to disk
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                           save_best_only=True, verbose=0),
        # halve the learning rate when progress stalls for 5 epochs
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=5, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs, batch_size=BATCH_SIZE,
                        callbacks=callbacks, shuffle=True, verbose=2)

    hist = pd.DataFrame(history.history)
    hist.to_csv(history_dir / f"fd001_lstm_member_{seed}_history.csv", index_label="epoch")

    best = int(hist["val_loss"].idxmin())
    return {"seed": seed,
            "model_path": str(model_path.name),
            "epochs_run": len(hist),
            "best_epoch": best + 1,
            "best_val_nll": float(hist["val_loss"][best]),
            "best_val_mae_cycles": float(hist["val_mu_mae"][best] * R_EARLY)}


if __name__ == "__main__":
    X_train, y_train, X_val, y_val = load_data()
    print("Train:", X_train.shape, " Validation:", X_val.shape)

    summary = []
    for seed in range(N_MEMBERS):
        print(f"\n========== Training member {seed + 1}/{N_MEMBERS} (seed {seed}) ==========")
        summary.append(train_member(seed, X_train, y_train, X_val, y_val))
        print(summary[-1])

    with open(PROCESSED_DIR / "fd001_lstm_ensemble_training.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n========== ENSEMBLE TRAINING DONE ==========")
    print(pd.DataFrame(summary).to_string(index=False))
