import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_shape=(30, 14)):
    model = models.Sequential([
        layers.Conv1D(
            filters=64, 
            kernel_size=3,
            padding="same",
            activation="relu",
        ),
        layers.BatchNormalization(),

        layers.Conv1D(
            filters=128,
            kernel_size=3,
            padding="same",
            activation="relu",
        ),
        layers.BatchNormalization(),

        layers.GlobalAveragePooling1D(),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),

        layers.Dense(1, activation="linear"),
    ], name="FD001_1D_CNN")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.Huber(),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.RootMeanSquaredError(name="rmse")
        ],
    )
    return model