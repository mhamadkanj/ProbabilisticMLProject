"""Probabilistic LSTM for FD001 RUL: one network = one member of the deep ensemble.

Each network outputs TWO numbers per engine window:
    mu  = predicted RUL
    var = predicted noise variance (aleatoric uncertainty), kept > 0 by softplus
and is trained with the Gaussian negative log-likelihood instead of MSE/Huber.
"""
import tensorflow as tf
from tensorflow.keras import layers, models

VAR_EPS = 1e-6  # floor on the variance so log(var) and 1/var never blow up


@tf.keras.utils.register_keras_serializable(package="rul")
def gaussian_nll(y_true, y_pred):
    """Gaussian negative log-likelihood (constant 0.5*log(2*pi) dropped).

    y_pred[:, 0] = mu, y_pred[:, 1] = var.
    Small var + big error -> large second term (punished for overconfidence).
    Large var everywhere  -> large first term  (punished for being vague).
    """
    y_true = tf.reshape(tf.cast(y_true, y_pred.dtype), (-1, 1))
    mu = y_pred[:, 0:1]
    var = y_pred[:, 1:2] + VAR_EPS
    return tf.reduce_mean(0.5 * tf.math.log(var) + 0.5 * tf.square(y_true - mu) / var)


@tf.keras.utils.register_keras_serializable(package="rul")
def mu_mae(y_true, y_pred):
    """MAE of the mean output only, so training logs stay readable."""
    y_true = tf.reshape(tf.cast(y_true, y_pred.dtype), (-1, 1))
    return tf.reduce_mean(tf.abs(y_true - y_pred[:, 0:1]))


def build_lstm(input_shape=(30, 14), learning_rate=1e-3):
    inputs = layers.Input(shape=input_shape)                 # (30 cycles, 14 sensors)

    x = layers.LSTM(64, return_sequences=True)(inputs)       # reads the window cycle by cycle
    x = layers.LSTM(32)(x)                                   # summarises the whole sequence
    x = layers.Dense(32, activation="relu")(x)

    mu = layers.Dense(1, name="mu")(x)                       # mean: any real value
    var = layers.Dense(1, activation="softplus", name="var")(x)  # variance: always > 0

    outputs = layers.Concatenate(name="mu_var")([mu, var])   # shape (batch, 2)

    model = models.Model(inputs, outputs, name="FD001_LSTM_Gaussian")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=gaussian_nll,
        metrics=[mu_mae],
    )
    return model
