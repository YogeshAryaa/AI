"""Bahdanau (additive) attention:  score(q, k) = v^T tanh(W_q q + W_k k)."""
import tensorflow as tf
from tensorflow import keras


class BahdanauAttention(keras.layers.Layer):
    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.w_query = keras.layers.Dense(units, use_bias=False, name="w_query")
        self.w_key = keras.layers.Dense(units, name="w_key")
        self.v = keras.layers.Dense(1, use_bias=False, name="v")

    def call(self, query, keys, mask=None):
        """query: (B, Tq, Dq) decoder states; keys: (B, Tk, Dk) encoder outputs; mask: (B, Tk) bool.
        Returns context (B, Tq, Dk) and attention weights (B, Tq, Tk)."""
        q = self.w_query(query)[:, :, None, :]            # (B, Tq, 1, U)
        k = self.w_key(keys)[:, None, :, :]               # (B, 1, Tk, U)
        scores = tf.squeeze(self.v(tf.tanh(q + k)), axis=-1)   # (B, Tq, Tk)
        if mask is not None:                              # padded encoder positions get ~zero weight
            scores += (1.0 - tf.cast(mask[:, None, :], scores.dtype)) * -1e9
        weights = tf.nn.softmax(scores, axis=-1)
        context = tf.matmul(weights, keys)                # (B, Tq, Dk)
        return context, weights

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg
