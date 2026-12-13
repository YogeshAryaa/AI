"""GRU encoder-decoder with Bahdanau attention, trained from scratch (no pretrained weights)."""
import tensorflow as tf
from tensorflow import keras

from app.nlg.gru_decoder import GRUDecoder
from app.nlg.gru_encoder import GRUEncoder


class Seq2Seq(keras.Model):
    def __init__(self, cfg: dict, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        v, e = cfg["vocab_size"], cfg["embedding_dim"]
        self.encoder = GRUEncoder(v, e, cfg["encoder_units"], cfg["dropout"])
        self.bridge = keras.layers.Dense(cfg["decoder_units"], activation="tanh", name="state_bridge")
        self.decoder = GRUDecoder(v, e, cfg["decoder_units"], cfg.get("attention_units", cfg["decoder_units"]),
                                  cfg["dropout"])

    def call(self, inputs, training=False):
        enc_tokens, dec_tokens = inputs["encoder_tokens"], inputs["decoder_tokens"]
        mask = tf.not_equal(enc_tokens, 0)
        enc_out, enc_state = self.encoder(enc_tokens, mask, training=training)
        logits, _, _ = self.decoder(dec_tokens, self.bridge(enc_state), enc_out, mask, training=training)
        return logits

    # --- inference helpers ---------------------------------------------------
    def encode(self, enc_tokens):
        mask = tf.not_equal(enc_tokens, 0)
        enc_out, enc_state = self.encoder(enc_tokens, mask, training=False)
        return enc_out, self.bridge(enc_state), mask

    def step(self, token, state, enc_out, mask):
        logits, new_state, weights = self.decoder(token, state, enc_out, mask, training=False)
        return logits[:, -1, :], new_state, weights


def masked_loss(y_true, y_pred):
    loss = keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)
    mask = tf.cast(tf.not_equal(y_true, 0), loss.dtype)
    return tf.reduce_sum(loss * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def masked_accuracy(y_true, y_pred):
    pred = tf.cast(tf.argmax(y_pred, axis=-1), y_true.dtype)
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    ok = tf.cast(tf.equal(pred, y_true), tf.float32) * mask
    return tf.reduce_sum(ok) / tf.maximum(tf.reduce_sum(mask), 1.0)


def build_model(cfg: dict, learning_rate: float = 1e-3, clipnorm: float = 1.0, compile_model: bool = True) -> Seq2Seq:
    model = Seq2Seq(cfg)
    model({"encoder_tokens": tf.zeros((1, 4), tf.int32), "decoder_tokens": tf.zeros((1, 3), tf.int32)})  # build
    if compile_model:
        model.compile(optimizer=keras.optimizers.Adam(learning_rate, clipnorm=clipnorm),
                      loss=masked_loss, metrics=[masked_accuracy])
    return model
