import tensorflow as tf
from tensorflow import keras

from app.nlg.bahdanau_attention import BahdanauAttention


class GRUDecoder(keras.layers.Layer):
    """Embedding -> GRU -> Bahdanau attention over encoder states -> concat -> dense vocabulary projection."""

    def __init__(self, vocab_size: int, embedding_dim: int, units: int, attention_units: int,
                 dropout: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.embedding = keras.layers.Embedding(vocab_size, embedding_dim, name="dec_embedding")
        self.dropout = keras.layers.Dropout(dropout)
        self.gru = keras.layers.GRU(units, return_sequences=True, return_state=True, name="dec_gru")
        self.attention = BahdanauAttention(attention_units, name="attention")
        self.out = keras.layers.Dense(vocab_size, name="vocab_projection")

    def call(self, tokens, state, enc_outputs, enc_mask, training=False):
        x = self.dropout(self.embedding(tokens), training=training)
        dec_out, new_state = self.gru(x, initial_state=state, training=training)
        context, weights = self.attention(dec_out, enc_outputs, enc_mask)   # query = decoder state
        h = self.dropout(tf.concat([dec_out, context], axis=-1), training=training)
        return self.out(h), new_state, weights
