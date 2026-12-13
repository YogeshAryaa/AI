from tensorflow import keras


class GRUEncoder(keras.layers.Layer):
    """Token embedding -> GRU. Returns every hidden state (for attention) and the final state."""

    def __init__(self, vocab_size: int, embedding_dim: int, units: int, dropout: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.embedding = keras.layers.Embedding(vocab_size, embedding_dim, name="enc_embedding")
        self.dropout = keras.layers.Dropout(dropout)
        self.gru = keras.layers.GRU(units, return_sequences=True, return_state=True, name="enc_gru")

    def call(self, tokens, mask, training=False):
        x = self.dropout(self.embedding(tokens), training=training)
        outputs, state = self.gru(x, mask=mask, training=training)   # mask => state = last REAL token
        return outputs, state
