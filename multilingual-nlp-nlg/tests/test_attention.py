import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
from app.nlg.bahdanau_attention import BahdanauAttention  # noqa: E402
from app.nlg.seq2seq_model import build_model  # noqa: E402

CFG = {"vocab_size": 50, "embedding_dim": 8, "encoder_units": 12, "decoder_units": 12, "attention_units": 10, "dropout": 0.0}


def test_attention_weights_normalised_and_masked():
    att = BahdanauAttention(8)
    q = tf.random.normal((2, 3, 6)); k = tf.random.normal((2, 5, 6))
    mask = tf.cast(tf.constant([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]), tf.bool)
    ctx, w = att(q, k, mask)
    assert ctx.shape == (2, 3, 6) and w.shape == (2, 3, 5)
    np.testing.assert_allclose(w.numpy().sum(-1), 1.0, atol=1e-5)
    assert float(w.numpy()[0, :, 3:].max()) < 1e-6          # padded positions get no attention


def test_seq2seq_shapes_and_step_matches_training_forward():
    m = build_model(CFG, compile_model=False)
    enc = tf.constant([[4, 5, 6, 0, 0]]); dec = tf.constant([[2, 7, 8]])
    full = m({"encoder_tokens": enc, "decoder_tokens": dec}, training=False).numpy()
    assert full.shape == (1, 3, 50)
    enc_out, state, mask = m.encode(enc)
    outs = []
    for t in range(3):
        logits, state, _ = m.step(dec[:, t:t + 1], state, enc_out, mask)
        outs.append(logits.numpy())
    np.testing.assert_allclose(np.stack(outs, 1), full, atol=1e-4)   # incremental decoding == teacher forcing
