"""Train the Keras GRU + Bahdanau-attention answer-realisation model FROM SCRATCH on CPU (offline only).

  python -m training.train_nlg --epochs 8 --batch-size 4
The new version is written to artifacts/nlg/vN and is NOT activated; use training.promote_model.
Realistic CPU timing: see README (batch size 4 is slow; 16-64 is far faster if RAM allows).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

from app.config import get_settings
from app.nlg.vocabulary import Delexicalizer, Vocabulary, build_input_tokens
from app.nlp.tokenization import model_tokens

FOLLOWUP_STATES = {"followup", "follow_up", "followup_question"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def to_pairs(rows: list[dict], max_in: int, max_out: int):
    pairs, dropped = [], 0
    for r in rows:
        if r.get("quality_status", "approved") != "approved":
            dropped += 1
            continue
        dl = Delexicalizer()
        inp = build_input_tokens(r["language"], r.get("tone", "friendly"), r.get("state") in FOLLOWUP_STATES,
                                 r.get("answer_type", "direct"), r["context"], r["query"], dl, max_in)
        if inp is None:
            dropped += 1
            continue
        tgt, ok = dl.apply(r["target_answer"], add=False)   # a target naming something not in the evidence is dropped
        tt = model_tokens(tgt)
        if not ok or not tt or len(tt) + 1 > max_out:
            dropped += 1
            continue
        pairs.append((inp, tt, r["language"]))
    return pairs, dropped


def arrays(pairs, vocab: Vocabulary):
    enc = [vocab.encode(p[0]) for p in pairs]
    dec_in = [vocab.encode(p[1], add_bos=True) for p in pairs]
    dec_out = [vocab.encode(p[1], add_eos=True) for p in pairs]

    def pad(seqs):
        m = max(len(s) for s in seqs)
        return np.array([s + [0] * (m - len(s)) for s in seqs], dtype=np.int32)
    return pad(enc), pad(dec_in), pad(dec_out)


def train(train_rows, val_rows, out_dir: Path, cfg: dict, tcfg: dict, epochs=None, batch_size=None, seed=7) -> dict:
    import tensorflow as tf
    from tensorflow import keras
    from app.nlg.seq2seq_model import build_model

    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(tcfg.get("tf_num_threads", 2)))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    tr, d1 = to_pairs(train_rows, cfg["max_input_length"], cfg["max_output_length"])
    va, d2 = to_pairs(val_rows, cfg["max_input_length"], cfg["max_output_length"])
    if not tr or not va:
        raise SystemExit("no usable training/validation pairs (check data and max lengths)")
    vocab = Vocabulary.build([p[0] + p[1] for p in tr], cfg["vocab_size"])
    cfg = {**cfg, "vocab_size": len(vocab)}
    Xe, Xd, Y = arrays(tr, vocab)
    Ve, Vd, VY = arrays(va, vocab)
    per_lang = {}
    for p in tr:
        per_lang[p[2]] = per_lang.get(p[2], 0) + 1
    print(f"train={len(tr)} val={len(va)} dropped={d1 + d2} vocab={len(vocab)} per_language={per_lang}")
    model = build_model(cfg, tcfg["learning_rate"], tcfg["clipnorm"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "model.weights.h5"
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=tcfg["early_stopping_patience"],
                                         restore_best_weights=True),
           keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, save_weights_only=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=tcfg["lr_reduce_factor"],
                                             patience=tcfg["lr_reduce_patience"], min_lr=1e-5)]
    t0 = time.time()
    hist = model.fit({"encoder_tokens": Xe, "decoder_tokens": Xd}, Y, batch_size=batch_size or tcfg["batch_size"],
                     epochs=epochs or tcfg["epochs"], shuffle=True, verbose=2, callbacks=cbs,
                     validation_data=({"encoder_tokens": Ve, "decoder_tokens": Vd}, VY))
    secs = time.time() - t0
    vocab.save(out_dir / "vocab.json")
    h = {k: [float(x) for x in v] for k, v in hist.history.items()}
    (out_dir / "history.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    best = int(np.argmin(h["val_loss"]))
    meta = {"version": out_dir.name, "model": cfg, "trained": datetime.now(timezone.utc).isoformat(),
            "n_train": len(tr), "n_val": len(va), "per_language_train": per_lang,
            "train_seconds": round(secs, 1), "epochs_run": len(h["loss"]),
            "val_loss": h["val_loss"][best], "val_token_accuracy": h["val_masked_accuracy"][best],
            "training": {k: tcfg.get(k) for k in ("batch_size", "learning_rate", "clipnorm")},
            "note": "trained from scratch; no pretrained weights"}
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    meta["exact_match_val"] = sanity_exact_match(out_dir, va)
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("val_loss", "val_token_accuracy", "train_seconds", "exact_match_val")}, indent=2))
    return meta


def sanity_exact_match(model_dir: Path, pairs, n: int = 150) -> dict:
    from app.nlg.generator import NLGGenerator
    gen = NLGGenerator(model_dir)
    res: dict[str, list[int]] = {}
    for inp, tgt, lang in random.Random(1).sample(pairs, min(n, len(pairs))):
        g = gen.generate(inp)
        res.setdefault(lang, []).append(int(bool(g) and g.tokens == tgt))
    gen.unload()
    return {k: round(sum(v) / len(v), 3) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--train", default=None)
    ap.add_argument("--val", default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows (quick runs)")
    a = ap.parse_args()
    s = get_settings()
    tr = load_jsonl(Path(a.train) if a.train else s.data_dir / "processed" / "nlg_train.jsonl")
    va = load_jsonl(Path(a.val) if a.val else s.data_dir / "processed" / "nlg_val.jsonl")
    if a.limit:
        random.Random(3).shuffle(tr)
        tr = tr[: a.limit]
    version = s.next_version("nlg")
    train(tr, va, s.artifact_dir / "nlg" / version, s.models["nlg"], s.training["nlg"], a.epochs, a.batch_size)
    print("saved", version, "(not active; run: python -m training.promote_model --component nlg --version", version + ")")


if __name__ == "__main__":
    main()
