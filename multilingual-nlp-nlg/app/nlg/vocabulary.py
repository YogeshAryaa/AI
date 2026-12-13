"""Vocabulary + delexicaliser.

Delexicalisation replaces numbers/entities in context, query and target with slot tokens ([V1], [E1] ...).
The GRU therefore never has to *generate* a number or name from its vocabulary - it can only place the slot,
and the original text is restored from the evidence afterwards. This is what keeps generation faithful.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

from app.nlp.entity_extraction import extract_entities, extract_numbers
from app.nlp.tokenization import SPECIAL_TOKENS, detokenize, model_tokens

LANG_TOKEN = {"en": "[LANG_EN]", "hi": "[LANG_HI]", "hinglish": "[LANG_HINGLISH]"}
TYPE_TOKEN = {"direct": "[TYPE_DIRECT]", "explanation": "[TYPE_EXPLANATION]", "summary": "[TYPE_SUMMARY]",
              "comparison": "[TYPE_COMPARISON]"}
PAD, UNK, BOS, EOS = "[PAD]", "[UNK]", "[BOS]", "[EOS]"


def _clean(text: str) -> str:
    return (text or "").replace("[", "(").replace("]", ")")  # evidence can never inject special tokens


class Delexicalizer:
    def __init__(self, max_slots: int = 6):
        self.max_slots = max_slots
        self.slots: dict[str, str] = {}      # slot -> original text
        self._rev: dict[str, str] = {}       # casefolded original -> slot
        self._count = {"V": 0, "E": 0}

    @staticmethod
    def spans(text: str) -> list[tuple[int, int, str]]:
        items = [(n.start, n.end, "V") for n in extract_numbers(text)]
        items += [(e.start, e.end, "E") for e in extract_entities(text) if e.type in ("month", "quarter", "cap")]
        items.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, last = [], -1
        for s, e, k in items:
            if s >= last:
                out.append((s, e, k))
                last = e
        return out

    def apply(self, text: str, add: bool = True) -> tuple[str, bool]:
        text = _clean(text)
        ok, pieces, pos = True, [], 0
        for s, e, kind in self.spans(text):
            orig = text[s:e].strip()
            key = orig.casefold()
            slot = self._rev.get(key)
            if slot is None:
                if add and self._count[kind] < self.max_slots:
                    self._count[kind] += 1
                    slot = f"[{kind}{self._count[kind]}]"
                    self.slots[slot] = orig
                    self._rev[key] = slot
                else:
                    ok = False
                    continue
            pieces.append(text[pos:s])
            pieces.append(slot)
            pos = e
        pieces.append(text[pos:])
        return "".join(pieces), ok

    def relex_tokens(self, tokens: list[str]) -> tuple[list[str], bool]:
        out, ok = [], True
        for t in tokens:
            if t[:2] in ("[V", "[E") and t.endswith("]") and t[2:-1].isdigit():
                if t in self.slots:
                    out.append(self.slots[t])
                else:
                    ok = False
            else:
                out.append(t)
        return out, ok


def build_input_tokens(language: str, tone: str, followup: bool, answer_type: str, context: str, query: str,
                       dl: Delexicalizer, max_len: int = 48, max_query: int = 12) -> Optional[list[str]]:
    ctx, _ = dl.apply(context, add=True)
    q, _ = dl.apply(query, add=True)
    head = [LANG_TOKEN.get(language, "[LANG_OTHER]"), f"[TONE_{tone.upper()}]",
            "[STATE_FOLLOWUP]" if followup else "[STATE_NEW]", TYPE_TOKEN.get(answer_type, "[TYPE_DIRECT]")]
    qt = model_tokens(q)[:max_query]
    ct = model_tokens(ctx)
    toks = head + ["[CONTEXT]"] + ct + ["[QUERY]"] + qt + ["[ANSWER]"]
    return toks if len(toks) <= max_len else None


class Vocabulary:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}
        self.pad_id, self.unk_id = self.stoi[PAD], self.stoi[UNK]
        self.bos_id, self.eos_id = self.stoi[BOS], self.stoi[EOS]

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, token_lists, max_size: int = 8000, min_freq: int = 1) -> "Vocabulary":
        cnt: Counter = Counter()
        for toks in token_lists:
            cnt.update(toks)
        itos = list(SPECIAL_TOKENS)           # special tokens are always preserved, in a fixed order
        seen = set(itos)
        for tok, c in cnt.most_common():
            if len(itos) >= max_size:
                break
            if c >= min_freq and tok not in seen:
                itos.append(tok)
                seen.add(tok)
        return cls(itos)

    def encode(self, tokens: list[str], add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        return ([self.bos_id] if add_bos else []) + ids + ([self.eos_id] if add_eos else [])

    def decode(self, ids: list[int]) -> list[str]:
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def tokens_to_text(tokens: list[str]) -> str:
    return detokenize(tokens)
