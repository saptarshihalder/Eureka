"""Period tokenizer: BPE trained on base-era text only.

A tokenizer is a frequency table of the corpus it was trained on. A modern tokenizer
has single tokens for ' electron', ' quantum' and ' Einstein', which tells a
'1850' model which strings the future will care about. Hindsight therefore trains
its tokenizer on the base era alone and freezes it, and the tokenizer carries a
Taint like every other artifact.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..clock import Taint

SPECIALS = ["<|pad|>", "<|eos|>", "<|idea|>", "<|sep|>"]


class PeriodTokenizer:
    def __init__(self, tok, taint: Taint):
        self.tok = tok
        self.taint = taint
        self._piece_cache: dict[int, str] = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, taint: Taint) -> "PeriodTokenizer":
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE(unk_token=None))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIALS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok, taint)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(d / "tokenizer.json"))
        self.taint.save(d / "taint.json")

    @classmethod
    def load(cls, directory: str | Path) -> "PeriodTokenizer":
        from tokenizers import Tokenizer

        d = Path(directory)
        return cls(Tokenizer.from_file(str(d / "tokenizer.json")), Taint.load(d / "taint.json"))

    # ------------------------------------------------------------------ use
    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    @property
    def eos_id(self) -> int:
        return self.tok.token_to_id("<|eos|>")

    @property
    def pad_id(self) -> int:
        return self.tok.token_to_id("<|pad|>")

    @property
    def sep_id(self) -> int:
        return self.tok.token_to_id("<|sep|>")

    @property
    def idea_id(self) -> int:
        return self.tok.token_to_id("<|idea|>")

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(texts)]

    def decode(self, ids: Iterable[int]) -> str:
        return self.tok.decode(list(ids))

    def piece(self, i: int) -> str:
        p = self._piece_cache.get(i)
        if p is None:
            p = self.tok.decode([i])
            self._piece_cache[i] = p
        return p

    def words(self, ids: list[int]) -> list[tuple[int, int, str]]:
        """Group token positions into words: [(start, end_exclusive, word)]."""
        spans = []
        start, buf = 0, ""
        for j, i in enumerate(ids):
            p = self.piece(int(i))
            begins = (not p) or p[0].isspace() or not p[0].isalnum()
            if begins and buf:
                spans.append((start, j, buf))
                buf = ""
            if not buf:
                start = j
            buf += p
        if buf:
            spans.append((start, len(ids), buf))
        out = []
        for s, e, w in spans:
            w = w.strip()
            if w and w[0].isalpha():
                out.append((s, e, w.strip(".,;:!?\"'()[]").lower()))
        return out

    def describe(self) -> dict:
        return {"vocab_size": self.vocab_size, "taint": self.taint.to_dict()}


def tokenizer_leak_report(tok: PeriodTokenizer, probe_words: list[str]) -> list[dict]:
    """How many pieces does each probe word take? Modern tokenizers spend 1 piece on
    words the future made famous; a period tokenizer should not."""
    out = []
    for w in probe_words:
        ids = tok.encode(" " + w)
        out.append({"word": w, "pieces": len(ids), "split": [tok.piece(i) for i in ids]})
    return out


def dump_json(obj, path) -> None:  # small helper used by scripts
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False))
