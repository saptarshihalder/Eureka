"""Era shards: documents -> token streams, one per era, with per-token dates.

Each token remembers the year and the document it came from. The year feeds the
Provenance Ledger inside Time Cartridges (which decades wrote each memory slot); the
document index makes surgical unlearning possible when a misdated book is found
after training.
"""
from __future__ import annotations

import random
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..clock import Taint, Window
from .document import Document
from .tokenizer import PeriodTokenizer


@dataclass
class TokenStream:
    tokens: np.ndarray            # int32 token ids, documents separated by EOS
    years: np.ndarray             # int16 year per token
    doc_idx: np.ndarray           # int32 document index per token
    doc_ids: list[str] = field(default_factory=list)
    taint: Taint = field(default_factory=Taint)

    def __len__(self) -> int:
        return len(self.tokens)

    def sample(self, batch: int, seq_len: int, rng: np.random.Generator):
        hi = len(self.tokens) - seq_len - 1
        if hi <= 0:
            raise ValueError("stream shorter than one sequence")
        starts = rng.integers(0, hi, size=batch)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        tok = torch.from_numpy(self.tokens[idx].astype(np.int64))
        yrs = torch.from_numpy(self.years[idx[:, :-1]].astype(np.int64))
        dix = torch.from_numpy(self.doc_idx[idx[:, :-1]].astype(np.int64))
        return tok[:, :-1], tok[:, 1:], yrs, dix

    def chunks(self, seq_len: int, max_chunks: int | None = None, seed: int = 0) -> torch.Tensor:
        """Non-overlapping (seq_len+1)-token chunks for evaluation."""
        n = (len(self.tokens) - 1) // (seq_len + 1)
        order = np.arange(n)
        if max_chunks is not None and n > max_chunks:
            order = np.sort(np.random.default_rng(seed).choice(n, max_chunks, replace=False))
        idx = order[:, None] * (seq_len + 1) + np.arange(seq_len + 1)[None, :]
        return torch.from_numpy(self.tokens[idx].astype(np.int64))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, tokens=self.tokens, years=self.years, doc_idx=self.doc_idx,
                            doc_ids=np.array(self.doc_ids), taint=np.array([repr(self.taint.to_dict())]))

    @classmethod
    def load(cls, path: str | Path) -> "TokenStream":
        z = np.load(path, allow_pickle=False)
        import ast

        return cls(z["tokens"], z["years"], z["doc_idx"], [str(x) for x in z["doc_ids"]],
                   Taint.from_dict(ast.literal_eval(str(z["taint"][0]))))


def build_stream(docs: list[Document], tok: PeriodTokenizer, max_chars_per_doc: int | None = None) -> TokenStream:
    toks, yrs, dix, ids = [], [], [], []
    taint = Taint()
    texts = [d.text if max_chars_per_doc is None else d.text[:max_chars_per_doc] for d in docs]
    encoded = tok.encode_batch(texts)
    for i, (d, enc) in enumerate(zip(docs, encoded)):
        enc = enc + [tok.eos_id]
        toks.append(np.asarray(enc, dtype=np.int32))
        yrs.append(np.full(len(enc), d.year, dtype=np.int16))
        dix.append(np.full(len(enc), i, dtype=np.int32))
        ids.append(d.doc_id)
        taint.absorb(d.year, "text")
    if not toks:
        raise ValueError("no documents")
    return TokenStream(np.concatenate(toks), np.concatenate(yrs), np.concatenate(dix), ids, taint)


def docs_in(docs: list[Document], window: Window) -> list[Document]:
    return [d for d in docs if d.decision != "quarantine" and d.year is not None and window.contains(d.year)]


def split_docs(docs: list[Document], eval_frac: float = 0.15, seed: int = 0) -> tuple[list[Document], list[Document]]:
    """Split by *document* so the eval side is text the model never trained on."""
    items = sorted(docs, key=lambda d: d.doc_id)
    random.Random(seed).shuffle(items)
    n_eval = max(1, int(round(len(items) * eval_frac))) if len(items) > 1 else 0
    return items[n_eval:], items[:n_eval]


# ------------------------------------------------------------------------------- dedup
_TOKEN = re.compile(r"[a-z]+")
_P = (1 << 61) - 1


def minhash(text: str, num_perm: int = 64, shingle: int = 5, max_chars: int = 200_000, seed: int = 1) -> np.ndarray:
    words = _TOKEN.findall(text[:max_chars].lower())
    if len(words) < shingle:
        words = words + [""] * (shingle - len(words))
    hashes = np.array(
        sorted({zlib.crc32(" ".join(words[i : i + shingle]).encode()) for i in range(len(words) - shingle + 1)}),
        dtype=np.uint64,
    )
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _P, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _P, size=num_perm, dtype=np.uint64)
    # (a*x + b) mod p in uint64 overflow arithmetic is fine as a hash family for MinHash.
    hv = (hashes[None, :] * a[:, None] + b[:, None]) % np.uint64(_P)
    return hv.min(axis=1)


def near_duplicates(docs: list[Document], threshold: float = 0.6) -> list[tuple[int, int, float]]:
    sigs = np.stack([minhash(d.text) for d in docs])
    sim = (sigs[:, None, :] == sigs[None, :, :]).mean(axis=2)
    out = []
    n = len(docs)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                out.append((i, j, float(sim[i, j])))
    return out


def dedup_across_time(docs: list[Document], threshold: float = 0.6) -> tuple[list[Document], list[dict]]:
    """Keep the earliest copy of near-duplicate texts; report date conflicts."""
    live = [d for d in docs if d.decision != "quarantine"]
    drop: set[int] = set()
    notes = []
    for i, j, s in near_duplicates(live, threshold):
        a, b = live[i], live[j]
        early, late = (i, j) if (a.year or 0) <= (b.year or 0) else (j, i)
        drop.add(late)
        gap = abs((a.year or 0) - (b.year or 0))
        notes.append({"kept": live[early].doc_id, "dropped": live[late].doc_id, "similarity": round(s, 2),
                      "years": [live[early].year, live[late].year], "conflict": gap > 30})
    kept = [d for k, d in enumerate(live) if k not in drop]
    return kept, notes
