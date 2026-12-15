"""Delta Maps: what did a decade teach the model?

For held-out text from the window (t, t+D], compare per-token surprise under the
model frozen at t and the model that read the window (its cartridge for t+D):

    delta(token) = max(0, nll_t(token) - nll_{t+D}(token))

Held-out matters: on text it trained on, the later model has memorised everything and
every token would light up. On unseen text of the same decade, delta isolates
knowledge that generalises: the new words, names, phrasings and claims of the decade.
Delta Maps serve three purposes: an interpretability readout ('what the 1860s
learned'), the weights of the foresight reward (pay for bits that matter), and a
surprise matrix across all cartridge/era pairs.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import torch

from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer

LN2 = math.log(2)


@torch.no_grad()
def chunk_nll(model: Chronoformer, chunks: torch.Tensor, prefix: list[int] | None = None, batch: int = 32) -> torch.Tensor:
    """NLL (nats) of chunk[:, 1:] given chunk[:, :-1], optionally after a shared prefix. Shape (N, L)."""
    model.eval()
    out = []
    P = len(prefix) if prefix else 0
    pre = torch.tensor(prefix, dtype=torch.long) if prefix else None
    for i in range(0, len(chunks), batch):
        c = chunks[i : i + batch]
        if pre is not None:
            seq = torch.cat([pre.expand(len(c), P), c], dim=1)
        else:
            seq = c
        nll = model.token_nll(seq[:, :-1], seq[:, 1:])
        out.append(nll[:, P:] if P else nll)  # targets c[1:] start at index P
    return torch.cat(out)


@dataclass
class DeltaMap:
    chunks: torch.Tensor      # (N, L+1)
    nll_before: torch.Tensor  # (N, L)
    nll_after: torch.Tensor   # (N, L)

    @property
    def delta(self) -> torch.Tensor:
        return (self.nll_before - self.nll_after).clamp_min(0)

    def weights(self, floor: float = 0.05) -> torch.Tensor:
        """Normalised so the mean weight is 1. A small floor keeps every token in play."""
        d = self.delta
        w = d / (d.mean() + 1e-9)
        return floor + (1 - floor) * w

    def summary(self) -> dict:
        return {"bits_per_token_before": float(self.nll_before.mean() / LN2),
                "bits_per_token_after": float(self.nll_after.mean() / LN2),
                "bits_learned_per_token": float(self.delta.mean() / LN2)}


def delta_map(m_before: Chronoformer, m_after: Chronoformer, chunks: torch.Tensor) -> DeltaMap:
    return DeltaMap(chunks, chunk_nll(m_before, chunks), chunk_nll(m_after, chunks))


def learned_words(dm: DeltaMap, tok: PeriodTokenizer, top: int = 25, min_count: int = 3, min_len: int = 4,
                  min_ratio: float = 4.0) -> list[dict]:
    """Words whose surprise dropped the most once the decade was read.

    Ranked by *excess* bits: the drop beyond what an average token gained (the era also makes
    the model a little better at everything). Excess alone still lets frequent function words
    in ("have", "been", "that": tiny gains, many occurrences), so a word must also have lost at
    least `min_ratio` times the surprise of an average token, per occurrence.
    """
    tot = collections.defaultdict(float)
    ntok = collections.Counter()
    cnt = collections.Counter()
    delta = dm.delta / LN2
    base = float(delta.mean())
    for n in range(len(dm.chunks)):
        tgt = dm.chunks[n, 1:].tolist()
        for s, e, w in tok.words(tgt):
            if len(w) < min_len:
                continue
            tot[w] += float(delta[n, s:e].sum())
            ntok[w] += e - s
            cnt[w] += 1
    rows = [{"word": w, "bits_total": tot[w], "bits_excess": tot[w] - base * ntok[w], "bits_mean": tot[w] / cnt[w],
             "count": cnt[w]} for w in tot if cnt[w] >= min_count and tot[w] / cnt[w] >= min_ratio * base]
    rows.sort(key=lambda r: -r["bits_excess"])
    return rows[:top]


def surprise_matrix(models: dict[int, Chronoformer], chunks_by_era: dict[int, torch.Tensor]) -> dict:
    """Mean bits/token of every cartridge on every era's held-out text."""
    out = {}
    for cy, m in models.items():
        out[cy] = {ey: float(chunk_nll(m, ch).mean() / LN2) for ey, ch in chunks_by_era.items()}
    return out
