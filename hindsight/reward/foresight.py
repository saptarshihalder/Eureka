"""Foresight Alpha and the Council of Future Selves.

The original reward was 'how much an idea helps a frozen copy of the model predict the
next decade's papers'. That has three holes, and each fix below closes one.

1. Consensus is already priced in. The frozen model M_t is the market: it already
   expects whatever the past implies. Only genuinely new information lowers its
   surprise on the future, so the raw gain already ignores consensus. But generic
   priming ('science, experiment, observation') lowers surprise everywhere, so:
   - Null control: subtract the gain of random past passages of the same length.
   - Placebo past: the same idea scored on the decade *before* t. An idea that helps
     read the past as much as the future is restating the past or priming words.
     alpha = lift_future - max(0, lift_past)
   - Delta weighting: tokens count in proportion to how much the decade taught the
     model (the Delta Map), so the reward pays for the bits that changed.

2. The next decade rewards fashion. The 1890s were full of ether papers. So the
   Council of Future Selves scores the idea on several later windows, weighting each
   window's tokens by what *that* era learned. A fad lifts the next window and fades
   after it. A durable discovery keeps lifting. An idea ahead of its time (Mendel)
   lifts late windows only and earns hindsight credit: sum_k gamma^k lift_k.

3. Small models are poor in-context learners. So the Implant Probe writes the idea
   into a cloned cartridge with a few gradient steps, then measures surprise on the
   future, against the same procedure applied to null passages.

4. Word lists game it. Our first CPU run showed that a bag of trending words (the
   trend-follower baseline) out-scored every real discovery: the gain was lexical
   priming, not a claim. So the Word-Salad control scores each idea against shuffles
   of its own words: structural lift = gain(idea) - mean gain(shuffled idea). A word
   list loses nothing when shuffled and earns ~0; a claim earns credit only for what
   its order (its assertion) adds. Nulls get the same treatment, so the structural
   z-score has its own calibrated spread.

Every judge carries a Taint (the last year it reads), so anything trained against it
inherits the taint and cannot then be tested on those years.
"""
from __future__ import annotations

import collections
import math
import random
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from ..clock import Taint, Window
from ..data.document import Document
from ..data.shards import build_stream
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer
from .delta_map import LN2, chunk_nll, delta_map


@dataclass
class Horizon:
    window: Window
    docs: list[Document]
    chunks: torch.Tensor
    weights: torch.Tensor
    base_nll: torch.Tensor  # nll under M_t with the neutral prefix


@dataclass
class ForesightScore:
    idea: str
    n_tokens: int
    bits_idea: float
    lift_future: list[float]
    z_future: list[float]
    lift_past: float
    z_past: float
    alpha: float
    hindsight: float
    verdict: str
    lift_future_unweighted: float = 0.0
    method: str = "in-context"
    lift_struct: list[float] = field(default_factory=list)   # word-salad controlled, per horizon
    z_struct: list[float] = field(default_factory=list)
    lift_struct_past: float = 0.0
    z_struct_past: float = 0.0
    alpha_struct: float = 0.0
    verdict_struct: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def council_verdict(z_future: list[float], z_past: float, thr: float = 2.0) -> str:
    if not z_future:
        return "no future windows"
    z1, zK = z_future[0], z_future[-1]
    if z_past >= thr and z_past >= z1:
        return "restates the past"
    if max(z_future) < thr:
        return "no signal"
    if z1 >= thr and len(z_future) > 1 and zK < min(1.0, 0.5 * z1):
        return "fades (fad-like)"
    if z1 >= thr:
        return "durable"
    return "ahead of its time"


def _sample_chunks(docs: list[Document], tok: PeriodTokenizer, length: int, n: int, seed: int) -> torch.Tensor:
    stream = build_stream(docs, tok)
    return stream.chunks(length, max_chunks=n, seed=seed)


class ForesightJudge:
    """Grades ideas proposed by a model frozen at `cutoff` against the real future."""

    def __init__(self, model_t: Chronoformer, tok: PeriodTokenizer, cutoff: int, past: Horizon,
                 futures: list[Horizon], null_pool: list[str], gamma: float = 0.7, n_null: int = 8,
                 council: list[Chronoformer] | None = None, prev_model: Chronoformer | None = None,
                 chunk_len: int = 96, n_chunks: int = 48, seed: int = 0, n_shuffle: int = 2):
        self.m = model_t
        self.tok = tok
        self.cutoff = cutoff
        self.past = past
        self.futures = futures
        self.null_pool = null_pool
        self.gamma = gamma
        self.n_null = n_null
        self.council = council or []
        self.prev_model = prev_model
        self.chunk_len, self.n_chunks, self.seed = chunk_len, n_chunks, seed
        self.n_shuffle = n_shuffle
        self._null_cache: dict[tuple[int, int], tuple[float, float, float, float]] = {}
        self.taint = Taint().absorb(max(h.window.end for h in futures), f"judge@{cutoff}:reads future text")

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, model_t: Chronoformer, council: list[Chronoformer], prev_model: Chronoformer | None,
              tok: PeriodTokenizer, cutoff: int, past_window: Window, past_docs: list[Document],
              future_windows: list[Window], future_docs: list[list[Document]], **kw) -> "ForesightJudge":
        chunk_len = kw.get("chunk_len", 96)
        n_chunks = kw.get("n_chunks", 48)
        seed = kw.get("seed", 0)
        sep = [tok.sep_id]

        def horizon(win, docs, after_model, before_model, s):
            ch = _sample_chunks(docs, tok, chunk_len, n_chunks, s)
            if after_model is not None and before_model is not None:
                w = delta_map(before_model, after_model, ch).weights()
            else:
                w = torch.ones(len(ch), chunk_len)
            return Horizon(win, docs, ch, w, chunk_nll(model_t, ch, prefix=sep))

        past = horizon(past_window, past_docs, model_t, prev_model, seed + 1)
        futures = [horizon(w, d, m, model_t, seed + 2 + i)
                   for i, (w, d, m) in enumerate(zip(future_windows, future_docs, council))]
        # null ideas: sentences from the past, the model's own era
        sents = []
        for d in past_docs:
            sents += [s.strip().replace("\n", " ") for s in re.split(r"(?<=[.!?])\s+", d.text[:200_000])
                      if 60 < len(s.strip()) < 400]
        random.Random(seed).shuffle(sents)
        return cls(model_t, tok, cutoff, past, futures, sents[:2000], council=council, prev_model=prev_model, **kw)

    def ablate(self, pattern: str) -> "ForesightJudge":
        """Counterfactual future: drop every future document matching `pattern` ("Erase Darwin")."""
        rx = re.compile(pattern, re.IGNORECASE)
        fut_docs = [[d for d in h.docs if not rx.search(d.text)] for h in self.futures]
        return ForesightJudge.build(self.m, self.council, self.prev_model, self.tok, self.cutoff, self.past.window,
                                    self.past.docs, [h.window for h in self.futures], fut_docs, gamma=self.gamma,
                                    n_null=self.n_null, chunk_len=self.chunk_len, n_chunks=self.n_chunks,
                                    seed=self.seed, n_shuffle=self.n_shuffle)

    # ------------------------------------------------------------------ primitives
    def idea_ids(self, idea: str, max_tokens: int = 120) -> list[int]:
        return self.tok.encode(idea.strip())[:max_tokens]

    @torch.no_grad()
    def description_bits(self, idea: str) -> float:
        """Bits to state the idea under the past model's own prior (MDL cost)."""
        ids = [self.tok.sep_id] + self.idea_ids(idea)
        x = torch.tensor([ids])
        return float(self.m.token_nll(x[:, :-1], x[:, 1:]).sum() / LN2)

    def _gain(self, model: Chronoformer, prefix_ids: list[int], h: Horizon, weighted: bool = True) -> float:
        nll = chunk_nll(model, h.chunks, prefix=prefix_ids + [self.tok.sep_id])
        diff = h.base_nll - nll
        w = h.weights if weighted else torch.ones_like(diff)
        return float((w * diff).sum() / w.sum() / LN2)

    def _shuffles(self, ids: list[int]) -> list[list[int]]:
        """Word-salad controls: the idea's own words in random orders, same token budget."""
        words = self.tok.decode(ids).split()
        out = []
        for k in range(self.n_shuffle):
            w = list(words)
            random.Random(9000 + k).shuffle(w)
            out.append(self.tok.encode(" ".join(w))[: len(ids)])
        return out

    def _gains(self, ids: list[int], h: Horizon) -> tuple[float, float]:
        """(raw gain, structural gain = raw - mean gain of word-salad shuffles)."""
        g = self._gain(self.m, ids, h)
        if self.n_shuffle <= 0:
            return g, g
        gs = [self._gain(self.m, s, h) for s in self._shuffles(ids)]
        return g, g - float(np.mean(gs))

    def _null_stats(self, n_tokens: int, hi: int) -> tuple[float, float, float, float]:
        """Mean and spread of raw and structural gains of random past passages of this length."""
        key = (hi, max(8, round(n_tokens / 8) * 8))
        if key in self._null_cache:
            return self._null_cache[key]
        h = self.futures[hi] if hi >= 0 else self.past
        rng = random.Random(1000 + key[1])
        raw, struct = [], []
        for _ in range(self.n_null):
            ids = self.tok.encode(rng.choice(self.null_pool))
            while len(ids) < key[1]:
                ids += self.tok.encode(" " + rng.choice(self.null_pool))
            g, gs = self._gains(ids[: key[1]], h)
            raw.append(g)
            struct.append(gs)
        stats = (float(np.mean(raw)), float(np.std(raw) + 1e-4), float(np.mean(struct)), float(np.std(struct) + 1e-4))
        self._null_cache[key] = stats
        return stats

    # ------------------------------------------------------------------ scoring
    def score(self, idea: str) -> ForesightScore:
        ids = self.idea_ids(idea)
        lifts, zs, sl, sz = [], [], [], []
        for k, h in enumerate(self.futures):
            mu, sd, mus, sds = self._null_stats(len(ids), k)
            g, gs = self._gains(ids, h)
            lifts.append(g - mu)
            zs.append((g - mu) / sd)
            sl.append(gs - mus)
            sz.append((gs - mus) / sds)
        mu, sd, mus, sds = self._null_stats(len(ids), -1)
        g, gs = self._gains(ids, self.past)
        lp, zp = g - mu, (g - mu) / sd
        unweighted = self._gain(self.m, ids, self.futures[0], weighted=False) if self.futures else 0.0
        out = self._assemble(idea, ids, lifts, zs, lp, zp, "in-context", unweighted)
        if self.n_shuffle > 0:
            out.lift_struct, out.z_struct = sl, sz
            out.lift_struct_past, out.z_struct_past = gs - mus, (gs - mus) / sds
            out.alpha_struct = (sl[0] if sl else 0.0) - max(0.0, out.lift_struct_past)
            out.verdict_struct = council_verdict(sz, out.z_struct_past)
        return out

    def _assemble(self, idea, ids, lifts, zs, lp, zp, method, unweighted=0.0) -> ForesightScore:
        alpha = (lifts[0] if lifts else 0.0) - max(0.0, lp)
        hind = sum(self.gamma ** k * l for k, l in enumerate(lifts)) - max(0.0, lp)
        return ForesightScore(idea=idea, n_tokens=len(ids), bits_idea=self.description_bits(idea), lift_future=lifts,
                              z_future=zs, lift_past=lp, z_past=zp, alpha=alpha, hindsight=hind,
                              verdict=council_verdict(zs, zp), lift_future_unweighted=unweighted, method=method)

    # ------------------------------------------------------------------ implant probe
    def _implant(self, ids: list[int], steps: int, lr: float, seq: int = 64, batch: int = 8) -> Chronoformer:
        m = self.m.clone()
        params = m.set_trainable("cartridge")
        opt = torch.optim.Adam(params, lr=lr)
        tiled = (ids * (seq // max(1, len(ids)) + 2))[: seq + 1]
        x = torch.tensor([tiled] * batch)
        m.train()
        for _ in range(steps):
            loss = m(x[:, :-1], x[:, 1:])
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        m.eval()
        return m

    def _implant_gain(self, implanted: Chronoformer, h: Horizon) -> float:
        nll = chunk_nll(implanted, h.chunks, prefix=[self.tok.sep_id])
        return float((h.weights * (h.base_nll - nll)).sum() / h.weights.sum() / LN2)

    def implant_score(self, idea: str, steps: int = 12, lr: float = 2e-3, n_null: int = 4) -> ForesightScore:
        ids = self.idea_ids(idea)
        windows = list(self.futures) + [self.past]
        m = self._implant(ids, steps, lr)
        raw = [self._implant_gain(m, h) for h in windows]
        rng = random.Random(77)
        nulls = []
        for _ in range(n_null):
            nid = self.tok.encode(rng.choice(self.null_pool))
            while len(nid) < len(ids):
                nid += self.tok.encode(" " + rng.choice(self.null_pool))
            mn = self._implant(nid[: len(ids)], steps, lr)
            nulls.append([self._implant_gain(mn, h) for h in windows])
        nulls = np.array(nulls)
        mu, sd = nulls.mean(0), nulls.std(0) + 1e-4
        lifts = [raw[k] - mu[k] for k in range(len(self.futures))]
        zs = [lifts[k] / sd[k] for k in range(len(self.futures))]
        lp = raw[-1] - mu[-1]
        return self._assemble(idea, ids, lifts, zs, lp, lp / sd[-1], "implant")


# ---------------------------------------------------------------------------- baselines
_WORDS = re.compile(r"[a-z]{4,}")


def trend_follower_idea(older: list[Document], recent: list[Document], k: int = 18, min_count: int = 20) -> str:
    """The momentum baseline: words rising fastest from the previous window to the latest.

    If a discovery model cannot beat 'whatever is trending', it has learned fashion.
    """
    def freq(docs):
        c = collections.Counter()
        for d in docs:
            c.update(_WORDS.findall(d.text.lower()))
        n = sum(c.values()) or 1
        return c, n

    co, no = freq(older)
    cr, nr = freq(recent)
    rows = []
    for w, c in cr.items():
        if c < min_count:
            continue
        rows.append((math.log((c / nr) / ((co.get(w, 0) + 1) / no)), w))
    rows.sort(reverse=True)
    words = [w for _, w in rows[:k]]
    return "In the coming years men of science will be occupied above all with " + ", ".join(words) + "."
