"""Prospective Influence: grade an idea by what learning it would do to the past model's reading of the future.

Let theta be the frozen model M_t and L_F its loss on a later window's books. Learning an
idea x for one small step moves theta by -eta * P g_x (g_x the gradient of the idea's loss,
P the optimizer's preconditioner). To first order the future loss changes by

    dL_F ~ -eta <g_F, P g_x>.

So the first-order value of an idea is its preconditioned inner product with the future
gradient g_F. This is the estimate TracIn (Pruthi et al. 2020), LESS (Xia et al. 2024) and
TrackStar (Chang et al. 2024) use to find training data that helps a target set. Here the
target set is the sealed future, and three corrections make the estimate a reward for foresight
rather than for fluent text:

1. Knowable subspace. A small model gets better at reading any text from almost any text.
   The directions that held-out past books, the recent trend and random past passages
   already supply are knowable at t. They span K = {g_past, g_trend, top principal
   directions of null-passage gradients}. The projection P_K' = I - QQ^T removes them, and
   what is left of g_F is the part of the future the past cannot teach. TrackStar's
   task-specific Hessian correction, which down-weights common gradient directions, plays
   the same role there.
2. Preconditioning and normalization. Gradients are whitened by a damped diagonal Fisher
   estimated on past text (Adam's sqrt(v) correction), then compared by cosine, which LESS
   and TrackStar both found necessary.
3. Calibration. Each score becomes a z-score against null ideas, which are past sentences
   of the same token length. A structural score also subtracts what shuffles of the idea's
   own words achieve (the Word-Salad control), with nulls treated the same way.

The future gradient is a mean over books, so the reward decomposes exactly over them:
cos(x, F) is built from per-book terms <x, g_d>. That gives attribution (which future books
an idea explains), split-half reliability (score against two disjoint halves of the books)
and doc-level bootstrap intervals at no extra cost.

All vectors live in a CountSketch of the whitened parameter gradient. The sketch is an
unbiased random projection: inner products survive, memory falls by about 20x.

The judge reads future text, so it carries a Taint to the last year it reads.
"""
from __future__ import annotations

import collections
import hashlib
import math
import random
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from ..clock import Taint, Window
from ..data.document import Document
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer

_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z]{4,}")


@dataclass
class PIConfig:
    params: str = "all"            # 'all' | 'noemb' (all but the tied embedding) | 'cartridge' | 'blocks' | 'head'
    sketch_dim: int = 1 << 17
    chunk_len: int = 96
    chunks_per_doc: int = 12
    fisher_chunks: int = 96
    fisher_damp: float = 1.0       # eps = damp * mean(sqrt(F)); whitening scale (sqrt(F) + eps)^-1/2
    whiten: bool = True
    null_rank: int = 8             # principal directions of null-passage gradients put in K
    n_null_basis: int = 64
    n_null_cal: int = 40
    n_shuffle: int = 4
    trend: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(repr(sorted(self.to_dict().items())).encode()).hexdigest()[:16]


@dataclass
class PIScore:
    idea: str
    n_tokens: int
    raw: list[float]               # cosine with each future window, no projection
    proj: list[float]              # cosine after removing the knowable subspace
    z_raw: list[float]
    z: list[float]                 # projected, null-calibrated
    z_struct: list[float]          # projected, minus own word-salad, null-calibrated
    z_placebo: float               # projected cosine with held-out past books, null-calibrated
    score: float = 0.0             # mean z over windows (the reward)
    score_struct: float = 0.0
    verdict: str = ""
    verdict_struct: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def council_verdict(z: list[float], z_past: float, thr: float = 2.0) -> str:
    if not z:
        return "no future windows"
    z1, zK = z[0], z[-1]
    if z_past >= thr and z_past >= max(z):
        return "restates the past"
    if max(z) < thr:
        return "no signal"
    if z1 >= thr and len(z) > 1 and zK < min(1.0, 0.5 * z1):
        return "fades (fad-like)"
    if z1 >= thr:
        return "durable"
    return "ahead of its time"


def sentences(docs: list[Document], max_chars: int = 400_000, lo: int = 60, hi: int = 400) -> list[str]:
    out = []
    for d in docs:
        out += [s.strip().replace("\n", " ") for s in _SENT.split(d.text[:max_chars]) if lo < len(s.strip()) < hi]
    return out


class CountSketch:
    """Random signed hashing of a long vector into m buckets; E[<Sa, Sb>] = <a, b>."""

    def __init__(self, n: int, m: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.idx = torch.randint(0, m, (n,), generator=g)
        self.sign = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1
        self.m = m

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.m).index_add_(0, self.idx, v * self.sign)


def _select(model: Chronoformer, which: str) -> list[torch.nn.Parameter]:
    if which == "head":
        return [model.head.weight]
    if which == "cartridge":
        return model.cartridge_parameters()
    named = list(model.named_parameters())
    if which == "all":
        return [p for _, p in named]
    if which == "noemb":
        return [p for n, p in named if not (n.startswith("emb.") or n.startswith("head."))]
    if which == "blocks":
        return [p for n, p in named if n.startswith("blocks.") and ".mem." not in n]
    raise ValueError(which)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm() + 1e-12))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def auc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count half (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


@dataclass
class Feat:
    """What the judge keeps of one text: its gradient's dot products with every future book, and norms.

    Any target built from a subset of the books (all of them, a split half, a bootstrap draw) is
    a mean of book vectors, so cosines against it follow exactly from these numbers.
    """
    n_tokens: int
    raw: list[np.ndarray]           # per window: <v, g_d> for each book d
    proj: list[np.ndarray]          # per window: <Pv, Pg_d>
    nv: float
    npv: float
    plc: float                      # <Pv, placebo>
    shuffles: list["Feat"] = field(default_factory=list)


class ProspectiveInfluence:
    """The judge. Built once per base year; scoring an idea costs 1 + n_shuffle backward passes."""

    def __init__(self, model: Chronoformer, tok: PeriodTokenizer, cutoff: int, past_target: list[Document],
                 past_null: list[Document], past_probe: list[Document], future_windows: list[Window],
                 future_docs: list[list[Document]], cfg: PIConfig | None = None, log=print):
        self.m, self.tok, self.cutoff = model, tok, cutoff
        self.cfg = cfg = cfg or PIConfig()
        self.log = log
        self.m.eval()
        self.params = _select(model, cfg.params)
        self.n_params = sum(p.numel() for p in self.params)
        self.sketch = CountSketch(self.n_params, cfg.sketch_dim, cfg.seed)
        self.windows = future_windows
        for w, docs in zip(future_windows, future_docs):
            for d in docs:
                if d.year is None or not (w.start < d.year <= w.end) or d.year <= cutoff:
                    raise ValueError(f"{d.doc_id} ({d.year}) is not in {w}")
        self.taint = Taint().absorb(max(w.end for w in future_windows), f"PI judge@{cutoff}: reads future books")

        # 1. whitening from a damped diagonal Fisher on past text
        self.scale = torch.ones(self.n_params)
        if cfg.whiten:
            ch = self._doc_chunks(past_target, cfg.fisher_chunks // max(1, len(past_target)) + 1, salt="fisher")
            sq = torch.zeros(self.n_params)
            for i in range(len(ch)):
                g = self._flat_grad(ch[i : i + 1])
                sq += g * g
            rms = (sq / len(ch)).sqrt()
            self.scale = (rms + cfg.fisher_damp * rms.mean()).rsqrt()

        # 2. per-book future sketches
        self.docs = [list(ds) for ds in future_docs]
        self.G = [torch.stack([self._doc_vec(d) for d in ds]) for ds in self.docs]
        self.log(f"   PI: {self.n_params:,} params ({cfg.params}), books per window "
                 f"{[len(ds) for ds in self.docs]}, sketch {cfg.sketch_dim}")

        # 3. knowable subspace: held-out past, trend, null passages
        P = torch.stack([self._doc_vec(d) for d in past_target])
        basis = [P.mean(0)]
        yrs = np.array([d.year for d in past_target])
        if cfg.trend and len(past_target) >= 4:
            recent = yrs >= np.median(yrs)
            basis.append(P[torch.as_tensor(recent)].mean(0) - P[torch.as_tensor(~recent)].mean(0))
        pool = sentences(past_null)
        random.Random(cfg.seed + 11).shuffle(pool)
        half = len(pool) // 2
        self.null_basis_pool, self.null_cal_pool = pool[:half], pool[half:]
        if cfg.null_rank > 0:
            rng = random.Random(cfg.seed + 12)
            N = torch.stack([self.vec(self._passage(rng, self.null_basis_pool, 48)) for _ in range(cfg.n_null_basis)])
            N = N - N.mean(0, keepdim=True)
            _, _, Vh = torch.linalg.svd(N, full_matrices=False)
            basis += list(Vh[: cfg.null_rank])
        Q, _ = torch.linalg.qr(torch.stack(basis).T)
        self.Q = Q                                                  # (m, k)
        self.PG = [G - (G @ Q) @ Q.T for G in self.G]
        self.K_raw = [(G @ G.T).numpy().astype(np.float64) for G in self.G]
        self.K_proj = [(PG @ PG.T).numpy().astype(np.float64) for PG in self.PG]
        self.doc_norm = [np.sqrt(np.diag(K)) for K in self.K_proj]
        self.placebo = self._proj(torch.stack([self._doc_vec(d) for d in past_probe]).mean(0))
        self.placebo_norm = float(self.placebo.norm())
        self.past_probe = past_probe
        self.subset: list[np.ndarray] | None = None
        self._feat_cache: dict[tuple, Feat] = {}
        self._null_feats: dict[int, list[Feat]] = {}

    # ------------------------------------------------------------------ gradients
    def _flat_grad(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient of the mean token NLL of sequences x (B, L+1) w.r.t. the selected parameters."""
        if self.cfg.params == "head":
            return self._head_grad(x)
        for p in self.m.parameters():
            p.requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
        with torch.enable_grad():
            loss = self.m(x[:, :-1], x[:, 1:])
            grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        for p in self.params:
            p.requires_grad_(False)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                          for g, p in zip(grads, self.params)])

    @torch.no_grad()
    def _head_grad(self, x: torch.Tensor) -> torch.Tensor:
        """Output-layer gradient only, sum_t (p_t - e_y_t) h_t^T / T: which words should become likelier where."""
        m = self.m
        h = m.emb(x[:, :-1])
        for b in m.blocks:
            h = b(h, m.cos, m.sin)
        h = m.norm(h)
        p = torch.softmax(m.head(h), dim=-1)
        p.scatter_add_(-1, x[:, 1:, None], -torch.ones_like(x[:, 1:, None], dtype=p.dtype))
        g = torch.einsum("btv,btd->vd", p, h) / (x.shape[0] * (x.shape[1] - 1))
        return g.reshape(-1)

    def vec(self, ids: list[int]) -> torch.Tensor:
        """Whitened, sketched gradient of a text stated on its own (after the separator)."""
        x = torch.tensor([[self.tok.sep_id] + list(ids)])
        return self.sketch(self._flat_grad(x) * self.scale)

    def _doc_chunks(self, docs: list[Document], k: int, salt: str = "") -> torch.Tensor:
        L = self.cfg.chunk_len + 1
        out = []
        for d in docs:
            h = int(hashlib.md5(f"{d.doc_id}|{salt}|{self.cfg.seed}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(h)
            text = d.text
            tries = got = 0
            while got < k and tries < 6 * k:
                tries += 1
                o = int(rng.integers(0, max(1, len(text) - 1600)))
                ids = self.tok.encode(text[o : o + 1600])[1 : L + 1]   # drop a possibly cut first token
                if len(ids) == L:
                    out.append(ids)
                    got += 1
        return torch.tensor(out, dtype=torch.long)

    def _doc_vec(self, d: Document) -> torch.Tensor:
        ch = self._doc_chunks([d], self.cfg.chunks_per_doc)
        return self.sketch(self._flat_grad(ch) * self.scale)

    def _proj(self, v: torch.Tensor) -> torch.Tensor:
        return v - self.Q @ (self.Q.T @ v)

    # ------------------------------------------------------------------ features
    def _feat1(self, ids: list[int]) -> Feat:
        v = self.vec(ids)
        pv = self._proj(v)
        return Feat(len(ids), [(G @ v).numpy().astype(np.float64) for G in self.G],
                    [(PG @ pv).numpy().astype(np.float64) for PG in self.PG],
                    float(v.norm()), float(pv.norm()), float(pv @ self.placebo))

    def feat(self, ids: list[int], shuffles: bool = True) -> Feat:
        key = (tuple(ids), shuffles)
        if key not in self._feat_cache:
            f = self._feat1(ids)
            if shuffles and self.cfg.n_shuffle:
                f.shuffles = [self._feat1(s) for s in self._shuffles(ids)]
            self._feat_cache[key] = f
        return self._feat_cache[key]

    # ------------------------------------------------------------------ targets
    def set_subset(self, subset: list[np.ndarray] | None) -> None:
        """Score against a subset of the future books per window (split halves, bootstrap); None = all."""
        self.subset = subset

    def split_halves(self, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
        rng = np.random.default_rng(seed)
        a, b = [], []
        for G in self.G:
            perm = rng.permutation(len(G))
            a.append(np.sort(perm[: len(G) // 2]))
            b.append(np.sort(perm[len(G) // 2 :]))
        return a, b

    def _idx(self, w: int) -> np.ndarray:
        return np.arange(len(self.G[w])) if self.subset is None else np.asarray(self.subset[w])

    def _cos(self, f: Feat) -> tuple[np.ndarray, np.ndarray, float]:
        raw, proj = [], []
        for w in range(len(self.G)):
            S = self._idx(w)
            n_raw = math.sqrt(max(self.K_raw[w][np.ix_(S, S)].sum(), 1e-30)) / len(S)
            n_proj = math.sqrt(max(self.K_proj[w][np.ix_(S, S)].sum(), 1e-30)) / len(S)
            raw.append(f.raw[w][S].mean() / (f.nv * n_raw + 1e-30))
            proj.append(f.proj[w][S].mean() / (f.npv * n_proj + 1e-30))
        return np.array(raw), np.array(proj), f.plc / (f.npv * self.placebo_norm + 1e-30)

    def _stats(self, f: Feat) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        raw, proj, plc = self._cos(f)
        if f.shuffles:
            struct = proj - np.mean([self._cos(s)[1] for s in f.shuffles], axis=0)
        else:
            struct = np.zeros_like(proj)
        return raw, proj, plc, struct

    # ------------------------------------------------------------------ scoring primitives
    def _passage(self, rng: random.Random, pool: list[str], n: int) -> list[int]:
        ids = self.tok.encode(rng.choice(pool))
        while len(ids) < n:
            ids += self.tok.encode(" " + rng.choice(pool))
        return ids[:n]

    def _shuffles(self, ids: list[int]) -> list[list[int]]:
        words = self.tok.decode(ids).split()
        out = []
        for k in range(self.cfg.n_shuffle):
            w = list(words)
            random.Random(9000 + k).shuffle(w)
            out.append(self.tok.encode(" ".join(w))[: len(ids)])
        return out

    def _nulls(self, n_tokens: int) -> list[Feat]:
        key = max(8, round(n_tokens / 8) * 8)
        if key not in self._null_feats:
            rng = random.Random(1000 + key)
            self._null_feats[key] = [self.feat(self._passage(rng, self.null_cal_pool, key))
                                     for _ in range(self.cfg.n_null_cal)]
        return self._null_feats[key]

    def null_stats(self, n_tokens: int) -> tuple[np.ndarray, ...]:
        F = [self._stats(f) for f in self._nulls(n_tokens)]
        stats = tuple(np.array(x) for x in zip(*F))   # raw (n,W), proj (n,W), placebo (n,), struct (n,W)
        return tuple(v for s in stats for v in (s.mean(0), s.std(0) + 1e-9))

    def idea_ids(self, idea: str, max_tokens: int = 160) -> list[int]:
        return self.tok.encode(idea.strip())[:max_tokens]

    def score(self, idea: str) -> PIScore:
        ids = self.idea_ids(idea)
        raw, proj, plc, struct = self._stats(self.feat(ids))
        mr, sr, mp, sp, mpl, spl, ms, ss = self.null_stats(len(ids))
        z_raw = (raw - mr) / sr
        z = (proj - mp) / sp
        zs = (struct - ms) / ss
        zpl = float((plc - mpl) / spl)
        out = PIScore(idea=idea, n_tokens=len(ids), raw=raw.tolist(), proj=proj.tolist(), z_raw=z_raw.tolist(),
                      z=z.tolist(), z_struct=zs.tolist(), z_placebo=zpl, score=float(z.mean()),
                      score_struct=float(zs.mean()))
        out.verdict = council_verdict(out.z, zpl)
        out.verdict_struct = council_verdict(out.z_struct, zpl)
        return out

    # ------------------------------------------------------------------ stance
    def contrast(self, idea: str, negation: str) -> dict:
        """Stance contrast: the future books against the claim vector P(g_idea - g_negation).

        An idea and its negation share their topic, so what the future gains from merely talking
        about the topic cancels in the difference; what is left is the direction in which asserting
        the idea, rather than its contrary, would move the model. The score is that direction's
        cosine with each window's mean future book (after the same whitening and projection as the
        plain score); `drift` subtracts its cosine with the past placebo books, so an idea the past
        already agreed with does not count as foresight.
        """
        a, b = self.idea_ids(idea), self.idea_ids(negation)
        d = self.vec(a) - self.vec(b)
        pd = self._proj(d)
        f = Feat(len(a), [(G @ d).numpy().astype(np.float64) for G in self.G],
                 [(PG @ pd).numpy().astype(np.float64) for PG in self.PG],
                 float(d.norm()), float(pd.norm()), float(pd @ self.placebo))
        raw, proj, plc = self._cos(f)
        return {"raw": raw.tolist(), "proj": proj.tolist(), "placebo": float(plc), "score": float(proj.mean()),
                "drift": float(proj.mean() - plc)}

    # ------------------------------------------------------------------ attribution
    def attribution(self, idea: str, structural: bool = False) -> list[np.ndarray]:
        """Per-book term of the idea's score: cosine of the projected idea gradient with each projected book."""
        f = self.feat(self.idea_ids(idea))
        out = []
        for w in range(len(self.G)):
            c = f.proj[w] / (f.npv * self.doc_norm[w] + 1e-30)
            if structural and f.shuffles:
                c = c - np.mean([s.proj[w] / (s.npv * self.doc_norm[w] + 1e-30) for s in f.shuffles], axis=0)
            out.append(c)
        return out

    def footprint(self, pattern: str) -> list[np.ndarray]:
        rx = re.compile(pattern, re.IGNORECASE)
        return [np.array([bool(rx.search(d.text)) for d in ds]) for ds in self.docs]

    @staticmethod
    def footprint_auc(contrib: list[np.ndarray], mask: list[np.ndarray]) -> float:
        """AUC of the footprint books against the other books, pooled over windows by within-window rank."""
        pos, neg = [], []
        for c, m in zip(contrib, mask):
            r = c.argsort().argsort() / max(1, len(c) - 1)
            pos += list(r[m])
            neg += list(r[~m])
        return auc(pos, neg)

    def null_texts(self, n: int, n_tokens: int = 40, seed: int = 5) -> list[str]:
        rng = random.Random(seed)
        return [self.tok.decode(self._passage(rng, self.null_cal_pool, n_tokens)) for _ in range(n)]


# ---------------------------------------------------------------------------- baselines
class LexicalFuture:
    """Blind lexical baseline: how much more often the idea's words occur in the future books than the past ones.

    It uses the same future books as the judge, but no model, so whatever it achieves is word
    statistics alone (the 'blind baseline' of Das, Zhang and Tramer 2024).
    """

    def __init__(self, past_docs: list[Document], future_docs: list[Document], max_chars: int = 600_000):
        def freq(docs):
            c = collections.Counter()
            for d in docs:
                c.update(_WORD.findall(d.text[:max_chars].lower()))
            return c, sum(c.values()) or 1

        self.cp, self.np_ = freq(past_docs)
        self.cf, self.nf = freq(future_docs)

    def score(self, text: str) -> float:
        ws = _WORD.findall(text.lower())
        if not ws:
            return 0.0
        return float(np.mean([math.log(((self.cf.get(w, 0) + 1) / self.nf) / ((self.cp.get(w, 0) + 1) / self.np_))
                              for w in ws]))


def bootstrap_auc(pos, neg, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    vals = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def perm_test_auc(pos, neg, n: int = 20000, seed: int = 0) -> float:
    """One-sided Monte Carlo permutation p-value for AUC(pos > neg)."""
    rng = np.random.default_rng(seed)
    pool = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    k = len(pos)
    obs = auc(pos, neg)
    hits = 0
    for _ in range(n):
        p = rng.permutation(pool)
        hits += auc(p[:k], p[k:]) >= obs - 1e-12
    return (hits + 1) / (n + 1)


@dataclass
class Prereg:
    """A frozen record of what will be tested, written before any confirmatory scoring."""
    panel_sha256: str
    config: dict
    config_digest: str
    hypotheses: list[str] = field(default_factory=list)
    created: str = ""
