"""The Reasoner's law head: reads a data table, writes candidate laws.

A small set-to-sequence transformer (in the spirit of neural symbolic regression,
e.g. Biggio et al., 2021): a permutation-invariant encoder over measured points, and a
grammar-constrained decoder that emits prefix-notation laws with placeholder constants.
Trained only in the Microverse. It never sees a human sentence, so it cannot leak
history. It only has to make good guesses: fitting, snapping, MDL and the Era Lab's
extrapolation test decide which guess is right. A cheap proposer sampled many times
plus a strict verifier is the small-model advantage.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .expr import ARITY, TOKENS, VARS, Expr, canonical_ok

VOCAB = ["<pad>", "<bos>", "<eos>"] + list(TOKENS)
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, EOS = 0, 1, 2
MAX_VARS = 3
MAX_LEN = 16
MAX_POINTS = 48
N_FEAT = (MAX_VARS + 1) * 4 + MAX_VARS


def encode_table(X: np.ndarray, y: np.ndarray, max_points: int = MAX_POINTS) -> tuple[np.ndarray, np.ndarray]:
    n_vars, n = X.shape
    if n > max_points:
        keep = np.linspace(0, n - 1, max_points).astype(int)
        X, y, n = X[:, keep], y[keep], max_points
    feats = np.zeros((max_points, N_FEAT), dtype=np.float32)
    cols = [X[j] for j in range(n_vars)] + [np.zeros(n)] * (MAX_VARS - n_vars) + [y]
    for c, col in enumerate(cols):
        if c < MAX_VARS and c >= n_vars:
            continue
        m = np.abs(col).max() + 1e-30
        with np.errstate(all="ignore"):
            lg = np.clip(np.log10(np.abs(col) + 1e-30), -10, 10) / 5
        isint = float(np.all(np.abs(col - np.round(col)) < 1e-9))
        feats[:n, 4 * c : 4 * c + 4] = np.stack([np.sign(col), lg, col / m, np.full(n, isint)], 1)
    feats[:n, (MAX_VARS + 1) * 4 : (MAX_VARS + 1) * 4 + n_vars] = 1.0
    mask = np.zeros(max_points, dtype=bool)
    mask[:n] = True
    return feats, mask


def encode_target(expr: Expr) -> list[int]:
    return [BOS] + [TOK2ID[t] for t in expr.tokens] + [EOS]


class LawProposer(nn.Module):
    def __init__(self, d: int = 128, enc_layers: int = 2, dec_layers: int = 3, heads: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_FEAT, d), nn.GELU(), nn.Linear(d, d))
        el = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, enc_layers, enable_nested_tensor=False)
        self.tok = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(MAX_LEN + 2, d)
        dl = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dl, dec_layers)
        self.out = nn.Linear(d, len(VOCAB))

    def encode(self, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.enc(self.inp(pts), src_key_padding_mask=~mask)

    def decode(self, mem: torch.Tensor, mask: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        T = tgt.shape[1]
        h = self.tok(tgt) + self.pos(torch.arange(T))
        causal = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        return self.out(self.dec(h, mem, tgt_mask=causal, memory_key_padding_mask=~mask))

    def forward(self, pts, mask, tgt_in):
        return self.decode(self.encode(pts, mask), mask, tgt_in)

    @torch.no_grad()
    def propose(self, X: np.ndarray, y: np.ndarray, k: int = 128, temperature: float = 1.0,
                max_len: int = MAX_LEN - 1, seed: int = 0) -> list[Expr]:
        """Grammar-constrained sampling of k laws (duplicates removed)."""
        self.eval()
        g = torch.Generator().manual_seed(seed)
        n_vars = X.shape[0]
        f, m = encode_table(X, y)
        pts = torch.from_numpy(f)[None].expand(k, -1, -1)
        mask = torch.from_numpy(m)[None].expand(k, -1)
        mem = self.encode(pts, mask)
        seq = torch.full((k, 1), BOS, dtype=torch.long)
        need = torch.ones(k, dtype=torch.long)
        arity = torch.tensor([0, 0, 0] + [ARITY[t] for t in TOKENS])
        banned = torch.zeros(len(VOCAB), dtype=torch.bool)
        banned[[PAD, BOS]] = True
        for v in VARS[n_vars:]:
            banned[TOK2ID[v]] = True
        for t in range(max_len + 1):
            logits = self.decode(mem, mask, seq)[:, -1] / max(temperature, 1e-4)
            budget = max_len - t
            allowed = ~banned[None, :].expand(k, -1).clone()
            done = need == 0
            # a token of arity a keeps the expression completable iff need - 1 + a <= budget - 1
            ok_arity = (arity[None, :] <= (budget - need)[:, None])
            allowed &= ok_arity
            allowed[:, EOS] = done
            allowed[done] = False
            allowed[done, EOS] = True
            logits = logits.masked_fill(~allowed, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=g).squeeze(1)
            need = torch.where(done, need, need - 1 + arity[nxt])
            seq = torch.cat([seq, nxt[:, None]], 1)
            if bool((need == 0).all()):
                break
        out, seen = [], set()
        for row in seq.tolist():
            toks = []
            for i in row[1:]:
                if i == EOS:
                    break
                toks.append(VOCAB[i])
            tt = tuple(toks)
            if tt and tt not in seen:
                try:
                    if canonical_ok(tt):
                        seen.add(tt)
                        out.append(Expr(tt))
                except (ValueError, KeyError):
                    continue
        return out


def tensorize(universes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pts, masks, tgts = [], [], []
    for u in universes:
        f, m = encode_table(u.X, u.y)
        t = encode_target(u.expr)
        if len(t) > MAX_LEN + 1:
            continue
        pts.append(f)
        masks.append(m)
        tgts.append(t + [PAD] * (MAX_LEN + 1 - len(t)))
    return (torch.from_numpy(np.stack(pts)), torch.from_numpy(np.stack(masks)), torch.tensor(tgts, dtype=torch.long))


def train_proposer(universes, steps: int = 4000, batch: int = 256, lr: float = 1e-3, d: int = 128,
                   seed: int = 0, log=print, val_frac: float = 0.02, resume: dict | None = None,
                   on_eval=None) -> tuple[LawProposer, list[dict]]:
    """Teacher-forced training on (table -> law) pairs from the Microverse.

    resume: a dict saved by on_eval ({"state", "opt", "step", "history", "rng"}) to continue a run.
    on_eval(model, opt, step, hist, gen): called at every evaluation, e.g. to checkpoint.
    """
    torch.manual_seed(seed)
    pts, masks, tgts = tensorize(universes)
    n_val = max(64, int(len(pts) * val_frac))
    vp, vm, vt = pts[:n_val], masks[:n_val], tgts[:n_val]
    pts, masks, tgts = pts[n_val:], masks[n_val:], tgts[n_val:]
    model = LawProposer(d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    hist = []
    start = 0
    if resume is not None:
        model.load_state_dict(resume["state"])
        opt.load_state_dict(resume["opt"])
        g.set_state(resume["rng"])
        hist = list(resume["history"])
        start = int(resume["step"]) + 1
    t0 = time.time()
    for step in range(start, steps):
        lr_t = lr * min(1.0, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for gr in opt.param_groups:
            gr["lr"] = lr_t
        idx = torch.randint(0, len(pts), (batch,), generator=g)
        p, m, t = pts[idx].clone(), masks[idx].clone(), tgts[idx]
        # augmentation: random subsets of the points (instruments rarely give you 24 readings)
        keep = torch.rand(batch, p.shape[1], generator=g) < torch.empty(batch, 1).uniform_(0.25, 1.0, generator=g)
        keep[:, 0:3] = True
        m &= keep
        logits = model(p, m, t[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), t[:, 1:].reshape(-1), ignore_index=PAD)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 250 == 0 or step == steps - 1:
            with torch.no_grad():
                vl = model(vp, vm, vt[:, :-1])
                vloss = F.cross_entropy(vl.reshape(-1, vl.size(-1)), vt[:, 1:].reshape(-1), ignore_index=PAD)
                tok_acc = ((vl.argmax(-1) == vt[:, 1:]) | (vt[:, 1:] == PAD)).all(-1).float().mean()
            rec = {"step": step, "loss": round(float(loss.detach()), 4), "val_loss": round(float(vloss), 4),
                   "val_exact_seq": round(float(tok_acc), 4), "s": round(time.time() - t0)}
            hist.append(rec)
            log(rec)
            if on_eval is not None:
                on_eval(model, opt, step, hist, g)
    return model, hist
