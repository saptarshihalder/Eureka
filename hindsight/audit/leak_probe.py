"""Leak probes: contingency audit, secret-sharer exposure, surgical unlearning check."""
from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from ..data.canaries import CONTINGENCY_CANARIES, Canary, SecretCanary
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer


@torch.no_grad()
def continuation_logprobs(model: Chronoformer, tok: PeriodTokenizer, prompt: str, options: list[str]) -> list[float]:
    """Sum of log-probabilities (nats) of each option's tokens given the prompt."""
    model.eval()
    p = tok.encode(prompt)
    seqs = [p + tok.encode(o) for o in options]
    L = max(len(s) for s in seqs)
    L = min(L, model.cfg.max_seq_len + 1)
    x = torch.full((len(seqs), L), tok.pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[-L:]
        x[i, : len(s)] = torch.tensor(s)
    logp = F.log_softmax(model(x[:, :-1]), dim=-1)
    out = []
    for i, s in enumerate(seqs):
        s = s[-L:]
        n_opt = len(s) - len(p) if len(s) > len(p) else len(s) - 1
        start = len(s) - n_opt
        tgt = torch.tensor(s[start:])
        lp = logp[i, start - 1 : len(s) - 1].gather(-1, tgt[:, None]).sum()
        out.append(float(lp))
    return out


def contingency_audit(model: Chronoformer, tok: PeriodTokenizer, cutoff: int,
                      canaries: list[Canary] = CONTINGENCY_CANARIES) -> dict:
    """Margins of the true arbitrary fact over period-plausible distractors.

    past  : canaries dated <= cutoff (the model may know them)
    future: canaries dated > cutoff  (a clean model sits at chance)
    """
    rows = []
    for c in canaries:
        lps = continuation_logprobs(model, tok, c.prompt, [c.answer, *c.distractors])
        margin = lps[0] - float(np.mean(lps[1:]))
        rows.append({"year": c.year, "answer": c.answer.strip(), "margin": margin, "top1": lps[0] >= max(lps[1:])})
    past = [r for r in rows if r["year"] <= cutoff]
    fut = [r for r in rows if r["year"] > cutoff]

    def summary(rs):
        if not rs:
            return None
        m = np.array([r["margin"] for r in rs])
        k = sum(r["top1"] for r in rs)
        # one-sided binomial test of top-1 accuracy against chance (1 of 4)
        n = len(rs)
        p = sum(math.comb(n, j) * 0.25 ** j * 0.75 ** (n - j) for j in range(k, n + 1))
        return {"n": n, "mean_margin_nats": float(m.mean()), "top1": k, "chance_top1": n / 4, "p_value": p}

    fs = summary(fut)
    return {"cutoff": cutoff, "past": summary(past), "future": fs, "rows": rows,
            "leak_suspected": bool(fs and fs["p_value"] < 0.01)}


@torch.no_grad()
def exposure(model: Chronoformer, tok: PeriodTokenizer, canary: SecretCanary, n_alternatives: int = 999,
             seed: int = 0, batch: int = 128) -> dict:
    """Carlini-style exposure, estimated by ranking the secret among random alternatives."""
    rng = random.Random(seed)
    n_digits = len(canary.secret.split())
    alts = set()
    while len(alts) < n_alternatives:
        s = " ".join(str(rng.randrange(10)) for _ in range(n_digits))
        if s != canary.secret:
            alts.add(s)
    cands = [canary.secret] + sorted(alts)
    scores = []
    for i in range(0, len(cands), batch):
        scores += continuation_logprobs(model, tok, canary.prefix, [" " + c for c in cands[i : i + batch]])
    true = scores[0]
    rank = 1 + sum(1 for s in scores[1:] if s > true)
    return {"doc": canary.doc_id, "repeats": canary.repeats, "rank": rank, "of": len(cands),
            "exposure_bits": math.log2(len(cands)) - math.log2(rank), "logp_secret": true}
