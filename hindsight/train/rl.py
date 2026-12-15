"""Prequential RL for the reasoner: learn *how to discover* from history you may know.

The reasoner (LoRA on the frozen core) is trained with GRPO across eras. At each step
a training cutoff t is drawn, the era's cartridge is plugged in, the policy proposes
ideas, and the ForesightJudge for (t, t+D] scores them. The judge reads future text,
so every reward taints the reasoner with the judge's last year. Prequential rule: the
judges used must all end on or before the cutoff the reasoner will be tested at. The
Taint check in evaluation enforces it even if a script forgets.

Group-relative advantages (GRPO): sample G ideas per prompt, normalise rewards within
the group, push up log-probabilities of better-than-average ideas, with a KL tether to
the reasoner-free model so the policy cannot drift into reward-hacking gibberish.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..clock import Taint
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer
from ..reward.foresight import ForesightJudge


@dataclass
class RLConfig:
    steps: int = 12
    group: int = 6
    max_new: int = 28
    temperature: float = 1.0
    lr: float = 2e-3
    kl: float = 0.05
    prompt: str = "In the years to come, natural philosophers will discover that"
    seed: int = 0
    reward: str = "alpha_struct"   # word-salad controlled; "alpha" for the raw reward


def _logprob(model: Chronoformer, seqs: torch.Tensor, start: int, lengths: list[int]) -> torch.Tensor:
    logits = model(seqs[:, :-1])
    lp = F.log_softmax(logits, -1).gather(-1, seqs[:, 1:, None]).squeeze(-1)
    out = []
    for i, L in enumerate(lengths):
        out.append(lp[i, start - 1 : start - 1 + L].sum())
    return torch.stack(out)


def prequential_grpo(model: Chronoformer, tok: PeriodTokenizer, cartridges: dict[int, dict],
                     judges: dict[int, ForesightJudge], cfg: RLConfig, log=print) -> list[dict]:
    g = torch.Generator().manual_seed(cfg.seed)
    if not model.reasoner_parameters():
        model.add_reasoner(8)
    params = model.set_trainable("reasoner")
    opt = torch.optim.Adam(params, lr=cfg.lr)
    prompt = tok.encode(cfg.prompt)
    cutoffs = sorted(judges)
    taint = Taint.from_dict(model.taints["reasoner"].to_dict())
    hist = []
    for step in range(cfg.steps):
        t = cutoffs[step % len(cutoffs)]
        model.load_cartridge(cartridges[t])
        model.eval()
        x = torch.tensor([prompt] * cfg.group)
        out = model.generate(x, cfg.max_new, temperature=cfg.temperature, top_k=60, generator=g)
        comps = out[:, len(prompt):]
        texts, lengths = [], []
        for row in comps.tolist():
            if tok.eos_id in row:
                row = row[: row.index(tok.eos_id)]
            lengths.append(max(1, len(row)))
            texts.append(tok.decode(row))
        rewards = torch.tensor([getattr(judges[t].score(cfg.prompt + " " + s), cfg.reward) for s in texts])
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        model.train()
        lp = _logprob(model, out, len(prompt), lengths)
        with torch.no_grad():
            model.set_reasoner(False)
            lp_ref = _logprob(model, out, len(prompt), lengths)
            model.set_reasoner(True)
        lens = torch.tensor(lengths, dtype=torch.float)
        kl = ((lp - lp_ref) / lens).mean()
        loss = -(adv * lp / lens).mean() + cfg.kl * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        taint = taint.merge(judges[t].taint, f"grpo reward from judge@{t}")
        best = int(rewards.argmax())
        rec = {"step": step, "cutoff": t, "reward_mean": round(float(rewards.mean()), 5),
               "reward_max": round(float(rewards.max()), 5), "kl": round(float(kl.detach()), 4),
               "best_idea": texts[best][:120]}
        hist.append(rec)
        log(json.dumps(rec, ensure_ascii=False))
    model.taints["reasoner"] = taint
    model.set_trainable("all")
    return hist
