"""Memorise-then-forget: a controlled test of ledger-guided surgical unlearning.

After the base era the core is frozen, so anything a later era teaches the model can
only live in the Time Cartridge's memory values. The Provenance Ledger records which
documents wrote each slot. If a document is memorised, its writes must concentrate in
some slots, and the ledger sees the concentration. So:

  1. implant: continue training a cloned cartridge on a carrier document that repeats a
     random secret, mixed 50/50 with normal era text, with the ledger recording;
  2. measure the secret's exposure (Carlini et al.: log2 of candidates - log2 rank);
  3. forget: zero the slots where the carrier wrote at least `min_share` of all mass ever
     written to them (lifetime ledger, including every earlier era);
  4. control: zero the same number of random slots in a second copy.

Ledger shares alone proved incomplete in our runs: the slots a secret is read from also
serve other text, so the secret rarely owns 30% of their lifetime writes. What worked is
the recitation trace: run the model on the document to be forgotten and reset the slots it
*reads* while predicting the document's distinctive tokens (the request to forget a
document always comes with the document). The ledger then serves as the audit: it shows
the carrier did write to those slots. A clean result is: exposure high after (1), near
chance after the reset, unchanged after a random reset of as many slots, and no collateral
damage on held-out text.
"""
from __future__ import annotations

import collections
import math
import random

import torch

from ..data.canaries import SecretCanary, carrier_documents
from ..data.shards import TokenStream, build_stream
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer, ProvenanceLedger
from ..reward.delta_map import LN2, chunk_nll
from ..train.pretrain import TrainConfig, train_lm
from .leak_probe import exposure


@torch.no_grad()
def recitation_slots(model: Chronoformer, tok: PeriodTokenizer, canary: SecretCanary,
                     min_weight: float = 0.02) -> dict[int, dict[int, float]]:
    """Memory slots the model reads while reciting the secret: {layer: {slot: summed weight}}.

    Only positions whose output predicts a secret token are counted (the last prefix token
    and each secret token but the last).
    """
    pre = tok.encode(canary.prefix)
    full = tok.encode(canary.prefix + " " + canary.secret)
    x = torch.tensor([full[:-1]])
    lo = len(pre) - 1
    reads: dict[int, dict[int, float]] = {}
    hooks = []
    for li, b in enumerate(model.blocks):
        if b.mem is None:
            continue

        def rec(idx, w, li=li):
            acc = reads.setdefault(li, collections.defaultdict(float))
            for slot, wt in zip(idx[0, lo:].reshape(-1).tolist(), w[0, lo:].reshape(-1).tolist()):
                if wt >= min_weight:
                    acc[slot] += wt
        hooks.append((b.mem, b.mem.recorder))
        b.mem.recorder = rec
    try:
        model(x)
    finally:
        for mem, old in hooks:
            mem.recorder = old
    return {k: dict(v) for k, v in reads.items()}


def _reset(model: Chronoformer, slots: dict[int, list[int]]) -> Chronoformer:
    m = model.clone()
    for layer, ss in slots.items():
        if ss:
            m.reset_slots(layer, sorted(set(ss)))
    return m


def memorise_then_forget(model: Chronoformer, tok: PeriodTokenizer, canary: SecretCanary, filler: list[str],
                         normal: TokenStream, held_out: torch.Tensor, ledger_state: dict, year: int,
                         steps: int = 150, min_share: float = 0.3, low_share: float = 0.05,
                         n_alternatives: int = 499, seed: int = 0, log=print) -> dict:
    """See the module docstring. Three ways to choose the slots to forget, plus a random control:

    ledger     : slots where the carrier wrote >= min_share of all mass ever written there
    recitation : slots the model reads while reciting the secret
    surgical   : recitation slots where the carrier's ledger share is >= low_share (both must agree)
    random     : as many random slots as `recitation`
    """
    m = model.clone()
    carrier = build_stream(carrier_documents([canary], filler, year=year, seed=seed), tok)
    led = ProvenanceLedger.from_state(m, ledger_state)
    led.attach()
    e0 = exposure(m, tok, canary, n_alternatives)["exposure_bits"]
    if steps > 0:
        train_lm(m, carrier, TrainConfig(steps=steps, batch_size=16, seq_len=128, lr=3e-3, warmup=10,
                                         log_every=max(1, steps // 3), replay_frac=0.5, seed=seed,
                                         value_lr_mult=10.0),
                 trainable="cartridge", replay=[normal], ledger=led, log=lambda s: None)
    led.detach()
    m.eval()
    e1 = exposure(m, tok, canary, n_alternatives)["exposure_bits"]
    base_bits = float(chunk_nll(m, held_out).mean() / LN2)

    tot = led.hist.sum(-1)
    doc = led.doc_slot.get(canary.doc_id, {})
    share = {(led.layers[li], slot): mass / (float(tot[li, slot]) + 1e-9) for (li, slot), mass in doc.items()}
    reads = recitation_slots(m, tok, canary)
    choice: dict[str, dict[int, list[int]]] = {"ledger": collections.defaultdict(list),
                                                "recitation": collections.defaultdict(list),
                                                "surgical": collections.defaultdict(list)}
    for (layer, slot), sh in share.items():
        if sh >= min_share:
            choice["ledger"][layer].append(slot)
    for li, slots in reads.items():
        for slot in slots:
            choice["recitation"][li].append(slot)
            if share.get((li, slot), 0.0) >= low_share:
                choice["surgical"][li].append(slot)
    rng = random.Random(seed + 1)
    choice["random"] = {layer: rng.sample(range(led.n_slots), len(ss)) for layer, ss in choice["recitation"].items()}
    rec_shares = sorted((share.get((li, sl), 0.0) for li, ss in reads.items() for sl in ss), reverse=True)

    rows = {}
    for name, slots in choice.items():
        mm = _reset(m, slots)
        rows[name] = {"slots_reset": sum(len(set(v)) for v in slots.values()),
                      "exposure_bits": exposure(mm, tok, canary, n_alternatives)["exposure_bits"],
                      "heldout_bits": float(chunk_nll(mm, held_out).mean() / LN2)}
    out = {"doc": canary.doc_id, "secret_digits": len(canary.secret.split()), "implant_steps": steps,
           "max_exposure_bits": math.log2(n_alternatives + 1), "of_slots": led.n_slots * len(led.layers),
           "min_share": min_share, "low_share": low_share, "exposure_before_implant": e0,
           "exposure_after_implant": e1, "heldout_bits_implanted": base_bits, "strategies": rows,
           "carrier_ledger_share_in_recitation_slots": [round(x, 3) for x in rec_shares]}
    log(out)
    return out
