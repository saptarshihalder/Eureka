"""Rolling-clock pretraining.

Base era: train core + cartridge on everything up to the first cutoff, then freeze the
core forever. Every later era: copy the previous cartridge, train *only the cartridge*
on the new era's text (plus replay of older eras, so the model consolidates instead of
forgetting: the 'Sleep' idea, decade by decade), and save it as its own file. Each
cartridge's Taint is the latest year it read; the ledger records which decades wrote
which slots.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..clock import Taint
from ..data.shards import TokenStream
from ..model.chronoformer import Chronoformer, ChronoConfig, ProvenanceLedger


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    seq_len: int = 128
    lr: float = 3e-3
    min_lr_frac: float = 0.1
    warmup: int = 50
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    log_every: int = 50
    seed: int = 0
    replay_frac: float = 0.25
    value_lr_mult: float = 1.0   # memory values are sparse: each slot sees a sliver of the batch (Lample et al. 2019)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


@torch.no_grad()
def eval_loss(model: Chronoformer, stream: TokenStream, seq_len: int, max_chunks: int = 64, batch: int = 16) -> float:
    model.eval()
    chunks = stream.chunks(seq_len, max_chunks=max_chunks, seed=123)
    tot, n = 0.0, 0
    for i in range(0, len(chunks), batch):
        c = chunks[i : i + batch]
        nll = model.token_nll(c[:, :-1], c[:, 1:])
        tot += float(nll.sum())
        n += nll.numel()
    model.train()
    return tot / max(n, 1)


def train_lm(
    model: Chronoformer,
    stream: TokenStream,
    cfg: TrainConfig,
    trainable: str = "all",
    replay: list[TokenStream] | None = None,
    ledger: ProvenanceLedger | None = None,
    eval_streams: dict[str, TokenStream] | None = None,
    log=print,
    counter: dict | None = None,
    batch_hook=None,
    start_step: int = 0,
    stop_step: int | None = None,
    state: dict | None = None,
    checkpoint_every: int = 0,
    on_checkpoint=None,
) -> list[dict]:
    """Train `model` on `stream` (plus `replay` sources) for cfg.steps steps.

    Optional, for audits:
    counter: dict that receives the number of batches drawn from the stream and from replay sources.
    batch_hook(step, x, y) -> (x, y): lets a test tamper with a batch without touching the random draws.
    start_step / stop_step / state: run only steps [start_step, stop_step), resuming the optimizer and
        both random generators from `state` (the model's weights are loaded by the caller).
    checkpoint_every / on_checkpoint(step, snapshot): call back at every multiple of checkpoint_every
        and at stop_step with weights, optimizer and generator states, for segment-by-segment replay.
    """
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    params = model.set_trainable(trainable)
    value_ids = {id(m.values) for m in model.memory_modules()}
    values = [p for p in params if id(p) in value_ids]
    rest = [p for p in params if id(p) not in value_ids]
    groups = [{"params": [p for p in rest if p.dim() >= 2], "weight_decay": cfg.weight_decay, "mult": 1.0},
              {"params": [p for p in rest if p.dim() < 2], "weight_decay": 0.0, "mult": 1.0},
              {"params": values, "weight_decay": cfg.weight_decay, "mult": cfg.value_lr_mult}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg.lr, betas=(0.9, 0.95))
    history = []
    t0 = time.time()
    tokens = 0
    if state is not None:
        # a deep copy: load_state_dict keeps the tensors it is given, and training would rewrite the checkpoint
        opt.load_state_dict(copy.deepcopy(state["opt"]))
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
    stop = cfg.steps if stop_step is None else stop_step

    def snapshot(step: int) -> None:
        if on_checkpoint is not None:
            on_checkpoint(step, {"step": step, "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                                 "opt": copy.deepcopy(opt.state_dict()), "rng": copy.deepcopy(rng.bit_generator.state),
                                 "torch_rng": torch.get_rng_state().clone()})

    model.train()
    for step in range(start_step, stop):
        if checkpoint_every and step % checkpoint_every == 0:
            snapshot(step)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg) * g["mult"]
        src = stream if (not replay or rng.random() >= cfg.replay_frac) else replay[rng.integers(len(replay))]
        x, y, yrs, dix = src.sample(cfg.batch_size, cfg.seq_len, rng)
        if counter is not None:
            k = "stream_batches" if src is stream else "replay_batches"
            counter[k] = counter.get(k, 0) + 1
        if batch_hook is not None:
            x, y = batch_hook(step, x, y)
        if ledger is not None:
            ledger.set_context(yrs, dix, src.doc_ids)
        loss = model(x, y)
        loss.backward()
        if ledger is not None:
            ledger.clear_context()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += x.numel()
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            rec = {"step": step, "loss": round(loss.item(), 4), "lr": round(lr_at(step, cfg), 6),
                   "tok_per_s": round(tokens / (time.time() - t0)), "src": "replay" if src is not stream else "era"}
            if eval_streams and (step % (cfg.log_every * 5) == 0 or step == cfg.steps - 1):
                for name, es in eval_streams.items():
                    rec[f"eval_{name}"] = round(eval_loss(model, es, cfg.seq_len, max_chunks=32), 4)
            history.append(rec)
            log(json.dumps(rec))
    if checkpoint_every:
        snapshot(stop)
    model.set_trainable("all")
    return history


@dataclass
class ClockPlan:
    cutoffs: list[int]
    model: ChronoConfig
    base: TrainConfig
    era: TrainConfig
    out_dir: str = "runs/clock"
    canary_era: int | None = None


@dataclass
class ClockResult:
    core: str
    cartridges: dict[int, str] = field(default_factory=dict)
    histories: dict[int, list] = field(default_factory=dict)


def run_rolling_clock(plan: ClockPlan, train: dict[int, TokenStream], evals: dict[int, TokenStream],
                      log=print, resume_base: bool = False) -> ClockResult:
    """Base era trains core + cartridge; every later era trains the cartridge only, with replay.

    resume_base: reuse out_dir/core.pt and cartridge_<base>.pt (and the base ledger) and retrain the eras.
    """
    out = Path(plan.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(plan.base.seed)
    base = plan.cutoffs[0]
    if resume_base:
        model = Chronoformer.load(out / "core.pt", out / f"cartridge_{base}.pt")
        ck = torch.load(out / f"cartridge_{base}.pt", map_location="cpu", weights_only=False)
        ledger = ProvenanceLedger.from_state(model, ck["ledger"])
        ledger.attach()
        res = ClockResult(core=str(out / "core.pt"), cartridges={base: str(out / f"cartridge_{base}.pt")})
        log(f"resumed base era <= {base}: {model.count()}; ledger audit {ledger.audit(base)}")
    else:
        model = Chronoformer(plan.model)
        log(f"Chronoformer params: {model.count()}")
        ledger = ProvenanceLedger(model)
        ledger.attach()
        t = time.time()
        hist = train_lm(model, train[base], plan.base, trainable="all", ledger=ledger,
                        eval_streams={str(base): evals[base]}, log=log)
        model.taints["core"] = Taint().absorb(train[base].taint.max_year, f"core:text<={base}")
        model.taints["cartridge"] = Taint().absorb(train[base].taint.max_year, f"cartridge:text<={base}")
        model.save_core(out / "core.pt")
        model.save_cartridge(out / f"cartridge_{base}.pt", ledger)
        res = ClockResult(core=str(out / "core.pt"), cartridges={base: str(out / f"cartridge_{base}.pt")},
                          histories={base: hist})
        log(f"base era <= {base} done in {time.time() - t:.0f}s; ledger audit {ledger.audit(base)}")

    seen = [train[base]]
    for cutoff in plan.cutoffs[1:]:
        t = time.time()
        cfg = TrainConfig(**{**asdict(plan.era), "seed": plan.era.seed + cutoff})
        hist = train_lm(model, train[cutoff], cfg, trainable="cartridge", replay=seen, ledger=ledger,
                        eval_streams={str(cutoff): evals[cutoff]}, log=log)
        model.taints["cartridge"] = model.taints["cartridge"].merge(
            Taint().absorb(train[cutoff].taint.max_year, f"cartridge:text<={cutoff}"), f"era {cutoff}")
        path = out / f"cartridge_{cutoff}.pt"
        model.save_cartridge(path, ledger)
        res.cartridges[cutoff] = str(path)
        res.histories[cutoff] = hist
        seen.append(train[cutoff])
        log(f"era <= {cutoff} done in {time.time() - t:.0f}s; ledger audit {ledger.audit(cutoff)}")
    ledger.detach()
    torch.save({"ledger": ledger.state(), "doc_slot_full": {k: dict(v) for k, v in ledger.doc_slot.items()}},
               out / "ledger_final.pt")
    (out / "clock.json").write_text(json.dumps({"core": res.core, "cartridges": res.cartridges,
                                                "cutoffs": plan.cutoffs, "model": plan.model.to_dict()}, indent=2))
    return res
