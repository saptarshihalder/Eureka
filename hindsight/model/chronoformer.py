"""Chronoformer: one reasoning core, swappable Time Cartridges, a shared reasoner.

    core       decoder-only transformer (RMSNorm, RoPE, grouped-query attention,
               SwiGLU). Trained on the base era, then frozen. It holds language and
               general competence, and nothing later than the base cutoff.
    cartridge  product-key memory layers (Lample et al., 2019) inside the stack. Their
               keys and values are the era's knowledge. One cartridge per cutoff
               (cartridge_1850.pt, cartridge_1870.pt, ...), all plugged into the same
               core. Time-locking becomes a property of a file you can audit.
    reasoner   LoRA adapters on the core, shared by every cartridge and trained with
               prequential RL on windows the model is allowed to know. Skill transfers
               across eras; knowledge of the test era cannot, because Taint forbids it.
    ledger     every memory slot keeps a histogram of the decades whose text wrote to
               it, plus which documents dominated it. Auditing a cartridge is one tensor
               comparison; a misdated book found after training is unlearned by
               resetting the slots it owns.

Because sub-1B models are cheap to run, the same core can be paired with any year's
cartridge and sampled thousands of times per question. Small is the advantage here.
"""
from __future__ import annotations

import collections
import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..clock import Taint


@dataclass
class ChronoConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 688
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    memory_layers: tuple[int, ...] = (2,)
    mem_n_keys: int = 64          # slots per memory layer = n_keys ** 2
    mem_heads: int = 2
    mem_topk: int = 16
    mem_key_dim: int = 128
    lora_rank: int = 0            # >0 attaches a reasoner at construction
    lora_alpha: float = 16.0
    tie_embeddings: bool = True

    @property
    def n_slots(self) -> int:
        return self.mem_n_keys ** 2

    def to_dict(self) -> dict:
        d = asdict(self)
        d["memory_layers"] = list(self.memory_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ChronoConfig":
        d = dict(d)
        d["memory_layers"] = tuple(d.get("memory_layers", (2,)))
        return cls(**d)


# ----------------------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_cache(seq_len: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    f = torch.outer(torch.arange(seq_len).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[-2]
    cos, sin = cos[:T], sin[:T]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class LoRALinear(nn.Module):
    """Linear layer with an optional low-rank 'reasoner' delta."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.base = nn.Linear(d_in, d_out, bias=False)
        self.lora_A: nn.Parameter | None = None
        self.lora_B: nn.Parameter | None = None
        self.scale = 0.0
        self.lora_enabled = True

    def add_lora(self, rank: int, alpha: float) -> None:
        self.lora_A = nn.Parameter(torch.randn(rank, self.base.in_features) / math.sqrt(self.base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.lora_A is not None and self.lora_enabled:
            y = y + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale
        return y


class Attention(nn.Module):
    def __init__(self, cfg: ChronoConfig):
        super().__init__()
        self.h, self.kv = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.wq = LoRALinear(cfg.d_model, self.h * self.hd)
        self.wk = LoRALinear(cfg.d_model, self.kv * self.hd)
        self.wv = LoRALinear(cfg.d_model, self.kv * self.hd)
        self.wo = LoRALinear(self.h * self.hd, cfg.d_model)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.kv != self.h:
            rep = self.h // self.kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, self.h * self.hd))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ChronoConfig):
        super().__init__()
        self.w1 = LoRALinear(cfg.d_model, cfg.d_ff)
        self.w3 = LoRALinear(cfg.d_model, cfg.d_ff)
        self.w2 = LoRALinear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TimeCartridge(nn.Module):
    """Product-key memory. `query` belongs to the core; `keys`/`values` are the cartridge."""

    def __init__(self, cfg: ChronoConfig):
        super().__init__()
        self.n_keys, self.heads, self.k, self.kd = cfg.mem_n_keys, cfg.mem_heads, cfg.mem_topk, cfg.mem_key_dim
        half = self.kd // 2
        self.query = nn.Linear(cfg.d_model, self.heads * self.kd, bias=False)
        self.keys = nn.Parameter(torch.randn(self.heads, 2, self.n_keys, half) / math.sqrt(half))
        self.values = nn.Parameter(torch.randn(self.n_keys ** 2, cfg.d_model) * 0.02)
        self.recorder = None  # set by the ProvenanceLedger during cartridge training
        self.route = None     # set by a RoutingWitness (hindsight.audit.replay) to record or replay slot choices

    def lookup(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.query(x).view(B, T, self.heads, self.kd)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)
        half = self.kd // 2
        s1 = torch.einsum("bthd,hnd->bthn", q[..., :half], self.keys[:, 0])
        s2 = torch.einsum("bthd,hnd->bthn", q[..., half:], self.keys[:, 1])
        v1, i1 = s1.topk(self.k, dim=-1)
        v2, i2 = s2.topk(self.k, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)
        cidx = (i1.unsqueeze(-1) * self.n_keys + i2.unsqueeze(-2)).flatten(-2)
        top, pos = cand.topk(self.k, dim=-1)
        idx = cidx.gather(-1, pos)
        if self.route is not None:
            idx, top = self.route(idx, top, s1, s2, self.n_keys)
        return idx, F.softmax(top, dim=-1)  # (B,T,H,k) each

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        idx, w = self.lookup(x)
        if self.recorder is not None:
            self.recorder(idx.detach(), w.detach())
        out = F.embedding_bag(idx.reshape(B * T, -1), self.values,
                              per_sample_weights=w.reshape(B * T, -1), mode="sum")
        return out.view(B, T, D)


class Block(nn.Module):
    def __init__(self, cfg: ChronoConfig, has_memory: bool):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.mem = TimeCartridge(cfg) if has_memory else None

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        h = self.n2(x)
        y = self.mlp(h)
        if self.mem is not None:
            y = y + self.mem(h)
        return x + y


# ----------------------------------------------------------------------------- model
class Chronoformer(nn.Module):
    def __init__(self, cfg: ChronoConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i in cfg.memory_layers) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.emb.weight
        cos, sin = rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init()
        self.taints = {"core": Taint(), "cartridge": Taint(), "reasoner": Taint()}
        if cfg.lora_rank:
            self.add_reasoner(cfg.lora_rank, cfg.lora_alpha)

    def _init(self) -> None:
        std = 0.02
        for name, p in self.named_parameters():
            if name.endswith("keys") or name.endswith("values") or "norm" in name or name.endswith(".n1.weight") \
                    or name.endswith(".n2.weight"):
                continue
            if p.dim() >= 2:
                s = std / math.sqrt(2 * self.cfg.n_layers) if (name.endswith("wo.base.weight") or name.endswith("w2.base.weight")) else std
                nn.init.normal_(p, 0.0, s)

    # ------------------------------------------------------------------ forward
    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)

    def token_nll(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-token negative log-likelihood in nats, shape (B, T)."""
        logits = self(idx)
        return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=-100)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = 50,
                 eos_id: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.max_seq_len :]
            logits = self(ctx)[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return idx

    # ------------------------------------------------------------------ parameter groups
    def memory_modules(self) -> list[TimeCartridge]:
        return [b.mem for b in self.blocks if b.mem is not None]

    def cartridge_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.memory_modules() for p in (m.keys, m.values)]

    def reasoner_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if "lora_" in n]

    def core_parameters(self) -> list[nn.Parameter]:
        skip = {id(p) for p in self.cartridge_parameters() + self.reasoner_parameters()}
        return [p for p in self.parameters() if id(p) not in skip]

    def set_trainable(self, which: str) -> list[nn.Parameter]:
        """which: 'all' (core+cartridge), 'cartridge', 'reasoner'."""
        groups = {
            "all": self.core_parameters() + self.cartridge_parameters(),
            "cartridge": self.cartridge_parameters(),
            "reasoner": self.reasoner_parameters(),
        }[which]
        ids = {id(p) for p in groups}
        for p in self.parameters():
            p.requires_grad_(id(p) in ids)
        return groups

    def count(self) -> dict:
        n = lambda ps: sum(p.numel() for p in ps)  # noqa: E731
        return {"core": n(self.core_parameters()), "cartridge": n(self.cartridge_parameters()),
                "reasoner": n(self.reasoner_parameters())}

    # ------------------------------------------------------------------ cartridges
    def cartridge_state(self) -> dict[str, torch.Tensor]:
        out = {}
        for i, b in enumerate(self.blocks):
            if b.mem is not None:
                out[f"blocks.{i}.mem.keys"] = b.mem.keys.detach().clone()
                out[f"blocks.{i}.mem.values"] = b.mem.values.detach().clone()
        return out

    def load_cartridge(self, state: dict[str, torch.Tensor], taint: Taint | None = None) -> None:
        for i, b in enumerate(self.blocks):
            if b.mem is not None:
                b.mem.keys.data.copy_(state[f"blocks.{i}.mem.keys"])
                b.mem.values.data.copy_(state[f"blocks.{i}.mem.values"])
        if taint is not None:
            self.taints["cartridge"] = taint

    def reset_slots(self, layer: int, slots: list[int]) -> None:
        """Surgical unlearning: forget what these memory slots hold."""
        with torch.no_grad():
            self.blocks[layer].mem.values[torch.as_tensor(slots, dtype=torch.long)] = 0.0

    # ------------------------------------------------------------------ reasoner
    def add_reasoner(self, rank: int, alpha: float = 16.0) -> None:
        for m in self.modules():
            if isinstance(m, LoRALinear) and m.lora_A is None:
                m.add_lora(rank, alpha)

    def set_reasoner(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.lora_enabled = enabled

    def reasoner_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.named_parameters() if "lora_" in n}

    def load_reasoner(self, state: dict[str, torch.Tensor], taint: Taint | None = None) -> None:
        params = dict(self.named_parameters())
        for n, t in state.items():
            params[n].data.copy_(t)
        if taint is not None:
            self.taints["reasoner"] = taint

    # ------------------------------------------------------------------ taint
    @property
    def taint(self) -> Taint:
        parts = [self.taints["core"], self.taints["cartridge"]]
        if self.reasoner_parameters() and any(m.lora_enabled for m in self.modules() if isinstance(m, LoRALinear)):
            parts.append(self.taints["reasoner"])
        return Taint.union(parts, "model")

    # ------------------------------------------------------------------ io
    def save_core(self, path: str | Path) -> None:
        cart = {id(p) for p in self.cartridge_parameters() + self.reasoner_parameters()}
        names = [n for n, p in self.named_parameters() if id(p) not in cart]
        sd = {n: t for n, t in self.state_dict().items() if n in names or n == "head.weight"}
        torch.save({"config": self.cfg.to_dict(), "core": sd, "taint": self.taints["core"].to_dict()}, path)

    def save_cartridge(self, path: str | Path, ledger: "ProvenanceLedger | None" = None) -> None:
        torch.save({"cartridge": self.cartridge_state(), "taint": self.taints["cartridge"].to_dict(),
                    "ledger": ledger.state() if ledger is not None else None}, path)

    def save_reasoner(self, path: str | Path) -> None:
        torch.save({"reasoner": self.reasoner_state(), "taint": self.taints["reasoner"].to_dict(),
                    "rank": next((m.lora_A.shape[0] for m in self.modules()
                                  if isinstance(m, LoRALinear) and m.lora_A is not None), 0)}, path)

    @classmethod
    def load(cls, core_path: str | Path, cartridge_path: str | Path | None = None,
             reasoner_path: str | Path | None = None) -> "Chronoformer":
        ck = torch.load(core_path, map_location="cpu", weights_only=False)
        model = cls(ChronoConfig.from_dict(ck["config"]))
        missing, unexpected = model.load_state_dict(ck["core"], strict=False)
        assert not unexpected, unexpected
        model.taints["core"] = Taint.from_dict(ck["taint"])
        if cartridge_path is not None:
            c = torch.load(cartridge_path, map_location="cpu", weights_only=False)
            model.load_cartridge(c["cartridge"], Taint.from_dict(c["taint"]))
        if reasoner_path is not None:
            r = torch.load(reasoner_path, map_location="cpu", weights_only=False)
            model.add_reasoner(r["rank"])
            model.load_reasoner(r["reasoner"], Taint.from_dict(r["taint"]))
        return model

    def clone(self) -> "Chronoformer":
        m = copy.deepcopy(self)
        m.taints = {k: Taint.from_dict(v.to_dict()) for k, v in self.taints.items()}
        return m


# ----------------------------------------------------------------------------- ledger
class ProvenanceLedger:
    """Which decades, and which documents, wrote each memory slot."""

    def __init__(self, model: Chronoformer, start: int = 1500, end: int = 2030, width: int = 1,
                 track_docs: bool = True):
        self.layers = [i for i, b in enumerate(model.blocks) if b.mem is not None]
        self.n_slots = model.cfg.n_slots
        self.start, self.width = start, width
        self.n_bins = (end - start) // width
        self.hist = torch.zeros(len(self.layers), self.n_slots, self.n_bins)
        self.track_docs = track_docs
        self.doc_slot: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self._years = None
        self._docs = None
        self._doc_names: list[str] = []
        self.model = model

    @classmethod
    def from_state(cls, model: "Chronoformer", state: dict) -> "ProvenanceLedger":
        """Rebuild a live ledger from a saved state (a cartridge checkpoint's lifetime record)."""
        led = cls(model, start=state["start"], width=state["width"])
        led.hist = state["hist"].to_dense().clone()
        for doc, slots in state["doc_slot"].items():
            for key, mass in slots.items():
                a, b = (int(x) for x in key.split(":"))
                led.doc_slot[doc][(a, b)] = mass
        return led

    def attach(self) -> None:
        for li, layer in enumerate(self.layers):
            self.model.blocks[layer].mem.recorder = self._make_recorder(li)

    def detach(self) -> None:
        for layer in self.layers:
            self.model.blocks[layer].mem.recorder = None

    def set_context(self, years: torch.Tensor, doc_idx: torch.Tensor, doc_names: list[str]) -> None:
        self._years, self._docs, self._doc_names = years, doc_idx, doc_names

    def _make_recorder(self, li: int):
        def rec(idx: torch.Tensor, w: torch.Tensor) -> None:
            if self._years is None or self._years.shape != idx.shape[:2]:
                return  # inference or a batch we were not told about: record nothing
            # bin b holds years (start + b*w, start + (b+1)*w], matching Window semantics
            bins = ((self._years - self.start - 1) // self.width).clamp(0, self.n_bins - 1)
            b = bins[:, :, None, None].expand_as(idx)
            lin = (idx * self.n_bins + b).reshape(-1)
            self.hist[li].view(-1).index_add_(0, lin, w.reshape(-1).float())
            if self.track_docs:
                d = self._docs[:, :, None, None].expand_as(idx).reshape(-1)
                key = (d * self.n_slots + idx.reshape(-1)) * len(self.layers) + li
                uniq, inv = torch.unique(key, return_inverse=True)
                sums = torch.zeros(len(uniq)).index_add_(0, inv, w.reshape(-1).float())
                keep = sums > 0.5
                for k, s in zip(uniq[keep].tolist(), sums[keep].tolist()):
                    rest, layer_i = divmod(k, len(self.layers))
                    doc, slot = divmod(rest, self.n_slots)
                    self.doc_slot[self._doc_names[doc]][(layer_i, slot)] += s
        return rec

    def clear_context(self) -> None:
        self._years = self._docs = None

    def bin_year(self, b: int) -> int:
        return self.start + (b + 1) * self.width

    def audit(self, cutoff: int) -> dict:
        """Mass written by text dated after `cutoff`. Must be zero for a clean cartridge."""
        first_bad = max(0, -(-(cutoff - self.start) // self.width))  # bins entirely after the cutoff
        total = float(self.hist.sum())
        bad = self.hist[:, :, first_bad:]
        bad_slots = int((bad.sum(-1) > 1e-6).sum())
        return {"cutoff": cutoff, "total_mass": total, "post_cutoff_mass": float(bad.sum()),
                "slots_touched_by_future": bad_slots, "clean": bad_slots == 0}

    def slot_decades(self, layer_i: int, slot: int, top: int = 3) -> list[tuple[int, float]]:
        h = self.hist[layer_i, slot]
        tot = float(h.sum()) + 1e-9
        order = torch.argsort(h, descending=True)[:top]
        return [(self.bin_year(int(b)), float(h[b]) / tot) for b in order if h[b] > 0]

    def slots_owned_by(self, doc_name: str, min_share: float = 0.3) -> list[tuple[int, int, float]]:
        """Slots where this document wrote at least `min_share` of all mass."""
        out = []
        tot = self.hist.sum(-1)
        for (li, slot), m in self.doc_slot.get(doc_name, {}).items():
            share = m / (float(tot[li, slot]) + 1e-9)
            if share >= min_share:
                out.append((self.layers[li], slot, share))
        return sorted(out, key=lambda t: -t[2])

    def state(self) -> dict:
        top_docs = {k: dict(v.most_common(256)) for k, v in self.doc_slot.items()}
        return {"hist": self.hist.to_sparse(), "start": self.start, "width": self.width, "layers": self.layers,
                "doc_slot": {k: {f"{a}:{b}": s for (a, b), s in v.items()} for k, v in top_docs.items()}}
