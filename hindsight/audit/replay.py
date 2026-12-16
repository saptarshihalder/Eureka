"""Replay audit: a time lock that can be checked.

No test on a trained model can show that it never saw the future. Section 18 of the demo
shows that loss-based tests miss leaks of thousands of tokens at this scale, and that their
noise has heavy tails. The training *process* can be checked instead (the idea behind
Proof-of-Learning, Jia et al. 2021). A TrainingRecord lists:

- the recipe: every training setting, including the seed;
- the SHA-256 of each token stream that went in (the firewall dated every one of its books);
- the SHA-256 of the weights the training produced.

Anyone with the public-domain books can rerun the recipe. On the same software and thread
count, CPU training is bit-exact, so the rerun's weights must hash the same. Any change to the
data changes the weights: one swapped sequence of 128 tokens among 245,760 is enough. Across
different hardware, floating point is not bit-exact, and training amplifies the difference:
two honest runs drift apart. `train_segmented` therefore records a checkpoint every few steps
(weights, optimizer moments and both random generators, each hashed into the record), and
`segment_audit` replays every segment from its own checkpoint and measures how far it lands
from the next one. Because each segment starts from the recorded state, the hardware noise
cannot compound past one segment, so the tolerance can be tight; a segment trained on anything
other than the recorded data lands far outside it. Checkpoint-based proofs can be spoofed by an
adversary who exploits the tolerance (Fang et al. 2023), so the tolerance is part of the record
and should be as small as the hardware allows.

The Time Cartridge makes the floor heavy-tailed. Each token reads its top 16 memory slots, and a
rounding difference can flip a near-tie, so one slot gets a gradient that the recorded run gave
another. `RoutingWitness` removes that source: the trainer records every slot choice and hashes it
into the record; the auditor replays with the recorded choices, after checking each one against
its own arithmetic (a recorded slot must score within `eps` of the auditor's own k-th best). This is
the idea behind the rounding logs of Srivastava, Arora and Boneh (2024), applied to routing: publish
the discrete decisions that hardware noise could flip, and let the verifier check that each one was
a legitimate near-tie. Mixture-of-experts routers have the same problem and the same fix.
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.shards import TokenStream
from ..model.chronoformer import Chronoformer
from ..train.pretrain import TrainConfig, train_lm


def stream_sha256(stream: TokenStream) -> str:
    h = hashlib.sha256()
    for a in (stream.tokens, stream.years, stream.doc_idx):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update("\n".join(stream.doc_ids).encode())
    return h.hexdigest()


def weights_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class TrainingRecord:
    recipe: dict
    trainable: str
    stream_sha256: str
    replay_sha256: list[str] = field(default_factory=list)
    base_sha256: str = ""
    weights_sha256: str = ""
    torch_version: str = ""
    threads: int = 0
    checkpoints: list[dict] = field(default_factory=list)


def train_recorded(base: Chronoformer, stream: TokenStream, cfg: TrainConfig, trainable: str = "cartridge",
                   replay: list[TokenStream] | None = None) -> tuple[Chronoformer, TrainingRecord]:
    """Train a clone of `base` and return it with the record an auditor needs to replay it."""
    m = base.clone()
    rec = TrainingRecord(recipe=dataclasses.asdict(cfg), trainable=trainable, stream_sha256=stream_sha256(stream),
                         replay_sha256=[stream_sha256(r) for r in replay or []], base_sha256=weights_sha256(base),
                         torch_version=torch.__version__, threads=torch.get_num_threads())
    train_lm(m, stream, cfg, trainable=trainable, replay=replay or None, log=lambda *_: None)
    m.eval()
    rec.weights_sha256 = weights_sha256(m)
    return m, rec


def replay_audit(record: TrainingRecord, base: Chronoformer, stream: TokenStream,
                 replay: list[TokenStream] | None = None, shipped: Chronoformer | None = None) -> dict:
    """Rerun the recorded recipe on the named data; pass only if every hash matches.

    `shipped` (optional) is the model under audit, to report how far its weights are from the rerun.
    """
    out = {"base_matches": weights_sha256(base) == record.base_sha256,
           "stream_matches": stream_sha256(stream) == record.stream_sha256,
           "replay_streams_match": [stream_sha256(r) for r in replay or []] == record.replay_sha256,
           "same_software": record.torch_version == torch.__version__ and record.threads == torch.get_num_threads()}
    cfg = TrainConfig(**record.recipe)
    m = base.clone()
    train_lm(m, stream, cfg, trainable=record.trainable, replay=replay or None, log=lambda *_: None)
    m.eval()
    out["weights_match"] = weights_sha256(m) == record.weights_sha256
    keys = ["base_matches", "stream_matches", "replay_streams_match", "weights_match"]
    if shipped is not None:
        out["record_describes_shipped"] = weights_sha256(shipped) == record.weights_sha256
        keys.append("record_describes_shipped")
        a = torch.cat([p.detach().flatten() for p in m.parameters()])
        b = torch.cat([p.detach().flatten() for p in shipped.parameters()])
        out["max_abs_weight_diff"] = float((a - b).abs().max())
    out["passed"] = all(out[k] for k in keys)
    return out


# ----------------------------------------------------------------------------- routing witness
class RoutingWitness:
    """Record the memory's slot choices during training, or force recorded ones during a replay.

    mode "record": every lookup appends its chosen slot indices (uint16 while there are at most 65,536
    slots, as in the 0.4B plan) to `tape`.
    mode "replay": every lookup takes the next recorded choice instead of its own, scores the recorded
    slots with its own numbers, and keeps statistics: `flips` (token-heads whose recorded set differs
    from the auditor's own top-k), `max_gap` (how far the worst recorded slot falls below the auditor's
    own k-th best score). Honest near-ties give tiny gaps; a forged choice gives a large one.
    `skip` > 0 makes the next lookups run unrecorded (a test uses it to forge a witness).
    """

    def __init__(self, model: Chronoformer, mode: str = "record", tape: list | None = None):
        if mode not in ("record", "replay"):
            raise ValueError(mode)
        self.modules = model.memory_modules()
        self.mode = mode
        self.tape = [] if tape is None else tape
        self.pos, self.flips, self.entries, self.max_gap, self.skip = 0, 0, 0, 0.0, 0

    def __enter__(self) -> "RoutingWitness":
        for m in self.modules:
            m.route = self
        return self

    def __exit__(self, *exc) -> None:
        for m in self.modules:
            m.route = None

    def __call__(self, idx, top, s1, s2, n_keys):
        if self.skip > 0:
            self.skip -= 1
            return idx, top
        if self.mode == "record":
            self.tape.append(idx.detach().cpu().numpy().astype(np.uint16 if n_keys * n_keys <= 65536 else np.int32))
            return idx, top
        forced = torch.from_numpy(self.tape[self.pos].astype(np.int64))
        self.pos += 1
        ftop = s1.gather(-1, torch.div(forced, n_keys, rounding_mode="floor")) + s2.gather(-1, forced % n_keys)
        with torch.no_grad():
            gap = float((top[..., -1:] - ftop).clamp(min=0).max())
            same = (forced.sort(-1).values == idx.sort(-1).values).all(-1)
            unchanged = (forced == idx).all(-1, keepdim=True)
        self.flips += int((~same).sum())
        self.entries += same.numel()
        self.max_gap = max(self.max_gap, gap)
        # where the auditor's own choice is the recorded one, keep the original arithmetic (gradients summed in
        # the same order, so a replay on the training hardware stays bit-exact); elsewhere score the recorded slots
        return forced, torch.where(unchanged, top, ftop)


def tape_sha256(tape: list) -> str:
    h = hashlib.sha256()
    for a in tape:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def leaked_batch(step: int, rows: int, windows: torch.Tensor, clean_witness: bool = True):
    """For tests and demonstrations: a `hook_factory` for `train_segmented` that swaps `rows` sequences of
    leaked text (`windows`, shape (n, seq + 1)) into the batch of one step, leaving every random draw alone.

    With `clean_witness` the forger records the slot choices the honest batch would have made at that
    step, so the routing witness looks clean and only the weights can give the leak away.
    """
    def factory(model, witness):
        def hook(s, x, y):
            if s != step:
                return x, y
            if clean_witness and witness is not None:
                with torch.no_grad():
                    model(x)
                witness.skip = len(witness.modules)
            x, y = x.clone(), y.clone()
            x[:rows], y[:rows] = windows[:rows, :-1], windows[:rows, 1:]
            return x, y
        return hook
    return factory


# ----------------------------------------------------------------------------- segment replay
def snapshot_sha256(snap: dict) -> str:
    """Hash of a training checkpoint: weights, optimizer state and both random generators."""
    h = hashlib.sha256()
    for k, v in sorted(snap["model"].items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    for i, st in sorted(snap["opt"]["state"].items()):
        for k, v in sorted(st.items()):
            h.update(f"{i}.{k}".encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
    h.update(repr(snap["rng"]).encode())
    h.update(snap["torch_rng"].numpy().tobytes())
    return h.hexdigest()


def _trainable_vector(state: dict, base: Chronoformer, trainable: str) -> torch.Tensor:
    m = base.clone()
    m.load_state_dict(state)
    params = m.set_trainable(trainable)
    m.set_trainable("all")
    return torch.cat([p.detach().flatten() for p in params])


def train_segmented(base: Chronoformer, stream: TokenStream, cfg: TrainConfig, every: int,
                    trainable: str = "cartridge", replay: list[TokenStream] | None = None,
                    batch_hook=None, witness: bool = False,
                    hook_factory=None) -> tuple[Chronoformer, TrainingRecord, list[dict]]:
    """Train like `train_recorded`, keeping a checkpoint every `every` steps.

    Returns the model, its record (with the hash of every checkpoint) and the checkpoints, which
    the trainer publishes or hands to the auditor. With `witness`, the memory's slot choices are
    recorded too: checkpoint i carries those of the steps up to checkpoint i + 1, hashed in the
    record. `batch_hook` (or `hook_factory(model, witness)`, which builds one) exists for tests that
    tamper with the data; an honest run leaves both out.
    """
    m = base.clone()
    rec = TrainingRecord(recipe=dataclasses.asdict(cfg), trainable=trainable, stream_sha256=stream_sha256(stream),
                         replay_sha256=[stream_sha256(r) for r in replay or []], base_sha256=weights_sha256(base),
                         torch_version=torch.__version__, threads=torch.get_num_threads())
    snaps: list[dict] = []
    w = RoutingWitness(m, "record") if witness else None
    if hook_factory is not None:
        batch_hook = hook_factory(m, w)
    if w is not None:
        w.__enter__()
    try:
        train_lm(m, stream, cfg, trainable=trainable, replay=replay or None, log=lambda *_: None,
                 batch_hook=batch_hook, checkpoint_every=every, on_checkpoint=lambda step, snap: snaps.append(snap))
    finally:
        if w is not None:
            w.__exit__()
    m.eval()
    rec.weights_sha256 = weights_sha256(m)
    rec.checkpoints = [{"step": sn["step"], "sha256": snapshot_sha256(sn)} for sn in snaps]
    if w is not None:
        per = len(w.tape) // cfg.steps                     # lookups per step (one per memory layer)
        for i, (a, b) in enumerate(zip(snaps[:-1], snaps[1:])):
            a["witness"] = w.tape[a["step"] * per: b["step"] * per]
            rec.checkpoints[i]["witness_sha256"] = tape_sha256(a["witness"])
    return m, rec, snaps


def segment_audit(record: TrainingRecord, snaps: list[dict], base: Chronoformer, stream: TokenStream,
                  replay: list[TokenStream] | None = None, tol: float | None = None,
                  only: list[int] | None = None, witness: bool = False, eps: float = 1e-4) -> dict:
    """Replay every segment (or the segments numbered in `only`) from its own checkpoint.

    For each segment: the relative L2 distance, over the trainable weights, between the replayed
    end state and the recorded next checkpoint (normalised by how far the segment moved the
    weights). With `tol`, a segment passes if its distance is at most tol. Checkpoints must match
    the hashes in the record, before and after the replay, so they cannot be swapped after the fact.
    With `witness`, each segment replays with the recorded slot choices, which must match their
    hashes in the record, and passes only if no recorded choice falls more than `eps` below the
    auditor's own k-th best score.
    """
    hashes = [c["sha256"] for c in record.checkpoints]
    out = {"checkpoints_match": [snapshot_sha256(sn) for sn in snaps] == hashes,
           "base_matches": weights_sha256(base) == record.base_sha256,
           "stream_matches": stream_sha256(stream) == record.stream_sha256,
           "threads_recorded": record.threads, "threads_now": torch.get_num_threads(), "segments": []}
    cfg = TrainConfig(**record.recipe)
    for n, (a, b) in enumerate(zip(snaps[:-1], snaps[1:])):
        if only is not None and n not in only:
            continue
        m = base.clone()
        m.load_state_dict(a["model"])
        got: list[dict] = []
        w = None
        if witness:
            w = RoutingWitness(m, "replay", tape=a["witness"])
            w.__enter__()
        try:
            train_lm(m, stream, cfg, trainable=record.trainable, replay=replay or None, log=lambda *_: None,
                     start_step=a["step"], stop_step=b["step"], state=a, checkpoint_every=b["step"] - a["step"],
                     on_checkpoint=lambda step, snap: got.append(snap))
        finally:
            if w is not None:
                w.__exit__()
        w0 = _trainable_vector(a["model"], base, record.trainable)
        w1 = _trainable_vector(b["model"], base, record.trainable)
        wr = _trainable_vector(got[-1]["model"], base, record.trainable)
        moved = float((w1 - w0).norm())
        seg = {"segment": n, "start": a["step"], "end": b["step"], "rel_dist": float((wr - w1).norm()) / (moved + 1e-30),
               "max_abs": float((wr - w1).abs().max()), "moved": moved}
        if w is not None:
            seg.update(witness_matches=tape_sha256(a["witness"]) == record.checkpoints[n].get("witness_sha256"),
                       witness_used=w.pos == len(a["witness"]), flips=w.flips, flip_rate=w.flips / max(1, w.entries),
                       max_gap=w.max_gap, witness_ok=w.max_gap <= eps)
        if tol is not None:
            seg["passed"] = seg["rel_dist"] <= tol and (w is None or (seg["witness_matches"] and seg["witness_used"]
                                                                       and seg["witness_ok"]))
        out["segments"].append(seg)
    out["checkpoints_unchanged"] = [snapshot_sha256(sn) for sn in snaps] == hashes
    if tol is not None:
        out["tol"] = tol
        out["passed"] = bool(out["checkpoints_match"] and out["base_matches"] and out["stream_matches"]
                             and all(sg["passed"] for sg in out["segments"]))
    return out

