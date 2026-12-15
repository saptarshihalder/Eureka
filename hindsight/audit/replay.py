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
data changes the weights: one extra short book among millions of tokens is enough. Across
different hardware, floating point is not bit-exact. The 0.4B run therefore records a weight
hash every few hundred steps, so that an auditor can replay any segment and compare with a
tolerance, as Proof-of-Learning does.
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
