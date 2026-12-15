"""Sealed predictions: a track record that cannot be faked.

Commit now, reveal later. Each prediction is canonical JSON plus a random 32-byte salt
(so nobody can brute-force short claims from the hash). Leaves are SHA-256 hashes; the
batch is a Merkle tree, and only the 32-byte root is published today, e.g. in a dated
public post or an OpenTimestamps proof. At resolution time each prediction is revealed
with its salt and Merkle path, and anyone can check it was in the original root,
unchanged. Predictions can be revealed one at a time without exposing the others.

    seal(predictions)  -> Commitment (public) + Vault (private: salts, records)
    reveal(vault, i)   -> Revelation (record, salt, proof)
    verify(root, rev)  -> bool
    score(revs, outcomes) -> Brier / log scores per model, calibration table
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def leaf_hash(record: dict, salt: bytes) -> bytes:
    return _h(b"\x00" + salt + canonical(record))


def node_hash(a: bytes, b: bytes) -> bytes:
    return _h(b"\x01" + a + b)


def merkle_levels(leaves: list[bytes]) -> list[list[bytes]]:
    levels = [leaves]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt = [node_hash(cur[i], cur[i + 1] if i + 1 < len(cur) else cur[i]) for i in range(0, len(cur), 2)]
        levels.append(nxt)
    return levels


def merkle_proof(levels: list[list[bytes]], index: int) -> list[tuple[str, str]]:
    proof = []
    for lvl in levels[:-1]:
        sib = index ^ 1
        sib_hash = lvl[sib] if sib < len(lvl) else lvl[index]
        proof.append(("L" if sib < index else "R", sib_hash.hex()))
        index //= 2
    return proof


@dataclass
class Prediction:
    claim: str                      # human-readable statement
    resolution: str                 # how it will be judged, written now
    resolve_by: str                 # ISO date
    probability: float              # model's probability that the claim resolves true
    model: str                      # model id
    model_taint: float | None       # last year the model saw
    kind: str = "event"             # event | quantity | law | existence
    payload: dict = field(default_factory=dict)


@dataclass
class Commitment:
    root: str
    count: int
    created_utc: str
    scheme: str = "sha256-merkle-v1 (leaf=H(0x00|salt|json), node=H(0x01|l|r))"


@dataclass
class Revelation:
    index: int
    record: dict
    salt: str
    proof: list[tuple[str, str]]


def seal(predictions: list[Prediction]) -> tuple[Commitment, dict]:
    records = [asdict(p) for p in predictions]
    salts = [os.urandom(32) for _ in records]
    leaves = [leaf_hash(r, s) for r, s in zip(records, salts)]
    levels = merkle_levels(leaves)
    root = levels[-1][0].hex()
    commit = Commitment(root=root, count=len(records), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    vault = {"commitment": asdict(commit), "records": records, "salts": [s.hex() for s in salts]}
    return commit, vault


def reveal(vault: dict, index: int) -> Revelation:
    salts = [bytes.fromhex(s) for s in vault["salts"]]
    leaves = [leaf_hash(r, s) for r, s in zip(vault["records"], salts)]
    levels = merkle_levels(leaves)
    return Revelation(index, vault["records"][index], vault["salts"][index], merkle_proof(levels, index))


def verify(root_hex: str, rev: Revelation) -> bool:
    h = leaf_hash(rev.record, bytes.fromhex(rev.salt))
    for side, sib in rev.proof:
        s = bytes.fromhex(sib)
        h = node_hash(s, h) if side == "L" else node_hash(h, s)
    return h.hex() == root_hex


def score(revelations: list[Revelation], outcomes: dict[int, bool]) -> dict:
    """Brier and log scores for resolved predictions, plus a calibration table."""
    rows = [(r.record["probability"], outcomes[r.index]) for r in revelations if r.index in outcomes]
    if not rows:
        return {"n": 0}
    brier = sum((p - o) ** 2 for p, o in rows) / len(rows)
    logs = sum(math.log2(max(1e-9, p if o else 1 - p)) for p, o in rows) / len(rows)
    bins = {}
    for p, o in rows:
        b = min(9, int(p * 10))
        bins.setdefault(b, []).append(o)
    calib = {f"{b / 10:.1f}-{(b + 1) / 10:.1f}": (len(v), sum(v) / len(v)) for b, v in sorted(bins.items())}
    return {"n": len(rows), "brier": brier, "log2_score": logs, "calibration": calib}


def save_vault(vault: dict, directory: str | Path) -> tuple[Path, Path]:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    pub = d / "commitment.json"
    priv = d / "vault.PRIVATE.json"
    pub.write_text(json.dumps(vault["commitment"], indent=2))
    priv.write_text(json.dumps(vault, indent=1, ensure_ascii=False))
    return pub, priv
