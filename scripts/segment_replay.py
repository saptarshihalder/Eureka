"""Segment replay across thread counts: where is the noise floor, and does one leaked sequence clear it?

On the same software and thread count, CPU training is bit-exact, so the replay audit compares
weight hashes. A different thread count changes the order of floating-point sums, as different
hardware would, and an honest replay then lands near the recorded weights instead of on them.
This experiment trains the 1850 cartridge's last 120 steps with a checkpoint every 30 and:

1. replays every segment of the honest run on the training thread count (expected: exact) and on
   other thread counts, plainly and with the routing witness (the recorded memory-slot choices);
2. replays the honest run whole, without checkpoints, on the other thread counts, to show how the
   noise grows when nothing resets it;
3. trains leaked runs that differ from the honest one in a single batch: 1, 4 or 16 of its 16
   sequences replaced by text from a book of 1851-1870, with every random draw unchanged, at the
   first, middle or last step of the second segment. The forger publishes the slot choices the
   honest batch would have made at that step, so the witness itself looks clean;
4. a naive forger, who publishes the slot choices training really made, for comparison;
5. reports each leak's replay distance against the noise floor of each kind of replay, and how many
   leaked sequences a tolerance set at the floor would let through per segment (the spoofing
   problem of Fang et al. 2023).

    python scripts/segment_replay.py        # writes reports/segment_replay.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_demo as RD  # noqa: E402
from hindsight.audit.leak_power import doc_chunks  # noqa: E402
from hindsight.audit.replay import (_trainable_vector, leaked_batch, segment_audit, train_recorded,  # noqa: E402
                                   train_segmented)
from hindsight.data.shards import TokenStream  # noqa: E402
from hindsight.train.pretrain import TrainConfig  # noqa: E402

OUT = ROOT / "reports" / "segment_replay.json"
RECIPE = dict(steps=120, batch_size=16, seq_len=128, lr=3e-3, warmup=10, seed=100, replay_frac=0.0,
              value_lr_mult=10.0, log_every=10_000)
EVERY = 30
TRAIN_THREADS = 4
AUDIT_THREADS = (1, 2)
EPS = 1e-4                                                   # near-tie allowance for a recorded slot choice
LEAKS = [(45, 1), (45, 4), (45, 16), (30, 1), (59, 1)]      # (step, sequences swapped into that step's batch)


def audit(rec, snaps, base, past, threads: int, witness: bool, only: list[int] | None = None) -> list[dict]:
    torch.set_num_threads(threads)
    a = segment_audit(rec, snaps, base, past, only=only, witness=witness, eps=EPS)
    torch.set_num_threads(TRAIN_THREADS)
    assert a["checkpoints_match"] and a["checkpoints_unchanged"] and a["base_matches"] and a["stream_matches"]
    return a["segments"]


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(TRAIN_THREADS)
    ctx = RD.Ctx()
    base = ctx.model(1850)
    past = TokenStream.load(RD.CLOCK / "shards" / "train_1850.npz")
    fut = sorted(ctx.docs_between(1850, 1870, "eval") + ctx.docs_between(1850, 1870, "train"), key=lambda d: d.doc_id)
    book = next(d for d in fut if len(d.text) >= 200_000)
    windows = doc_chunks([book], ctx.tok, k=16, seq=RECIPE["seq_len"], seed=11)[0]
    cfg = TrainConfig(**RECIPE)
    res: dict = {"recipe": RECIPE, "every": EVERY, "train_threads": TRAIN_THREADS, "audit_threads": list(AUDIT_THREADS),
                 "eps": EPS, "torch": torch.__version__,
                 "leak_book": {"doc": book.doc_id, "year": book.year, "chars": len(book.text)}}

    _, rec0 = train_recorded(base, past, cfg)
    _, rec, snaps = train_segmented(base, past, cfg, EVERY, witness=True)
    res["segmented_equals_continuous"] = rec.weights_sha256 == rec0.weights_sha256
    res["witness_bytes_per_step"] = int(sum(a.nbytes for a in snaps[0]["witness"]) // EVERY)
    res["honest"] = {}
    for mode in ("plain", "witness"):
        for th in (TRAIN_THREADS,) + AUDIT_THREADS:
            segs = audit(rec, snaps, base, past, th, witness=mode == "witness")
            res["honest"][f"{mode}_threads_{th}"] = segs
            print(f"honest, {mode}, {th} threads:", [f"{s['rel_dist']:.2e}" for s in segs],
                  [s.get("flips", "-") for s in segs], flush=True)
    for mode in ("plain", "witness"):
        floor = [s["rel_dist"] for th in AUDIT_THREADS for s in res["honest"][f"{mode}_threads_{th}"]]
        res[f"noise_floor_{mode}"] = {"max": max(floor), "median": float(np.median(floor)), "n": len(floor)}
    wit = [s for th in AUDIT_THREADS for s in res["honest"][f"witness_threads_{th}"]]
    res["honest_witness"] = {"flips": sum(s["flips"] for s in wit), "max_gap": max(s["max_gap"] for s in wit),
                             "all_ok": all(s["witness_ok"] and s["witness_matches"] and s["witness_used"] for s in wit)}

    # the same run replayed whole on other thread counts, without checkpoints: nothing resets the drift
    wh = _trainable_vector(snaps[-1]["model"], base, "cartridge")
    w0 = _trainable_vector(snaps[0]["model"], base, "cartridge")
    res["whole_run"] = {}
    for th in AUDIT_THREADS:
        torch.set_num_threads(th)
        m, _ = train_recorded(base, past, cfg)
        torch.set_num_threads(TRAIN_THREADS)
        wr = _trainable_vector(m.state_dict(), base, "cartridge")
        res["whole_run"][f"threads_{th}"] = float((wr - wh).norm() / (wh - w0).norm())
    print("whole run:", res["whole_run"], flush=True)

    res["leaks"] = []
    fp, fw = res["noise_floor_plain"]["max"], res["noise_floor_witness"]["max"]
    for n, (step, rows) in enumerate(LEAKS):
        _, rec_l, snaps_l = train_segmented(base, past, cfg, EVERY, witness=True,
                                            hook_factory=leaked_batch(step, rows, windows))
        seg = step // EVERY
        row = {"step": step, "sequences": rows, "tokens": rows * RECIPE["seq_len"], "segment": seg}
        for mode in ("plain", "witness"):
            same = audit(rec_l, snaps_l, base, past, TRAIN_THREADS, witness=mode == "witness",
                         only=None if n == 0 else [seg])
            other = audit(rec_l, snaps_l, base, past, AUDIT_THREADS[0], witness=mode == "witness", only=[seg])[0]
            s_seg = next(s for s in same if s["segment"] == seg)
            floor = fp if mode == "plain" else fw
            row[mode] = {"same_threads": s_seg["rel_dist"], f"threads_{AUDIT_THREADS[0]}": other["rel_dist"],
                         "margin_over_floor": other["rel_dist"] / floor,
                         "sequences_hidden_per_segment_at_floor": rows * floor / max(s_seg["rel_dist"], 1e-30)}
            if mode == "witness":
                row[mode].update(witness_ok=other["witness_ok"], max_gap=other["max_gap"], flips=other["flips"])
            if n == 0:
                row[mode]["all_segments_same_threads"] = [s["rel_dist"] for s in same]
        res["leaks"].append(row)
        print(f"leak step {step} rows {rows}: plain {row['plain']['margin_over_floor']:,.1f}x, witness "
              f"{row['witness']['margin_over_floor']:,.1f}x the floor; witness ok {row['witness']['witness_ok']}",
              flush=True)

    # a naive forger publishes the slot choices training really made at the leaked step
    _, rec_n, snaps_n = train_segmented(base, past, cfg, EVERY, witness=True,
                                        hook_factory=leaked_batch(45, 1, windows, clean_witness=False))
    naive = audit(rec_n, snaps_n, base, past, TRAIN_THREADS, witness=True, only=[1])[0]
    res["naive_forger"] = {k: naive[k] for k in ("rel_dist", "flips", "max_gap", "witness_ok")}
    print("naive forger:", res["naive_forger"], flush=True)
    res["wall_s"] = round(time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("segmented_equals_continuous", "noise_floor_plain", "noise_floor_witness",
                                          "honest_witness", "whole_run", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
