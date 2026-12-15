"""Train the Reasoner's law head entirely inside the Microverse.

    python scripts/train_proposer.py --universes 120000 --steps 3000 --out runs/proposer
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from hindsight.labs.microverse import PRIOR, PRIOR_SIGNATURE, generate_dataset  # noqa: E402
from hindsight.labs.proposer import train_proposer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", type=int, default=120_000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/proposer")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    U = generate_dataset(args.universes, seed=11)
    print(f"{len(U)} microverses in {time.time() - t:.0f}s; prior signature {PRIOR_SIGNATURE}", flush=True)
    ck_path = out / "proposer.partial.pt"
    resume = None
    if ck_path.exists():
        resume = torch.load(ck_path, map_location="cpu", weights_only=False)
        if resume.get("prior_signature") != PRIOR_SIGNATURE or resume.get("universes") != len(U):
            resume = None  # a different pre-registered prior: never mix runs
        else:
            print(f"resuming from step {resume['step']}", flush=True)

    def checkpoint(model, opt, step, hist, gen):
        tmp = ck_path.with_suffix(".tmp")
        torch.save({"state": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": hist,
                    "rng": gen.get_state(), "prior_signature": PRIOR_SIGNATURE, "universes": len(U)}, tmp)
        tmp.replace(ck_path)

    model, hist = train_proposer(U, steps=args.steps, batch=args.batch, d=args.d, resume=resume, on_eval=checkpoint,
                                 log=lambda r: print(json.dumps(r), flush=True))
    torch.save({"state": model.state_dict(), "d": args.d, "prior": PRIOR, "prior_signature": PRIOR_SIGNATURE,
                "universes": len(U), "history": hist}, out / "proposer.pt")
    ck_path.unlink(missing_ok=True)
    print(f"saved {out / 'proposer.pt'} after {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
