"""Build era shards and train the rolling clock (CPU-sized by default).

    python scripts/train_clock.py --docs data/clean/pg19_demo_dated.jsonl --out runs/clock

Steps: period tokenizer (base era only) -> cross-era dedup -> per-era doc splits ->
secret-sharer carriers planted in one era -> token streams -> rolling clock.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from hindsight.clock import Clock, Taint, Window  # noqa: E402
from hindsight.data.canaries import carrier_documents, make_secret_canaries  # noqa: E402
from hindsight.data.document import load_jsonl  # noqa: E402
from hindsight.data.shards import TokenStream, build_stream, dedup_across_time, docs_in, split_docs  # noqa: E402
from hindsight.data.tokenizer import PeriodTokenizer, tokenizer_leak_report  # noqa: E402
from hindsight.model.chronoformer import ChronoConfig  # noqa: E402
from hindsight.train.pretrain import ClockPlan, TrainConfig, run_rolling_clock  # noqa: E402

PROBE_WORDS = ["electron", "radioactivity", "relativity", "quantum", "photon", "Einstein", "spectrum",
               "evolution", "telegraph", "oxygen", "gravitation", "selection", "species", "ether"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="data/clean/pg19_demo_dated.jsonl")
    ap.add_argument("--out", default="runs/clock")
    ap.add_argument("--cutoffs", default="1850,1870,1890,1910,1918")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--base-steps", type=int, default=1500)
    ap.add_argument("--era-steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--canary-era", type=int, default=1870)
    ap.add_argument("--canary-repeats", default="1,8,64,256")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--era-lr", type=float, default=3e-3)
    ap.add_argument("--value-lr-mult", type=float, default=10.0,
                    help="learning-rate multiplier for memory values (sparse slots need a larger step)")
    ap.add_argument("--eras-only", action="store_true",
                    help="keep the tokenizer, shards, core and base cartridge in --out; retrain the later eras")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "train.log").open("a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t0 = time.time()
    clock = Clock([int(c) for c in args.cutoffs.split(",")])
    if args.eras_only:
        tok = PeriodTokenizer.load(out / "tokenizer")
        train = {c: TokenStream.load(out / "shards" / f"train_{c}.npz") for c in clock.cutoffs}
        evals = {c: TokenStream.load(out / "shards" / f"eval_{c}.npz") for c in clock.cutoffs}
        log(f"eras-only: reusing tokenizer, shards, core and base cartridge in {out}")
    else:
        tok, train, evals = build_data(args, clock, out, log)
    mcfg = ChronoConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
                        n_heads=max(2, args.d_model // 32), n_kv_heads=2, d_ff=int(args.d_model * 8 / 3) // 16 * 16,
                        max_seq_len=max(256, args.seq), memory_layers=(args.layers // 2,), mem_n_keys=48,
                        mem_heads=2, mem_topk=16, mem_key_dim=96)
    plan = ClockPlan(cutoffs=clock.cutoffs, model=mcfg,
                     base=TrainConfig(steps=args.base_steps, batch_size=args.batch, seq_len=args.seq, lr=3e-3),
                     era=TrainConfig(steps=args.era_steps, batch_size=args.batch, seq_len=args.seq, lr=args.era_lr,
                                     warmup=20, replay_frac=0.25, value_lr_mult=args.value_lr_mult),
                     out_dir=str(out), canary_era=args.canary_era)
    log(f"era training: lr {args.era_lr}, memory values x{args.value_lr_mult}")
    res = run_rolling_clock(plan, train, evals, log=log, resume_base=args.eras_only)
    log(f"done in {time.time() - t0:.0f}s: {res.cartridges}")


def build_data(args, clock: Clock, out: Path, log):
    docs = [d for d in load_jsonl(args.docs) if d.decision != "quarantine" and d.year and d.year <= clock.cutoffs[-1]]
    docs, dup_notes = dedup_across_time(docs)
    log(f"{len(docs)} dated docs after dedup ({len(dup_notes)} near-duplicates dropped, "
        f"{sum(n['conflict'] for n in dup_notes)} with date conflicts)")
    (out / "dedup.json").write_text(json.dumps(dup_notes, indent=1))

    eras = clock.eras()
    split = {}
    for w in eras:
        era_docs = docs_in(docs, w)
        tr, ev = split_docs(era_docs, eval_frac=0.15, seed=w.end)
        split[w.end] = (tr, ev)
        log(f"era {w}: {len(tr)} train docs, {len(ev)} eval docs, "
            f"{sum(len(d.text) for d in tr) / 1e6:.1f} MB train text")

    # Period tokenizer: base-era training text only.
    base_tr = split[clock.base][0]
    tok_taint = Taint().absorb(max(d.year for d in base_tr), f"tokenizer:text<={clock.base}")
    tok = PeriodTokenizer.train((d.text for d in base_tr), args.vocab, tok_taint)
    tok.save(out / "tokenizer")
    leak = tokenizer_leak_report(tok, PROBE_WORDS)
    (out / "tokenizer_probe.json").write_text(json.dumps(leak, indent=1, ensure_ascii=False))
    log("period tokenizer pieces: " + ", ".join(f"{r['word']}={r['pieces']}" for r in leak))

    # Secret-sharer carriers planted in one era (to calibrate the leak audit).
    canaries = make_secret_canaries([int(x) for x in args.canary_repeats.split(",")])
    filler = []
    rng = random.Random(0)
    for d in split[args.canary_era][0][:20]:
        paras = [p for p in d.text.split("\n\n") if 200 < len(p) < 800]
        filler += rng.sample(paras, min(10, len(paras)))
    carriers = carrier_documents(canaries, filler, year=args.canary_era - 1)
    split[args.canary_era] = (split[args.canary_era][0] + carriers, split[args.canary_era][1])
    (out / "secret_canaries.json").write_text(json.dumps([c.__dict__ for c in canaries], indent=1))

    train, evals = {}, {}
    for w in eras:
        tr, ev = split[w.end]
        train[w.end] = build_stream(tr, tok)
        evals[w.end] = build_stream(ev, tok)
        train[w.end].save(out / "shards" / f"train_{w.end}.npz")
        evals[w.end].save(out / "shards" / f"eval_{w.end}.npz")
        log(f"era {w}: {len(train[w.end]) / 1e6:.2f}M train tokens, {len(evals[w.end]) / 1e6:.2f}M eval tokens")
    (out / "splits.json").write_text(json.dumps(
        {str(k): {"train": [d.doc_id for d in v[0]], "eval": [d.doc_id for d in v[1]]} for k, v in split.items()}, indent=1))

    return tok, train, evals


if __name__ == "__main__":
    main()
