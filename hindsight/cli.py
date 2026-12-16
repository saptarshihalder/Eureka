"""Command line for Hindsight.

    hindsight judge "IDEA" ["IDEA" ...] [--cutoff 1850]   score ideas with the judge frozen at a cutoff
    hindsight links [--year 1850] [--top 25]              which concepts will meet in the next 20 years
    hindsight lab [WORLD] [--budget 300] [--search hybrid] rediscover a law from an Era Lab's data
    hindsight demo [--quick] [--only SECTIONS]            run the demo, write runs/demo/REPORT.md
    hindsight confirm                                     the pre-registered confirmation of the judge
    hindsight jump [score|register|predict]               the jump test: 1899 inputs, later measurements
    hindsight page                                        rebuild the explainer page from the demo results

`judge`, `links` and `demo` need the dated corpus (scripts/fetch_corpus.py, then
scripts/run_firewall.py) and the trained clock in runs/clock.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _scripts():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))


def _future_windows(ctx, cutoff: int, n: int = 3):
    from .clock import Window

    if cutoff not in ctx.cutoffs:
        raise SystemExit(f"--cutoff must be one of {ctx.cutoffs}")
    nxt = ctx.cutoffs[ctx.cutoffs.index(cutoff) + 1:][:n]
    if not nxt:
        raise SystemExit(f"no books after {cutoff} to judge against")
    return [Window(a, b) for a, b in zip([cutoff] + nxt[:-1], nxt)]


def cmd_judge(args) -> None:
    _scripts()
    import run_demo as RD

    from .reward.influence import LexicalFuture, PIConfig, ProspectiveInfluence
    from .reward.panel import period_vocabulary, vocabulary_violations

    ctx = RD.Ctx()
    wins = _future_windows(ctx, args.cutoff)
    fut = [ctx.docs_between(w.start, w.end, "eval") + ctx.docs_between(w.start, w.end, "train") for w in wins]
    past = sorted(ctx.eval_docs[args.cutoff], key=lambda d: d.year)
    tgt, nul, prb = [], [], []
    for i, d in enumerate(past):
        (tgt, nul, prb, tgt)[i % 4].append(d)
    cfg = PIConfig(params="head", whiten=True, null_rank=8, trend=True, chunks_per_doc=12)
    pi = ProspectiveInfluence(ctx.model(args.cutoff), ctx.tok, args.cutoff, tgt, nul, prb, wins, fut, cfg,
                              log=lambda *a: None)
    every = [d for v in ctx.train_docs.values() for d in v] + [d for v in ctx.eval_docs.values() for d in v]
    lex = LexicalFuture([d for d in every if d.year is not None and d.year <= args.cutoff], [d for f in fut for d in f])
    vocab = period_vocabulary(every, args.cutoff)
    print(f"judge frozen at {args.cutoff}; future windows: {', '.join(f'{w.start}-{w.end}' for w in wins)}")
    print("note: with the 2.4M-parameter demo core this judge failed its pre-registered test (BLUEPRINT.md, "
          "section 4); read the numbers as a demonstration of the machinery, not as a verdict on the idea.")
    for idea in args.ideas:
        s = pi.score(idea)
        print(f"\n{idea}\n  structural z by window: {', '.join(f'{z:+.2f}' for z in s.z_struct)}"
              f"   mean {s.score_struct:+.2f}   verdict: {s.verdict_struct}")
        print(f"  plain z by window:      {', '.join(f'{z:+.2f}' for z in s.z)}   mean {s.score:+.2f}")
        print(f"  lexical baseline (no model): {lex.score(idea):+.3f}")
        rare = vocabulary_violations(idea, vocab)
        if rare:
            print(f"  warning: words rare before {args.cutoff}: {', '.join(rare)}. The wording may carry the future "
                  "in it; say it as a writer of the time would.")


def cmd_links(args) -> None:
    _scripts()
    import numpy as np
    import run_demo as RD

    from .links.swanson import (Combiner, all_unlinked_pairs, auc, build_slice, candidate_pairs, graph_features,
                                labels_for, precision_at)

    ctx = RD.Ctx()
    docs = [d for v in ctx.train_docs.values() for d in v] + [d for v in ctx.eval_docs.values() for d in v]
    names = ["common neighbours", "Adamic-Adar", "resource allocation", "Jaccard", "preferential attachment", "momentum"]
    sl0 = build_slice(docs, args.year - args.horizon, args.horizon)
    p0, y0 = candidate_pairs(sl0, seed=args.year - args.horizon)
    comb = Combiner(names).fit(graph_features(sl0, p0), y0)
    sl = build_slice(docs, args.year, args.horizon)
    pairs = all_unlinked_pairs(sl)
    s = comb.score(graph_features(sl, pairs))
    y = labels_for(sl, pairs)
    top = np.argsort(-s)[: args.top]
    print(f"{len(pairs):,} concept pairs unlinked in the books up to {args.year}; the {args.top} most likely to meet "
          f"by {args.year + args.horizon} (* = they did, in this corpus):")
    for k in top:
        print(f"  {sl.concepts[pairs[k][0]]} + {sl.concepts[pairs[k][1]]}{'  *' if y[k] else ''}")
    if y.any():
        print(f"AUC {auc(s, y):.3f}; precision in the top 100 {precision_at(s, y, 100):.2f} "
              f"(base rate {y.mean():.3f})")


def _proposer():
    """The microverse law proposer, if it has been trained (scripts/train_proposer.py)."""
    p = ROOT / "runs" / "proposer" / "proposer.pt"
    if not p.exists():
        return None
    import torch

    from .labs.proposer import LawProposer

    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = LawProposer(d=ck["d"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def cmd_lab(args) -> None:
    from .labs.structured import hybrid_discover, structured_discover
    from .labs.worlds import WORLDS, rel_err

    if not args.world:
        for k, w in WORLDS.items():
            print(f"  {k:16s} {w.discovery_year}  " + ("(a trap: no true law)" if w.truth is None else ""))
        return
    w = WORLDS[args.world]
    d = w.data(args.seed, args.year)
    ok = (lambda L: rel_err(L.predict(d.X_test), d.y_test) <= w.tol) if w.truth is not None else None
    if args.search == "hybrid":
        r = hybrid_discover(d.X, d.y, d.sigma, budget=args.budget, proposer=_proposer(), success=ok, seed=args.seed)
    else:
        r = structured_discover(d.X, d.y, d.sigma, budget=args.budget, success=ok, seed=args.seed)
    print(f"{args.world}: {len(d.y)} measurements; {r.n_evaluated} hypotheses in {r.wall_s:.1f}s")
    if args.search == "hybrid":
        print(f"  structured fit p = {r.gof_p:.3g}: " + ("rejected, so the general search ran; the law below came from "
                                                        f"the {r.stage} search" if r.escalated else "kept"))
    print(f"  law: {r.best.describe(w.names)}   (MDL {r.best.mdl:.1f} bits)")
    if ok is not None:
        print(f"  extrapolates to the later measurements: {'yes' if r.final_success else 'no'} "
              f"(median relative error {rel_err(r.best.predict(d.X_test), d.y_test):.3g}, allowed {w.tol})")


def cmd_demo(args) -> None:
    _scripts()
    import run_demo as RD

    sys.argv = ["run_demo.py"] + (["--quick"] if args.quick else []) + (["--only", args.only] if args.only else [])
    RD.main()


def cmd_confirm(args) -> None:
    _scripts()
    import confirm_panel

    confirm_panel.cmd_run()


def cmd_jump(args) -> None:
    _scripts()
    import jump_test as JT

    if args.step == "register":
        JT.cmd_register(args.force)
    elif args.step == "score":
        JT.cmd_score()
    else:
        print(JT.predict()[1])


def cmd_page(args) -> None:
    _scripts()
    import build_page

    build_page.main()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hindsight", description="A time-locked language model, graded by the future.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("judge", help="score ideas with the judge frozen at a cutoff")
    p.add_argument("ideas", nargs="+")
    p.add_argument("--cutoff", type=int, default=1850)
    p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("links", help="which concepts will meet in the next 20 years")
    p.add_argument("--year", type=int, default=1850)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--top", type=int, default=25)
    p.set_defaults(fn=cmd_links)
    p = sub.add_parser("lab", help="rediscover a law from an Era Lab's data (no WORLD: list them)")
    p.add_argument("world", nargs="?")
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--year", type=int, default=None, help="the lab's year (only some worlds change with it)")
    p.add_argument("--search", choices=["hybrid", "structured"], default="hybrid",
                   help="hybrid: structured families first, a general search if the era's data reject them")
    p.set_defaults(fn=cmd_lab)
    p = sub.add_parser("demo", help="run the demo and write runs/demo/REPORT.md")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="")
    p.set_defaults(fn=cmd_demo)
    sub.add_parser("confirm", help="the pre-registered confirmation of the judge").set_defaults(fn=cmd_confirm)
    p = sub.add_parser("jump", help="the jump test: predictions from 1899 inputs, scored against later measurements")
    p.add_argument("step", nargs="?", choices=["score", "register", "predict"], default="score")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_jump)
    sub.add_parser("page", help="rebuild the explainer page").set_defaults(fn=cmd_page)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
