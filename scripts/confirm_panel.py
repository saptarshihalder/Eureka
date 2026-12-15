"""Pre-registered confirmation of Prospective Influence on the 1850 idea panel.

    python scripts/confirm_panel.py prereg   freeze the panel, the judge's settings and the hypotheses
    python scripts/confirm_panel.py run      check that nothing changed, score every item, test the hypotheses

The panel (configs/panel_1850.json) was written before any of its ideas was scored, in words a
writer of 1850 could have used. The judge's settings were chosen on the separate 15-idea
development panel in scripts/run_demo.py by label-free criteria. `prereg` hashes the panel, the
settings, the analysis plan and the hypotheses into configs/prereg_1850.json. `run` refuses to
score if any of them changed, and reports every hypothesis as passed or failed, whatever the result.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from hindsight.clock import Window  # noqa: E402
from hindsight.reward.foresight import ForesightJudge, trend_follower_idea  # noqa: E402
from hindsight.reward.influence import (LexicalFuture, PIConfig, ProspectiveInfluence, auc,  # noqa: E402
                                        perm_test_auc, spearman)
from hindsight.reward.panel import (load_panel, period_vocabulary, preregister, verify_prereg,  # noqa: E402
                                    vocabulary_violations)

PANEL = ROOT / "configs" / "panel_1850.json"
PREREG = ROOT / "configs" / "prereg_1850.json"
OUT = ROOT / "reports" / "confirm_1850.json"
CUTOFF, FUTURE_CUTS = 1850, [1870, 1890, 1910]
CFG = PIConfig(params="head", whiten=True, null_rank=8, trend=True, chunks_per_doc=12, seed=0)
GOOD, BAD = ["discovery", "ahead"], ["fad", "vague", "trend"]
N_PERM, N_BOOT, SPLIT_SEED = 20000, 10000, 1

ANALYSIS = {
    "primary_statistic": "score_struct: mean over the three future windows of the structural z-score (the idea's "
                         "whitened gradient cosine with the future books, minus that of its own word shuffles, after "
                         "removing the directions knowable in 1850), calibrated against length-matched pre-1850 passages",
    "judge": "Prospective Influence on the 1850 core, output layer only (params=head), Adam-style whitening",
    "selection": "settings chosen on the 15-idea development panel by label-free criteria: Chrono-AUC did not "
                 "separate the variants beyond noise (0.51-0.60, standard error about 0.05), so the reliability gate "
                 "decided; the output-layer structural score was the only one with split-half Spearman of at least 0.9",
    "groups": {"good": GOOD, "bad": BAD, "past": ["past"]},
    "past_books": "the 23 held-out books dated up to 1850, sorted by year and dealt target, null, probe, target",
    "future_windows": "1850-1870, 1870-1890, 1890-1910: every dated book in each window, train and eval splits",
    "trend_items": "word lists from trend_follower_idea on the train split, as specified in the panel",
    "split_half": f"the books of each window split in two at random (seed {SPLIT_SEED}); every item scored on each half",
    "permutations": N_PERM,
    "bootstrap": N_BOOT,
    "comparators": {
        "lexical": "LexicalFuture: mean log ratio of each word's future to past frequency, same books, no model",
        "in_context": "ForesightJudge alpha_struct, built as in the demo (48 chunks of 96 tokens, 8 nulls, 2 shuffles)",
    },
    "vocabulary_rule": "every lowercase word of 4+ letters occurs at least 3 times in the books dated 1850 or earlier",
}
HYPOTHESES = [
    "H1 discrimination: the AUC of the primary statistic for good (discovery, ahead) above bad (fad, vague, trend) "
    "exceeds 0.5, one-sided permutation p < 0.05.",
    "H2 beats the blind baseline: that AUC exceeds the lexical baseline's AUC on the same items, one-sided paired "
    "bootstrap over items p < 0.05.",
    "H3 reliability: the Spearman correlation of the primary statistic between the two book halves, over all 70 "
    "items, is at least 0.9.",
    "H4 novelty: the AUC of discovery above past (established before 1850) exceeds 0.5, one-sided permutation "
    "p < 0.05.",
    "H5 attribution: for discovery ideas whose footprint pattern matches at least 3 future books and misses at least "
    "3, the structural per-book attribution ranks the footprint books above the others: more than half of the "
    "footprint AUCs exceed 0.5, one-sided sign test p < 0.05.",
]


def ctx_and_items():
    import run_demo as RD

    ctx = RD.Ctx()
    panel = load_panel(PANEL)
    items = [(i["label"], i["name"], i["text"], i.get("footprint")) for i in panel["ideas"]]
    for spec in panel["trend"]:
        text = trend_follower_idea(ctx.docs_between(*spec["older"], "train"), ctx.docs_between(*spec["recent"], "train"),
                                   k=spec["k"])
        items.append(("trend", spec["name"], text, None))
    return ctx, items


def judges(ctx):
    wins = [Window(a, b) for a, b in zip([CUTOFF] + FUTURE_CUTS[:-1], FUTURE_CUTS)]
    fut = [ctx.docs_between(w.start, w.end, "eval") + ctx.docs_between(w.start, w.end, "train") for w in wins]
    past = sorted(ctx.eval_docs[CUTOFF], key=lambda d: d.year)
    tgt, nul, prb = [], [], []
    for i, d in enumerate(past):
        (tgt, nul, prb, tgt)[i % 4].append(d)
    pi = ProspectiveInfluence(ctx.model(CUTOFF), ctx.tok, CUTOFF, tgt, nul, prb, wins, fut, CFG)
    lex = LexicalFuture(ctx.docs_between(-10000, CUTOFF, "train") + ctx.docs_between(-10000, CUTOFF, "eval"),
                        [d for f in fut for d in f])
    ic = ForesightJudge.build(ctx.model(CUTOFF), [ctx.model(c) for c in FUTURE_CUTS], None, ctx.tok, CUTOFF,
                              Window(1820, CUTOFF), ctx.docs_between(1820, CUTOFF), wins,
                              [ctx.docs_between(w.start, w.end) for w in wins],
                              n_chunks=48, chunk_len=96, n_null=8, n_shuffle=2)
    return pi, lex, ic


def paired_bootstrap(a_good, a_bad, b_good, b_bad, n: int, seed: int = 0) -> tuple[float, float, float]:
    """One-sided p for AUC(a) > AUC(b), resampling items (the same draw for both statistics)."""
    rng = np.random.default_rng(seed)
    a_good, a_bad, b_good, b_bad = map(np.asarray, (a_good, a_bad, b_good, b_bad))
    diffs = np.empty(n)
    for i in range(n):
        g = rng.integers(0, len(a_good), len(a_good))
        b = rng.integers(0, len(a_bad), len(a_bad))
        diffs[i] = auc(a_good[g], a_bad[b]) - auc(b_good[g], b_bad[b])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs <= 0)), float(lo), float(hi)


def sign_test_p(wins: int, n: int) -> float:
    from scipy.stats import binomtest

    return float(binomtest(wins, n, 0.5, alternative="greater").pvalue) if n else 1.0


def cmd_prereg():
    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists: a pre-registration is written once")
    rec = preregister(PANEL, CFG.to_dict(), HYPOTHESES, PREREG, analysis=ANALYSIS)
    print(json.dumps({k: rec[k] for k in ("panel_sha256", "config_sha256", "record_sha256", "created_utc")}, indent=1))


def cmd_run():
    rec = verify_prereg(PREREG, PANEL, CFG.to_dict())
    if rec.get("analysis") != json.loads(json.dumps(ANALYSIS)) or rec.get("hypotheses") != HYPOTHESES:
        raise SystemExit("the analysis plan or the hypotheses differ from the pre-registration")
    torch.manual_seed(0)
    t0 = time.time()
    ctx, items = ctx_and_items()
    vocab = period_vocabulary(ctx.docs_between(-10000, CUTOFF + 1, "train") + ctx.docs_between(-10000, CUTOFF + 1, "eval"),
                              CUTOFF)
    bad_words = {name: v for lab, name, text, _ in items if (v := vocabulary_violations(text, vocab))}
    print(f"vocabulary violations: {bad_words or 'none'}", flush=True)
    pi, lex, ic = judges(ctx)
    print(f"judges built in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for lab, name, text, fp in items:
        s = pi.score(text)
        f = ic.score(text)
        row = {"label": lab, "name": name, "text": text, "footprint": fp, "pi": s.score_struct, "pi_plain": s.score,
               "pi_z_struct": [float(z) for z in s.z_struct], "pi_verdict": s.verdict_struct, "lexical": lex.score(text),
               "in_context": f.alpha_struct, "in_context_verdict": f.verdict_struct}
        rows.append(row)
        print(f"  {name:34s} {lab:9s} PI={row['pi']:+.2f} lex={row['lexical']:+.3f} ic={row['in_context']:+.4f}",
              flush=True)

    halves = pi.split_halves(seed=SPLIT_SEED)
    half_scores = []
    for h in halves:
        pi.set_subset(h)
        half_scores.append([pi.score(r["text"]).score_struct for r in rows])
    pi.set_subset(None)
    for r, a, b in zip(rows, *half_scores):
        r["pi_half_a"], r["pi_half_b"] = a, b

    for r in rows:
        if r["label"] == "discovery" and r["footprint"]:
            mask = pi.footprint(r["footprint"])
            hit = int(sum(m.sum() for m in mask))
            miss = int(sum((~m).sum() for m in mask))
            r["footprint_books"] = hit
            if hit >= 3 and miss >= 3:
                r["footprint_auc"] = pi.footprint_auc(pi.attribution(r["text"], structural=True), mask)

    def col(key, labels):
        return [r[key] for r in rows if r["label"] in labels]

    res = {"n_items": len(rows), "counts": {lab: sum(r["label"] == lab for r in rows) for lab in GOOD + BAD + ["past"]}}
    for key in ("pi", "pi_plain", "lexical", "in_context"):
        g, b = col(key, GOOD), col(key, BAD)
        d, p = col(key, ["discovery"]), col(key, ["past"])
        res[key] = {"auc_good_bad": auc(g, b), "p_good_bad": perm_test_auc(g, b, n=N_PERM),
                    "auc_discovery_past": auc(d, p), "p_discovery_past": perm_test_auc(d, p, n=N_PERM),
                    "mean_by_label": {lab: float(np.mean(col(key, [lab]))) for lab in GOOD + BAD + ["past"]}}
    p2, lo, hi = paired_bootstrap(col("pi", GOOD), col("pi", BAD), col("lexical", GOOD), col("lexical", BAD), N_BOOT)
    p2ic, loic, hiic = paired_bootstrap(col("pi", GOOD), col("pi", BAD), col("in_context", GOOD), col("in_context", BAD),
                                        N_BOOT, seed=1)
    rel = spearman(half_scores[0], half_scores[1])
    fps = [r["footprint_auc"] for r in rows if "footprint_auc" in r]
    fp_wins = sum(a > 0.5 for a in fps)
    res["H"] = {
        "H1": {"auc": res["pi"]["auc_good_bad"], "p": res["pi"]["p_good_bad"],
               "passed": res["pi"]["auc_good_bad"] > 0.5 and res["pi"]["p_good_bad"] < 0.05},
        "H2": {"auc_pi": res["pi"]["auc_good_bad"], "auc_lexical": res["lexical"]["auc_good_bad"], "p": p2,
               "diff_ci95": [lo, hi], "passed": p2 < 0.05},
        "H3": {"spearman": rel, "passed": rel >= 0.9},
        "H4": {"auc": res["pi"]["auc_discovery_past"], "p": res["pi"]["p_discovery_past"],
               "passed": res["pi"]["auc_discovery_past"] > 0.5 and res["pi"]["p_discovery_past"] < 0.05},
        "H5": {"n": len(fps), "above_half": fp_wins, "mean_auc": float(np.mean(fps)) if fps else float("nan"),
               "p": sign_test_p(fp_wins, len(fps)), "passed": bool(fps) and sign_test_p(fp_wins, len(fps)) < 0.05},
    }
    res["pi_vs_in_context"] = {"p": p2ic, "diff_ci95": [loic, hiic]}
    res["verdicts"] = {lab: {v: sum(r["pi_verdict"] == v for r in rows if r["label"] == lab)
                             for v in sorted({r["pi_verdict"] for r in rows})} for lab in GOOD + BAD + ["past"]}
    out = {"prereg_record_sha256": rec["record_sha256"], "prereg_created_utc": rec.get("created_utc"),
           "vocabulary_violations": bad_words, "results": res, "rows": rows, "wall_s": round(time.time() - t0, 1)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    for h, v in res["H"].items():
        print(h, "PASSED" if v["passed"] else "failed", {k: v[k] for k in v if k != "passed"})
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    {"prereg": cmd_prereg, "run": cmd_run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
