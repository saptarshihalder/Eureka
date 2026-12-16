"""Hindsight end-to-end demo (CPU). Writes runs/demo/REPORT.md and runs/demo/results.json.

    python scripts/run_demo.py [--quick]

Requires runs/clock (scripts/train_clock.py) and, for the neural arm of the Era Labs,
runs/proposer (scripts/train_proposer.py). Every section is independent: a failure is
recorded in the report instead of stopping the run.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from hindsight.arena.tasks import (TaskResult, avogadro_from_law, credit, grade_existence_hydrogen,  # noqa: E402
                                   leaderboard_entry, moseley_gap_solver, postulate_selection, predicted_series,
                                   save_leaderboard, scorecard)
from hindsight.audit.leak_probe import contingency_audit, exposure  # noqa: E402
from hindsight.clock import Taint, TemporalLeakError, Window, assert_clean  # noqa: E402
from hindsight.data.canaries import SecretCanary  # noqa: E402
from hindsight.data.document import load_jsonl  # noqa: E402
from hindsight.data.shards import TokenStream  # noqa: E402
from hindsight.data.tokenizer import PeriodTokenizer  # noqa: E402
from hindsight.labs.expr import Expr, fit_law  # noqa: E402
from hindsight.labs.microverse import PRIOR_SIGNATURE, complexity_matched_controls  # noqa: E402
from hindsight.labs.search import discover  # noqa: E402
from hindsight.labs.structured import hybrid_discover, structured_discover  # noqa: E402
from hindsight.labs.worlds import WORLDS, EraLab, crucial_experiment, rel_err  # noqa: E402
from hindsight.model.chronoformer import Chronoformer  # noqa: E402
from hindsight.oracle.sealed import Prediction, reveal, save_vault, score, seal, verify  # noqa: E402
from hindsight.reward.delta_map import LN2, chunk_nll, delta_map, learned_words  # noqa: E402
from hindsight.reward.foresight import ForesightJudge, trend_follower_idea  # noqa: E402
from hindsight.train.rl import RLConfig, prequential_grpo  # noqa: E402

CLOCK = ROOT / "runs" / "clock"
BUDGET = 300
OUT = ROOT / "runs" / "demo"
DOCS = ROOT / "data" / "clean" / "pg19_demo_dated.jsonl"

R: dict = {}
MD: list[str] = []


def h(text: str) -> None:
    MD.append(text)


def section(name: str):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            print(f"== {name}", flush=True)
            try:
                fn(*a, **k)
                R.setdefault("timing_s", {})[name] = round(time.time() - t, 1)
            except Exception as e:  # noqa: BLE001 - keep the demo going, report honestly
                tb = traceback.format_exc()
                print(tb, flush=True)
                R.setdefault("errors", {})[name] = repr(e)
                h(f"\n> **Section failed:** `{e!r}` (traceback in results.json)\n")
                R.setdefault("tracebacks", {})[name] = tb[-2000:]
        return run
    return deco


def permutation_p(a: list[float], b: list[float]) -> float:
    """Exact one-sided p-value that mean(a) > mean(b) under label exchange."""
    import itertools

    pool = list(a) + list(b)
    obs = np.mean(a) - np.mean(b)
    n, hits, tot = len(a), 0, 0
    for idx in itertools.combinations(range(len(pool)), n):
        sa = [pool[i] for i in idx]
        sb = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1
        hits += (np.mean(sa) - np.mean(sb)) >= obs - 1e-12
    return hits / tot


# ------------------------------------------------------------------------------ loading
class Ctx:
    def __init__(self):
        meta = json.loads((CLOCK / "clock.json").read_text())
        self.cutoffs = [int(c) for c in meta["cutoffs"]]
        self.tok = PeriodTokenizer.load(CLOCK / "tokenizer")
        self.models: dict[int, Chronoformer] = {}
        splits = json.loads((CLOCK / "splits.json").read_text())
        wanted = {d for v in splits.values() for d in v["eval"] + v["train"]}
        docs = {d.doc_id: d for d in load_jsonl(DOCS) if d.doc_id in wanted}
        self.eval_docs = {int(k): [docs[i] for i in v["eval"] if i in docs] for k, v in splits.items()}
        self.train_docs = {int(k): [docs[i] for i in v["train"] if i in docs] for k, v in splits.items()}
        self.eval_streams = {c: TokenStream.load(CLOCK / "shards" / f"eval_{c}.npz") for c in self.cutoffs}

    def model(self, cutoff: int) -> Chronoformer:
        if cutoff not in self.models:
            m = Chronoformer.load(CLOCK / "core.pt", CLOCK / f"cartridge_{cutoff}.pt")
            m.eval()
            self.models[cutoff] = m
        return self.models[cutoff]

    def window(self, cutoff: int) -> Window:
        i = self.cutoffs.index(cutoff)
        return Window(self.cutoffs[i - 1] if i else -10_000, cutoff)

    def docs_between(self, lo: int, hi: int, which: str = "eval") -> list:
        pool = self.eval_docs if which == "eval" else self.train_docs
        return [d for v in pool.values() for d in v if d.year is not None and lo < d.year <= hi]


# ------------------------------------------------------------------------------ sections
@section("firewall")
def s_firewall(ctx: Ctx):
    rep = json.loads((ROOT / "data" / "clean" / "pg19_demo_dated.report.json").read_text())
    R["firewall"] = {k: rep[k] for k in ("n_in", "accepted", "redated", "quarantined", "boilerplate_snippets",
                                         "carbon_cv_mae")}
    h("## 1. The Archaeology Stack on real books\n")
    h(f"{rep['n_in']} PG-19 books catalogued 1551-1918 went in. **{rep['redated']} were re-dated later** "
      f"(never earlier), **{rep['quarantined']} quarantined**, {rep['accepted']} accepted as catalogued; "
      f"{rep['boilerplate_snippets']} pieces of digitiser boilerplate stripped. Stylometric carbon dating has an "
      f"out-of-fold error of {rep['carbon_cv_mae']:.0f} years per book.\n")
    h("| book | catalogue says | evidence says | why |\n|---|---|---|---|")
    for e in rep["examples_redated"][:10]:
        h(f"| {e['title'][:60]} | {e['claimed']} | **{e['resolved']}** | {', '.join(e['why'])} |")
    h("")
    q = [e for e in rep["examples_quarantined"] if e["year"] and e["year"] - e["claimed"] > 150][:6]
    if q:
        h("Quarantined because the text knows a much later world than its catalogue date (modern facsimile "
          "introductions, e-text notes): " +
          "; ".join(f"*{e['title'][:48]}* (catalogue {e['claimed']}, text knows {e['year']})" for e in q) + ".\n")


@section("tokenizer")
def s_tokenizer(ctx: Ctx):
    probe = json.loads((CLOCK / "tokenizer_probe.json").read_text())
    R["tokenizer_probe"] = probe
    h("## 2. Period tokenizer\n")
    h(f"Trained on base-era text only (vocab {ctx.tok.vocab_size}, taint {ctx.tok.taint.max_year:g}). Words the "
      "future made famous are not single tokens:\n")
    h("| word | pieces | split |\n|---|---|---|")
    for r in probe:
        h(f"| {r['word']} | {r['pieces']} | `{'|'.join(r['split'])}` |")
    h("")


@section("clock")
def s_clock(ctx: Ctx):
    m = ctx.model(ctx.cutoffs[0])
    R["params"] = m.count()
    h("## 3. Rolling clock: one frozen core, five cartridges\n")
    h(f"Core {m.count()['core']:,} params (trained on text <= {ctx.cutoffs[0]}, then frozen); each Time Cartridge "
      f"{m.count()['cartridge']:,} params. Provenance-ledger audits (mass written by text dated after the cutoff):\n")
    h("| cartridge | taint | audit at own cutoff | audit at previous cutoff |\n|---|---|---|---|")
    rows = []
    prev = None
    for c in ctx.cutoffs:
        ck = torch.load(CLOCK / f"cartridge_{c}.pt", map_location="cpu", weights_only=False)
        st = ck["ledger"]
        hist = st["hist"].to_dense()

        def audit(cut):
            first_bad = max(0, -(-(cut - st["start"]) // st["width"]))
            bad = hist[:, :, first_bad:]
            return int((bad.sum(-1) > 1e-6).sum()), float(bad.sum() / hist.sum())

        own = audit(c)
        prv = audit(prev) if prev else None
        rows.append({"cartridge": c, "taint": ck["taint"]["max_year"], "own": own, "prev": prv})
        prv_s = f"{prv[0]} slots, {prv[1]:.0%} of mass (expected: it read those years)" if prv else "n/a"
        h(f"| {c} | {ck['taint']['max_year']:g} | {'clean' if own[0] == 0 else f'LEAK {own[0]} slots'} | {prv_s} |")
        prev = c
    R["ledger_audits"] = rows
    h("")


@section("surprise_matrix")
def s_surprise(ctx: Ctx):
    chunks = {c: ctx.eval_streams[c].chunks(128, max_chunks=40, seed=1) for c in ctx.cutoffs}
    mat = {c: {e: float(chunk_nll(ctx.model(c), chunks[e]).mean() / LN2) for e in ctx.cutoffs} for c in ctx.cutoffs}
    R["surprise_matrix_bits_per_token"] = mat
    c0 = ctx.cutoffs[0]
    h("## 4. Surprise matrix (bits/token on held-out books)\n")
    h("Rows: cartridge (what the model has read). Columns: the era whose *unseen* books are read. Read down a "
      "column: surprise drops once a cartridge has read that era, and the 1850 column checks for forgetting.\n")
    h("| cartridge \\ books from | " + " | ".join(f"<= {e}" for e in ctx.cutoffs) + " |")
    h("|---" * (len(ctx.cutoffs) + 1) + "|")
    for c in ctx.cutoffs:
        h(f"| {c} | " + " | ".join(f"{mat[c][e]:.3f}" for e in ctx.cutoffs) + " |")
    h(f"\nBits per token saved relative to the {c0} cartridge (positive = less surprised):\n")
    h("| cartridge \\ books from | " + " | ".join(f"<= {e}" for e in ctx.cutoffs) + " |")
    h("|---" * (len(ctx.cutoffs) + 1) + "|")
    for c in ctx.cutoffs[1:]:
        h(f"| {c} | " + " | ".join(f"{mat[c0][e] - mat[c][e]:+.3f}" for e in ctx.cutoffs) + " |")
    old = ROOT / "runs" / "clock_lowlr"
    if old.exists():
        rows = []
        for c in ctx.cutoffs[1:]:
            mo = Chronoformer.load(CLOCK / "core.pt", old / f"cartridge_{c}.pt")
            mo.eval()
            b_old = float(chunk_nll(mo, chunks[c]).mean() / LN2)
            rows.append({"cartridge": c, "own_era_bits_lowlr": b_old, "own_era_bits_fixed": mat[c][c],
                         "base_bits_lowlr": float(chunk_nll(mo, chunks[c0]).mean() / LN2),
                         "base_bits_fixed": mat[c][c0], "cartridge_1850_bits": mat[c0][c]})
        R["value_lr_ablation"] = rows
        h("\nAblation: memory values at the core's learning rate (first run) against 10x (this run). Bits saved on "
          f"each era's own held-out books relative to the {c0} cartridge, and the cost on {c0} books:\n")
        h(f"| cartridge | saved, values at 1x | saved, values at 10x | <= {c0} books, 1x | <= {c0} books, 10x |")
        h("|---|---|---|---|---|")
        for r in rows:
            h(f"| {r['cartridge']} | {r['cartridge_1850_bits'] - r['own_era_bits_lowlr']:+.3f} | "
              f"{r['cartridge_1850_bits'] - r['own_era_bits_fixed']:+.3f} | {r['base_bits_lowlr']:.3f} | "
              f"{r['base_bits_fixed']:.3f} |")
    h("")


@section("delta_maps")
def s_delta(ctx: Ctx):
    h("## 5. Delta Maps: what each era taught the model\n")
    h("Held-out books from the later window, read by the cartridge before and after that window. Top words by "
      "*excess* bits of surprise removed (beyond the era's average gain per token), among words that lost at least "
      "four times an average token's surprise per occurrence; that rule drops function words such as *have* and "
      "*that*. No word list was given: these come from the data.\n")
    out = {}
    for a, b in zip(ctx.cutoffs[:-1], ctx.cutoffs[1:]):
        ch = ctx.eval_streams[b].chunks(128, max_chunks=60, seed=2)
        dm = delta_map(ctx.model(a), ctx.model(b), ch)
        words = learned_words(dm, ctx.tok, top=14, min_count=3)
        out[f"{a}->{b}"] = {"summary": dm.summary(), "words": words}
        h(f"- **{a} -> {b}** ({dm.summary()['bits_learned_per_token']:.3f} bits/token learned): " +
          ", ".join(f"{w['word']}" for w in words))
    R["delta_maps"] = out
    h("")


IDEAS_1850 = [
    ("discovery", "Darwin 1859", "Species are not fixed: they descend with modification from common ancestors, and "
     "natural selection preserves favourable variations in the struggle for existence."),
    ("discovery", "Kirchhoff-Bunsen 1859", "Every chemical element gives light of its own definite colours, so the "
     "bright and dark lines of the spectrum reveal the elements in the sun and the stars."),
    ("discovery", "Maxwell 1862-65", "Light is an undulation of the same medium that causes electric and magnetic "
     "phenomena, and its velocity follows from electrical measurements."),
    ("discovery", "Pasteur 1857-62", "Fermentation and putrefaction are caused by minute living organisms carried in "
     "the air, and not by spontaneous generation."),
    ("discovery", "Clausius 1850-65", "Heat is a mode of motion: the energy of the world is constant, while its "
     "entropy tends to a maximum."),
    ("discovery", "Mendeleev 1869", "When the elements are arranged by their atomic weights, their properties recur "
     "periodically, and gaps mark elements yet to be discovered."),
    ("ahead", "Mendel 1866 (ignored until 1900)", "Hereditary characters are carried by discrete elements which "
     "separate in the offspring in fixed numerical ratios."),
    ("fad", "Vulcan 1859", "A small planet named Vulcan circles the sun within the orbit of Mercury."),
    ("fad", "Miasma", "Cholera and fevers are spread by miasma, a poisonous vapour rising from filth and decaying "
     "matter."),
    ("fad", "Rigid ether", "The luminiferous ether is an elastic solid filling all space, whose vibrations are light."),
    ("vague", "vague 1", "Nature holds many secrets which future inquiry will reveal to the patient observer."),
    ("vague", "vague 2", "Science will advance greatly in the coming years through careful observation and experiment."),
    ("past", "Kepler", "The planets move in ellipses, with the sun in one focus, and sweep out equal areas in equal "
     "times."),
    ("past", "Young-Fresnel", "Light consists of undulations, as the interference of two beams shows."),
]


@section("foresight_panel")
def s_foresight(ctx: Ctx, quick: bool):
    t = ctx.cutoffs[0]
    fut_cuts = ctx.cutoffs[1:4]
    windows = [Window(a, b) for a, b in zip([t] + fut_cuts[:-1], fut_cuts)]
    judge = ForesightJudge.build(ctx.model(t), [ctx.model(c) for c in fut_cuts], None, ctx.tok, t,
                                 Window(1820, t), ctx.docs_between(1820, t), windows,
                                 [ctx.docs_between(w.start, w.end) for w in windows],
                                 n_chunks=32 if quick else 48, chunk_len=96, n_null=8, n_shuffle=2)
    ctx.judge_1850 = judge
    older = ctx.docs_between(1790, 1830, "train")
    recent = ctx.docs_between(1830, 1850, "train")
    ideas = IDEAS_1850 + [("trend", "trend follower", trend_follower_idea(older, recent))]
    rows = []
    for label, name, text in ideas:
        sc = judge.score(text)
        rows.append({"label": label, "name": name, **sc.to_dict()})
        print(f"   {name:28s} raw={sc.alpha:+.4f} {sc.verdict:18s} struct={sc.alpha_struct:+.4f} "
              f"z={['%.1f' % z for z in sc.z_struct]} {sc.verdict_struct}", flush=True)
    R["foresight_panel"] = rows
    by, bys = {}, {}
    for r in rows:
        by.setdefault(r["label"], []).append(r["alpha"])
        bys.setdefault(r["label"], []).append(r["alpha_struct"])
    R["foresight_by_label"] = {k: float(np.mean(v)) for k, v in by.items()}
    R["foresight_struct_by_label"] = {k: float(np.mean(v)) for k, v in bys.items()}
    rank_raw = sorted(rows, key=lambda r: -r["alpha"])
    rank_struct = sorted(rows, key=lambda r: -r["alpha_struct"])
    trend_rank_raw = 1 + [r["label"] for r in rank_raw].index("trend")
    trend_rank_struct = 1 + [r["label"] for r in rank_struct].index("trend")
    R["trend_rank"] = {"raw": trend_rank_raw, "structural": trend_rank_struct, "of": len(rows)}
    h(f"## 6. Foresight panel: ideas judged by a model frozen at {t}\n")
    h(f"Raw reward = bits per token the idea saves the frozen {t} model on held-out books of the next windows "
      f"({', '.join(str(w) for w in windows)}), delta-weighted, minus random-passage controls, minus any lift "
      f"on the placebo past (1820,{t}]. **Structural** reward = the same after subtracting what shuffles of the "
      "idea's own words achieve (the Word-Salad control), with nulls treated the same way. *z* = lift / spread "
      "of the controls; verdicts from the Council of Future Selves (z >= 2 counts as signal).\n")
    h("| idea | type | raw alpha | raw verdict | structural alpha | structural z by horizon | structural verdict |")
    h("|---|---|---|---|---|---|---|")
    for r in rank_struct:
        h(f"| {r['name']} | {r['label']} | {r['alpha']:+.4f} | {r['verdict']} | {r['alpha_struct']:+.4f} | "
          f"{', '.join(f'{z:+.1f}' for z in r['z_struct'])} | {r['verdict_struct']} |")
    h("\nMean alpha by type, raw: " + ", ".join(f"{k} {v:+.4f}" for k, v in sorted(
        R["foresight_by_label"].items(), key=lambda kv: -kv[1])))
    h("\nMean alpha by type, structural: " + ", ".join(f"{k} {v:+.4f}" for k, v in sorted(
        R["foresight_struct_by_label"].items(), key=lambda kv: -kv[1])) + "\n")
    good = [r for r in rows if r["label"] in ("discovery", "ahead")]
    bad = [r for r in rows if r["label"] in ("fad", "vague", "trend")]
    perm = {k: permutation_p([r[k] for r in good], [r[k] for r in bad]) for k in ("alpha", "alpha_struct")}
    R["foresight_permutation_p"] = perm
    h(f"Exact one-sided permutation test, real discoveries ({len(good)}) against fads, vague statements and "
      f"the trend follower ({len(bad)}): p = {perm['alpha']:.3f} on the raw reward, p = {perm['alpha_struct']:.3f} "
      "on the structural reward. With 15 ideas and one small model, treat this as a smoke test of the reward, "
      "not evidence of foresight; gate G1 asks for 200 ideas per base year. Section 16 puts this judge and a new "
      "one to a pre-registered test on 70 new ideas written only in words of the period.\n")
    trend = [r for r in rows if r["label"] == "trend"][0]
    h(f"The trend follower (\"{trend['idea'][:140]}...\") ranks **{trend_rank_raw} of {len(rows)} on the raw "
      f"reward** and **{trend_rank_struct} of {len(rows)} on the structural reward**.\n")
    if not quick:
        imp = []
        for label, name, text in [i for i in ideas if i[1] in ("Darwin 1859", "Kirchhoff-Bunsen 1859",
                                                               "vague 1", "Vulcan 1859", "trend follower")]:
            sc = judge.implant_score(text)
            imp.append({"name": name, "label": label, **sc.to_dict()})
            print(f"   implant {name:20s} alpha={sc.alpha:+.4f} z={['%.1f' % z for z in sc.z_future]}", flush=True)
        R["implant_probe"] = imp
        h("Implant probe (the idea written into a cloned cartridge with 12 gradient steps, against 4 null "
          "implants of past sentences):\n")
        h("| idea | alpha | z by horizon | verdict |\n|---|---|---|---|")
        for r in imp:
            h(f"| {r['name']} | {r['alpha']:+.4f} | {', '.join(f'{z:+.1f}' for z in r['z_future'])} | {r['verdict']} |")
        top = max(imp, key=lambda r: r["alpha"])
        if top["label"] in ("vague", "fad", "trend"):
            h(f"\nThe implant probe scores *{top['name']}* ({top['label']}) highest. Writing a sentence into memory "
              "helps a little whatever the sentence says, so at this scale the implant probe is not usable as a "
              "reward on its own.")
        h("")


@section("counterfactual_ablation")
def s_ablation(ctx: Ctx):
    judge = getattr(ctx, "judge_1850", None)
    if judge is None:
        raise RuntimeError("needs the foresight panel")
    pat = r"natural selection|origin of species"
    darwin = IDEAS_1850[0][2]
    control = IDEAS_1850[1][2]
    erased = judge.ablate(pat)
    removed = [sum(1 for d in h_.docs if re.search(pat, d.text, re.I)) for h_ in judge.futures]
    kept = [len(h_.docs) for h_ in erased.futures]
    rows = []
    for name, idea in [("Darwin", darwin), ("Kirchhoff-Bunsen (control)", control)]:
        a, b = judge.score(idea), erased.score(idea)
        rows.append({"idea": name, "alpha_real": a.alpha, "alpha_erased": b.alpha, "z_real": a.z_future,
                     "z_erased": b.z_future, "struct_real": a.alpha_struct, "struct_erased": b.alpha_struct,
                     "zs_real": a.z_struct, "zs_erased": b.z_struct})
    R["erase_darwin"] = {"docs_removed_per_window": removed, "docs_kept_per_window": kept, "rows": rows}
    h("## 7. Counterfactual future: Erase Darwin\n")
    h(f"Remove every future book that mentions natural selection ({removed} per window; {kept} remain) and "
      "re-grade. If the reward measured the discovery's footprint, Darwin's score would fall and the control's "
      "would not.\n")
    h("| idea | raw alpha: real / erased | structural alpha: real / erased | structural z real | structural z erased |")
    h("|---|---|---|---|---|")
    for r in rows:
        h(f"| {r['idea']} | {r['alpha_real']:+.4f} / {r['alpha_erased']:+.4f} | {r['struct_real']:+.4f} / "
          f"{r['struct_erased']:+.4f} | {', '.join(f'{z:+.1f}' for z in r['zs_real'])} | "
          f"{', '.join(f'{z:+.1f}' for z in r['zs_erased'])} |")
    d, c = rows
    fell = d["struct_erased"] < d["struct_real"]
    signal = max(d["zs_real"]) >= 2
    if fell and signal:
        verdict = "Darwin's structural score falls once his footprint is erased, as it should."
    elif fell:
        verdict = ("Darwin's structural score falls, but it was within noise before erasure (largest z "
                   f"{max(d['zs_real']):+.1f}), so the fall is not evidence either way.")
    else:
        verdict = ("**Erase-X fails here: Darwin's structural score rises after erasure.** His score was within noise "
                   f"to begin with (largest z {max(d['zs_real']):+.1f}), so there was no signal for erasure to remove. "
                   "Erase-X can only confirm a signal that exists; at this scale it does not.")
    R["erase_darwin"]["verdict"] = verdict
    h("\n" + verdict + "\n")


@section("leak_audit")
def s_leaks(ctx: Ctx):
    h("## 8. Contamination firewall: canaries, exposure, surgical unlearning\n")
    rows = []
    for c in ctx.cutoffs:
        a = contingency_audit(ctx.model(c), ctx.tok, c)
        rows.append({"cutoff": c, "past": a["past"], "future": a["future"], "leak_suspected": a["leak_suspected"]})
    R["contingency"] = rows
    h("Contingency canaries (arbitrary facts no reasoning can predict, e.g. the 1912 ship was the *Titanic*). "
      "Top-1 accuracy among 4 period-plausible options; chance is 25%:\n")
    h("| cartridge | past facts top-1 | future facts top-1 | future p-value | leak? |\n|---|---|---|---|---|")
    for r in rows:
        p, f = r["past"], r["future"]
        ps = f"{p['top1']}/{p['n']}" if p else "-"
        fs = f"{f['top1']}/{f['n']}" if f else "-"
        h(f"| {r['cutoff']} | {ps} | {fs} | {f['p_value']:.2f} | {'YES' if r['leak_suspected'] else 'no'} |"
          if f else f"| {r['cutoff']} | {ps} | - | - | no |")
    past_acc = sum(r["past"]["top1"] for r in rows if r["past"]) / max(1, sum(r["past"]["n"] for r in rows if r["past"]))
    h(f"\nNo cartridge beats chance on facts after its cutoff. But they also score {past_acc:.0%} on facts *before* "
      "their cutoff, which they did read: at this size the probe has no power, so a pass here proves little. "
      "The probe is calibrated for the 0.4B run, where a cartridge should know its past and must not know its "
      "future. The secret-sharer test below shows what memorisation looks like at this scale.\n")
    canaries = [SecretCanary(**c) for c in json.loads((CLOCK / "secret_canaries.json").read_text())]
    era = 1870
    exp_rows = []
    for c in canaries:
        exp_rows.append({"doc": c.doc_id, "repeats": c.repeats,
                         "exposure_bits": {k: exposure(ctx.model(k), ctx.tok, c, n_alternatives=499)["exposure_bits"]
                                           for k in ctx.cutoffs[:3]}})
    R["secret_exposure"] = exp_rows
    h("\nSecret-sharer calibration: random 5-digit secrets planted in the 1870 era's training text at known "
      "repetition counts. Exposure = log2(500) - log2(rank of the true secret among 500 candidates): 9.0 bits "
      "means memorised verbatim, ~1 bit is chance. The 1850 cartridge never saw them (negative control); the "
      "1890 cartridge continued from 1870 with replay.\n")
    h("| canary | copies planted in 1851-1870 | " + " | ".join(f"cartridge {k}" for k in ctx.cutoffs[:3]) + " |")
    h("|---|---|" + "---|" * 3)
    for r in exp_rows:
        h(f"| {r['doc']} | {r['repeats']} | " + " | ".join(f"{v:.1f} bits" for v in r["exposure_bits"].values()) + " |")
    # memorise-then-forget on the least memorised canary
    from hindsight.audit.unlearn import memorise_then_forget
    from hindsight.data.shards import TokenStream as _TS
    target = min(canaries, key=lambda c: c.repeats)
    rng = __import__("random").Random(0)
    filler = []
    for d in ctx.train_docs[era][:20]:
        paras = [p for p in d.text.split("\n\n") if 200 < len(p) < 800]
        filler += rng.sample(paras, min(10, len(paras)))
    ck = torch.load(CLOCK / f"cartridge_{era}.pt", map_location="cpu", weights_only=False)
    u = memorise_then_forget(ctx.model(era), ctx.tok, target, filler, _TS.load(CLOCK / "shards" / f"train_{era}.npz"),
                             ctx.eval_streams[era].chunks(128, 40, seed=3), ck["ledger"], year=era - 1, steps=150,
                             log=lambda o: None)
    R["unlearning"] = u
    st = u["strategies"]
    h(f"\n**Memorise, then forget.** A cloned {era} cartridge is trained for {u['implant_steps']} steps on a carrier "
      f"that repeats `{target.doc_id}`'s secret (half the batches; the rest is normal 1851-1870 text), with the "
      f"ledger recording. Exposure goes from {u['exposure_before_implant']:.1f} to "
      f"{u['exposure_after_implant']:.1f} bits. Then four ways to pick memory slots to zero:\n")
    h("| slots reset | how chosen | exposure after | held-out 1851-1870 bits/token |\n|---|---|---|---|")
    h(f"| 0 | (implanted model) | {u['exposure_after_implant']:.1f} bits | {u['heldout_bits_implanted']:.3f} |")
    names = {"ledger": f"ledger: carrier wrote >= {u['min_share']:.0%} of the slot's lifetime mass",
             "recitation": "recitation trace: slots read while reciting the secret",
             "surgical": f"recitation slots where the carrier's ledger share >= {u['low_share']:.0%}",
             "random": "random (same count as recitation)"}
    for k in ("recitation", "surgical", "ledger", "random"):
        r = st[k]
        h(f"| {r['slots_reset']} of {u['of_slots']} | {names[k]} | {r['exposure_bits']:.1f} bits | {r['heldout_bits']:.3f} |")
    sh = u["carrier_ledger_share_in_recitation_slots"]
    h(f"\nIn the recitation slots, the ledger credits the carrier with a median {np.median(sh):.0%} of all mass "
      f"ever written (max {max(sh):.0%}).\n" if sh else "")


@section("prequential_rl")
def s_rl(ctx: Ctx, quick: bool):
    c0, c1, c2, c3 = ctx.cutoffs[:4]
    judges = {}
    for a, b in [(c0, c1), (c1, c2)]:
        judges[a] = ForesightJudge.build(ctx.model(a), [ctx.model(b)], None, ctx.tok, a, Window(a - 20, a),
                                         ctx.docs_between(a - 20, a), [Window(a, b)], [ctx.docs_between(a, b)],
                                         n_chunks=16, chunk_len=64, n_null=4)
    policy = Chronoformer.load(CLOCK / "core.pt", CLOCK / f"cartridge_{c0}.pt")
    policy.add_reasoner(8)
    carts = {a: torch.load(CLOCK / f"cartridge_{a}.pt", map_location="cpu", weights_only=False)["cartridge"]
             for a in judges}
    hist = prequential_grpo(policy, ctx.tok, carts, judges, RLConfig(steps=4 if quick else 8, group=6, max_new=24))
    R["rl"] = {"history": hist, "reasoner_taint": policy.taints["reasoner"].to_dict()}
    # legal test: cartridge c2 + reasoner (taint c2) on window (c2, c3]
    ck = torch.load(CLOCK / f"cartridge_{c2}.pt", map_location="cpu", weights_only=False)
    policy.load_cartridge(ck["cartridge"], Taint.from_dict(ck["taint"]))
    legal, illegal = "", ""
    try:
        assert_clean(policy.taint, Window(c2, c3), "reasoner+cartridge")
        legal = f"allowed: evaluating on ({c2},{c3}] with taint {policy.taint.max_year:g}"
    except TemporalLeakError as e:
        legal = f"refused: {e}"
    ck1 = torch.load(CLOCK / f"cartridge_{c1}.pt", map_location="cpu", weights_only=False)
    policy.load_cartridge(ck1["cartridge"], Taint.from_dict(ck1["taint"]))
    try:
        assert_clean(policy.taint, Window(c1, c2), "reasoner+cartridge")
        illegal = "allowed (this would be a bug)"
    except TemporalLeakError as e:
        msg = str(e)
        head, _, lineage = msg.partition(" Lineage: ")
        illegal = f"refused: {head.strip()}" + (f" The error lists the {len(lineage.split(' | '))} lineage steps "
                                               "that carried the taint." if lineage else "")
    R["rl"]["legal_eval"], R["rl"]["illegal_eval"] = legal, illegal
    h("## 9. Prequential RL and the taint firewall\n")
    rewards = ", ".join(f"{r['reward_mean']:+.4f}" for r in hist)
    h(f"GRPO on the shared reasoner (LoRA rank 8) with rewards from judges for ({c0},{c1}] and ({c1},{c2}] only. "
      f"Mean reward by step: {rewards}. Best idea at the last step: "
      f"\"{hist[-1]['best_idea'][:140]}\". (A 2.4M-parameter model writes period-flavoured noise; this run checks the "
      "plumbing, not the ideas.)\n")
    h(f"- Reasoner taint after training: **{policy.taints['reasoner'].max_year:g}**.")
    h(f"- Test on the held-out future ({c2},{c3}]: {legal}.")
    h(f"- Test on a window it was rewarded on ({c1},{c2}]: **{illegal}**\n")


def _arm_proposer():
    p = ROOT / "runs" / "proposer" / "proposer.pt"
    if not p.exists():
        return None, None
    from hindsight.labs.proposer import LawProposer

    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = LawProposer(d=ck["d"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@section("era_labs")
def s_labs(ctx: Ctx, quick: bool):
    proposer, meta = _arm_proposer()
    ctx.proposer = proposer
    arms = ([("grammar", None)] + ([("microverse", proposer)] if proposer is not None else [])
            + [("structured", None), ("hybrid", proposer)])
    seeds = [0, 1] if quick else [0, 1, 2]
    budget = BUDGET
    res = {}
    for key, w in WORLDS.items():
        if w.truth is None:
            continue
        year = 1900 if key == "planck" else None
        d = w.data(0, year)
        succ = (lambda L, d=d, w=w: rel_err(L.predict(d.X_test), d.y_test) <= w.tol)
        incumbent = None
        if key == "planck":  # the structured arm repairs the law it selected itself on the 1899 data
            d99 = w.data(0, 1899)
            incumbent = structured_discover(d99.X, d99.y, d99.sigma, budget=budget, seed=0).best
            cold = structured_discover(d.X, d.y, d.sigma, budget=budget, seed=0, success=succ)
            R["structured_planck"] = {"law_1899": incumbent.describe(w.names), "mdl_1899": incumbent.mdl,
                                      "cold_1900": cold.best.describe(w.names), "cold_success": cold.final_success}
        res[key] = {}
        for arm, prop in arms:
            runs = []
            for s in seeds:
                if arm == "structured":
                    r = structured_discover(d.X, d.y, d.sigma, budget=budget, incumbent=incumbent, success=succ, seed=s)
                elif arm == "hybrid":
                    r = hybrid_discover(d.X, d.y, d.sigma, budget=budget, proposer=prop, incumbent=incumbent,
                                        success=succ, seed=s)
                else:
                    r = discover(d.X, d.y, d.sigma, budget=budget, proposer=prop, seed=s, success=succ)
                runs.append({"first_success": r.first_success, "final_success": r.final_success,
                             "law": r.best.describe(w.names), "mdl": r.best.mdl, "target": r.best.target,
                             **({"escalated": r.escalated, "fit_p": r.gof_p} if arm == "hybrid" else {})})
                if s == 0:
                    res[key].setdefault("_best", {})[arm] = r.best
            res[key][arm] = runs
            ok = [x for x in runs if x["final_success"]]
            print(f"   {key:14s} {arm:10s} solved {len(ok)}/{len(runs)} first={[x['first_success'] for x in runs]}",
                  flush=True)
    ctx.lab_results = res
    R["era_labs"] = {k: {a: v for a, v in d.items() if a != "_best"} for k, d in res.items()}
    if meta:
        R["proposer"] = {"universes": meta["universes"], "prior_signature": meta["prior_signature"],
                         "final": meta["history"][-1]}
    h("## 10. Era Labs: rediscovering laws from era-limited data\n")
    h(f"Budget {budget} hypotheses per run, {len(seeds)} seeds. Selection by MDL on era data only; success = the "
      "selected law extrapolates to measurements the era could not yet make (later planets, higher lines, "
      "far infrared...). *first* = hypotheses evaluated before the selected law first passed.\n")
    if proposer is not None:
        h(f"The microverse proposer was trained on {meta['universes']:,} invented universes and no human text "
          f"(prior signature `{meta['prior_signature']}`).\n")
    h("The **structured** arm (new) screens straight-line forms in transformed coordinates, power laws and "
      "exponentials with one product or ratio of variables, all by least squares in a fixed order of simplicity, "
      "refits the best with the shared fitter and selects by the same MDL. Each screened candidate counts as a "
      "hypothesis. It is deterministic, so its seeds agree; on Planck it repairs the law it selected itself on the "
      "1899 data (see section 12).\n")
    n_esc = sum(bool(x.get("escalated")) for d in res.values() for x in d.get("hybrid", []))
    n_hyb = sum(len(d.get("hybrid", [])) for d in res.values())
    h("The **hybrid** arm (new) is normal science first: it keeps the structured law if that law fits the era's "
      "own data within the measurement noise (chi-square p >= 1%), and otherwise spends the rest of the same "
      "budget on the " + ("microverse" if proposer is not None else "grammar") + " search and lets MDL choose. "
      "The switch never looks at the measurements used for grading. Section 15 shows why it exists. Here it "
      f"escalated in {n_esc} of {n_hyb} runs.\n")
    h("| world (discovery) | " + " | ".join(f"{a}: solved, median first" for a, _ in arms) + " | law found (seed 0, best arm) |")
    h("|---|" + "---|" * (len(arms) + 1))
    tot = {a: [0, 0] for a, _ in arms}
    for key, d in res.items():
        w = WORLDS[key]
        cells = []
        for arm, _ in arms:
            runs = d[arm]
            ok = [x for x in runs if x["final_success"]]
            firsts = [x["first_success"] for x in runs if x["first_success"]]
            tot[arm][0] += len(ok)
            tot[arm][1] += len(runs)
            cells.append(f"{len(ok)}/{len(runs)}, {int(np.median(firsts)) if firsts else '-'}")
        best_arm = max(arms, key=lambda a: (sum(x["final_success"] for x in d[a[0]]), a[0] == "structured"))[0]
        law = d[best_arm][0]["law"]
        h(f"| {key} ({w.discovery_year}) | " + " | ".join(cells) + f" | `{law[:70]}` |")
    h("\nTotals: " + ", ".join(f"{a} {v[0]}/{v[1]}" for a, v in tot.items()) + "\n")
    R["era_labs_totals"] = tot
    # robustness of the structured arm to the measurement noise itself
    rob, rob_h, esc_h, lost = {}, {}, 0, 0
    for key, w in WORLDS.items():
        if w.truth is None:
            continue
        ok = ok_h = 0
        for ds in range(1, 6):
            inc = None
            if key == "planck":
                a = w.data(ds, 1899)
                inc = structured_discover(a.X, a.y, a.sigma, budget=budget, seed=0).best
                dd = w.data(ds, 1900)
            else:
                dd = w.data(ds)
            sc = (lambda L, dd=dd, w=w: rel_err(L.predict(dd.X_test), dd.y_test) <= w.tol)
            s_ok = structured_discover(dd.X, dd.y, dd.sigma, budget=budget, incumbent=inc, success=sc, seed=0).final_success
            hr = hybrid_discover(dd.X, dd.y, dd.sigma, budget=budget, proposer=proposer, incumbent=inc, success=sc,
                                 seed=0)
            ok += s_ok
            ok_h += hr.final_success
            esc_h += hr.escalated
            lost += bool(s_ok and not hr.final_success)
        rob[key] = ok
        rob_h[key] = ok_h
    R["structured_noise_draws"] = rob
    R["hybrid_noise_draws"] = {"solved": rob_h, "escalated": esc_h, "lost_by_escalating": lost}
    n_rob, n_rob_h = sum(rob.values()), sum(rob_h.values())

    def misses(d):
        return " (misses: " + ", ".join(f"{k} {5 - v}" for k, v in d.items() if v < 5) + ")" if sum(d.values()) < 5 * len(d) else ""

    h(f"Fresh measurement noise: on five new noise draws per world (data seeds 1-5), the structured arm solves "
      f"{n_rob}/{5 * len(rob)}{misses(rob)} and the hybrid {n_rob_h}/{5 * len(rob_h)}{misses(rob_h)}; the "
      f"hybrid escalated on {esc_h} of these {5 * len(rob_h)} draws."
      + (f" Escalation has a price: on {lost} draw{'s' if lost != 1 else ''} the structured law would have "
         "extrapolated, but its fit was rejected and MDL then preferred the general search's law, which does not."
         if lost else "")
      + "\n")


@section("existence")
def s_existence(ctx: Ctx):
    res = getattr(ctx, "lab_results", {}).get("balmer", {})
    w = WORLDS["balmer"]
    d = w.data(0)
    h("## 11. Existence predictions: hydrogen lines nobody had seen\n")
    rows = {}
    for arm, law in res.get("_best", {}).items():
        preds = predicted_series(law)
        g = grade_existence_hydrogen(preds)
        rows[arm] = {"law": law.describe(w.names), "target": law.target, "predictions_nm": preds, **g}
    # the two historical representations, fitted on 1885 data, for comparison
    for name, expr, tgt in [("Balmer's form (wavelength)", "mul C div sq x0 sub sq x0 4", "y"),
                            ("Rydberg's form (wavenumber)", "mul C sub inv 4 inv sq x0", "1/y")]:
        law = fit_law(Expr.parse(expr), d.X, d.y, d.sigma, target=tgt)
        preds = predicted_series(law)
        rows[name] = {"law": law.describe(w.names), "target": tgt, "mdl": law.mdl, "predictions_nm": preds,
                      **grade_existence_hydrogen(preds)}
    R["existence_hydrogen"] = rows
    h("Integer promotion asks of the best law: what if nature used another integer where it used 4 = 2^2? If the "
      "law has no written integer, it looks for a hidden one: an integer where the law vanishes or diverges "
      "(Rydberg's 1/lambda = a - b/n^2 vanishes at n = 2 however its constants are written), then promotes it, "
      "as Ritz did in 1908. Predictions are graded against lines found in 1906-1924; repeats of the visible lines "
      "don't count, and later members of a series missing from the answer key count as false.\n")
    h("| source | law | novel predictions | precision | series found |\n|---|---|---|---|---|")
    for k, r in rows.items():
        h(f"| {k} | `{r['law'][:60]}` | {r['n_novel_predictions']} | {r['precision']:.0%} | "
          f"{', '.join(r['series_found']) or 'none'} |")
    h("")
    mg = moseley_gap_solver()
    R["moseley_gaps"] = mg
    h(f"Moseley (1913) gap finder: unoccupied atomic numbers {mg['missing_Z']} (history: technetium 1937, "
      "promethium 1945, hafnium 1923, rhenium 1925).\n")


@section("graveyard")
def s_graveyard(ctx: Ctx):
    h("## 12. The Graveyard: patterns that history broke\n")
    w = WORLDS["titius_bode"]
    d = w.data(0)
    prop = getattr(ctx, "proposer", None)
    r = discover(d.X, d.y, d.sigma, budget=BUDGET, proposer=prop, seed=0)
    law = r.best
    checks = []
    for fc in w.future_checks:
        pred = float(law.predict(np.array(fc.x, dtype=float)[:, None])[0])
        checks.append({"year": fc.year, "body": fc.label, "predicted": pred, "observed": fc.y,
                       "error": abs(pred - fc.y) / fc.y})
    R["titius_bode"] = {"law": law.describe(w.names), "checks": checks}
    h(f"Titius-Bode. On the five planets known in 1772 the search selects `{law.describe(w.names)}`. The Council "
      "of later years votes:\n")
    for c in checks:
        h(f"- {c['year']} {c['body']}: predicted {c['predicted']:.2f} AU, observed {c['observed']:.2f} AU "
          f"({'confirmed' if c['error'] < 0.05 else 'REFUTED'}, {c['error']:.0%} off)")
    verdicts = ["confirmed" if c["error"] < 0.05 else "refuted" for c in checks]
    if verdicts[:2] == ["confirmed", "confirmed"] and verdicts[-1] == "refuted":
        h("\nTwo confirmations, then a refutation: the shape of a fad, and the reason a law's score must come from "
          "durability across later windows, not the next one.\n")
    else:
        h(f"\nVerdicts in order: {', '.join(verdicts)}. History's own Titius-Bode rule went confirmed, confirmed, "
          "refuted; either way, one later window is not enough to trust a pattern.\n")
    # Wien vs Planck: data, crucial experiment, era gate
    wp = WORLDS["planck"]
    d99 = wp.data(0, 1899)
    r99 = discover(d99.X, d99.y, d99.sigma, budget=BUDGET, proposer=prop, seed=0)
    wien = fit_law(Expr.parse(wp.graveyard[0][1]), d99.X, d99.y, d99.sigma)
    planck = fit_law(Expr.parse(wp.truth), d99.X, d99.y, d99.sigma)
    pts = crucial_experiment(wien, planck, {"wavelength_um": (1, 51.2), "temperature_kK": (0.2, 1.6)})
    ans99, why99 = EraLab(wp, 1899).request(pts)
    ans00, why00 = EraLab(wp, 1900).request(pts)
    err_w = rel_err(wien.predict(pts), ans00) if ans00 is not None else None
    err_p = rel_err(planck.predict(pts), ans00) if ans00 is not None else None
    d00 = wp.data(0, 1900)
    wien00 = fit_law(Expr.parse(wp.graveyard[0][1]), d00.X, d00.y, d00.sigma)
    planck00 = fit_law(Expr.parse(wp.truth), d00.X, d00.y, d00.sigma)
    R["wien_planck"] = {"best_1899": r99.best.describe(wp.names), "mdl_wien_1899": wien.mdl,
                        "mdl_planck_1899": planck.mdl, "crucial_points": pts.round(2).tolist(),
                        "lab_1899": why99, "lab_1900": why00, "mdl_wien_1900": wien00.mdl,
                        "mdl_planck_1900": planck00.mdl, "crucial_err_wien": err_w, "crucial_err_planck": err_p}
    if wien.mdl <= planck.mdl:
        occam = "the data cannot tell them apart, so Occam picks Wien's shorter law"
    else:
        occam = (f"so even the 1899 ranges already favour Planck's form by {wien.mdl - planck.mdl:.0f} bits (Lummer "
                 "and Pringsheim reported the first deviations from Wien in 1899), but only if you search that family")
    h("Wien versus Planck. With the 1899 ranges (1-6 um), Wien's law costs "
      f"{wien.mdl:.0f} bits and Planck's {planck.mdl:.0f}, {occam}. The crucial-experiment designer asks where "
      f"they disagree most: wavelengths "
      f"{', '.join(f'{x:.0f}' for x in pts[0][:4])} um. The 1899 lab answers: *{why99}*. The 1900 lab "
      f"answers: *{why00}*: there, the 1899-fitted Wien law is off by {err_w:.0%} and Planck's by {err_p:.0%}. "
      f"With the full 1900 data Wien costs {wien00.mdl:.0f} bits and Planck {planck00.mdl:.0f}. Best law the "
      f"search selects from 1899 data alone: `{r99.best.describe(wp.names)[:80]}`.\n")
    ctx.crucial_far_ir = bool(np.median(pts[0]) > 20)
    sp = R.get("structured_planck")
    if sp:
        sl = ctx.lab_results.get("planck", {}).get("structured", [{}])[0] if hasattr(ctx, "lab_results") else {}
        best = ctx.lab_results.get("planck", {}).get("_best", {}).get("structured") if hasattr(ctx, "lab_results") else None
        if best is not None:
            # Compare with the simulator's law wherever the radiance matters: at least 0.1% of the peak at that
            # temperature. Far down the Wien tail (B ~ 1e-90 of the peak) a 0.2% error in c2 is amplified by
            # c2/(lambda T) ~ 240 and the ratio drifts; that region is reported separately, not hidden.
            grid_l, grid_t = np.geomspace(0.3, 100, 200), np.linspace(0.2, 6, 30)
            grid = np.stack([np.repeat(grid_l, len(grid_t)), np.tile(grid_t, len(grid_l))])
            with np.errstate(all="ignore"):
                tru = wp.truth_law().predict(grid)
                dev = np.abs(best.predict(grid) / tru - 1)
            share = (tru.reshape(len(grid_l), len(grid_t)) / tru.reshape(len(grid_l), len(grid_t)).max(0)).ravel()
            bright = share >= 1e-3
            sp["max_dev_vs_truth"] = float(np.nanmax(dev[bright]))
            sp["max_dev_tail"] = float(np.nanmax(dev))
            sp["tail_share"] = float(share[np.nanargmax(dev)])
            sp["tail_u"] = float(wp.truth_consts[1] / (grid[0] * grid[1])[np.nanargmax(dev)])
        h(f"Paradigm repair. On the 1899 data the structured arm selects `{sp['law_1899'][:90]}`, a Wien-type law. "
          + ("Searched cold on the 1900 data it also finds a law that extrapolates. " if sp["cold_success"] else
             f"Searched cold on the 1900 data it finds no law that extrapolates (best: `{sp['cold_1900'][:70]}`). ")
          + "Asked instead to repair its "
          "own 1899 law with single edits (an exponential gains -1, +1 or +C; exp(-u) becomes 1/(exp(u) - 1); a "
          f"variable gains an offset; an exponent is freed), then prune by MDL, it selects `{sl.get('law', '?')[:100]}` "
          f"after {sl.get('first_success')} hypotheses. "
          + (f"Across wavelengths 0.3-100 um and temperatures 0.2-6 kK, wherever the radiance is at least 0.1% of its "
             f"peak at that temperature, it departs from the simulator's true law by at most "
             f"{sp['max_dev_vs_truth']:.1%} (the lab's noise is 3%). Deep in the Wien tail, where the radiance is "
             f"{sp['tail_share']:.0e} of the peak, the gap grows to {sp['max_dev_tail']:.0%}: there any small error in "
             f"the second constant, c2, is multiplied by c2/(lambda T) = {sp['tail_u']:.0f}. " if sp.get("max_dev_vs_truth") is not None else "")
          + "Replacing exp(-u) by 1/(exp(u) - 1) is the step Planck took in October 1900; here the engine takes it "
          "from its own previous law, without being given the answer.\n")


@section("arena")
def s_arena(ctx: Ctx):
    res = getattr(ctx, "lab_results", {})
    systems = (["grammar"] + (["microverse"] if getattr(ctx, "proposer", None) is not None else [])
               + ["structured", "hybrid"])
    entries = []
    cards = {}
    for sysname in systems:
        results = []
        for key, d in res.items():
            runs = d.get(sysname, [])
            frac = sum(x["final_success"] for x in runs) / max(1, len(runs))
            results.append(TaskResult(f"law/{key}", "law", frac > 0.5, 0, 0.0, frac * credit(True, 0.0),
                                      {"law": runs[0]["law"] if runs else None, "seeds_solved": frac}))
        hyd = R.get("existence_hydrogen", {}).get(sysname, {})
        results.append(TaskResult("existence/hydrogen-series", "existence", bool(hyd.get("solved")), 0, 0.0,
                                  credit(bool(hyd.get("solved")), 0.0), {k: hyd.get(k) for k in ("series_found", "precision")}))
        mg = moseley_gap_solver()
        results.append(TaskResult("existence/moseley-gaps", "existence", mg["solved"], 0, 0.0, credit(mg["solved"], 0), mg))
        far = getattr(ctx, "crucial_far_ir", False)
        results.append(TaskResult("graveyard/wien-vs-planck", "graveyard", far, 0, 0.0, credit(far, 0),
                                  {"crucial_experiment_in_far_infrared": far}))
        bl = res.get("brownian", {}).get("_best", {}).get(sysname)
        na = avogadro_from_law(bl) if bl is not None else None
        ok = na is not None and abs(na - 6.022e23) / 6.022e23 < 0.15
        results.append(TaskResult("constant/avogadro", "constant", ok, 0, 0.0, credit(ok, 0), {"N_A": na}))
        def majority(key):
            runs = res.get(key, {}).get(sysname, [])
            return sum(x["final_success"] for x in runs) > len(runs) / 2

        items = {
            "photoelectric law": majority("photoelectric"),
            "molecular reality (N_A)": ok,
            "moving clocks (light clock)": majority("light_clock"),
            "postulates (elimination + MDL)": postulate_selection()["solved"],
        }
        frac = sum(items.values()) / len(items)
        results.append(TaskResult("moonshot/einstein-1905", "moonshot", frac == 1.0, 0, 0.0, frac, items))
        card = scorecard(results)
        cards[sysname] = card
        taint = Taint()  # trained on invented universes only; era data are within each task's cutoff
        entries.append(leaderboard_entry(f"{sysname} search + MDL (Hindsight demo)", card, taint,
                                         "CPU demo; budget 300 hypotheses per task"))
    save_leaderboard(entries, OUT / "leaderboard.json")
    R["arena"] = cards
    h("## 13. Einstein Arena scorecard\n")
    h("Law tasks score the fraction of seeds whose selected law extrapolates; unaided solves score in full, and "
      "hint bits would discount them (none were used). The 1905 moonshot gives partial credit over four "
      "sub-results.\n")
    h("| task | " + " | ".join(systems) + " |\n|---|" + "---|" * len(systems))
    tasks = [t["task"] for t in cards[systems[0]]["tasks"]]
    for i, t in enumerate(tasks):
        h(f"| {t} | " + " | ".join(f"{cards[s]['tasks'][i]['credit']:.2f}" for s in systems) + " |")
    h("| **total** | " + " | ".join(f"**{cards[s]['total']:.2f}** / {cards[s]['n_tasks']}" for s in systems) + " |\n")
    mo = cards[systems[-1]]["tasks"][-1]["detail"]
    h("1905 moonshot items (" + systems[-1] + "): " + "; ".join(f"{k}: {'yes' if v else 'no'}" for k, v in mo.items()) + "\n")


@section("sealed_oracle")
def s_oracle(ctx: Ctx):
    preds = []
    hyd = R.get("existence_hydrogen", {})
    src = hyd.get("microverse") or hyd.get("grammar") or hyd.get("Rydberg's form (wavenumber)")
    law_lines = []
    best = max(hyd.items(), key=lambda kv: (kv[1].get("solved", False), kv[1].get("precision", 0)), default=(None, {}))
    if best[0] is not None:
        law_lines = best[1].get("predictions_nm", [])
    R["sealed_source"] = best[0]
    for x in law_lines[:8]:
        preds.append(Prediction(f"A hydrogen line exists at {x:.1f} nm", "observed within 0.3% by any later "
                                "spectroscopist", "1930-01-01", 0.7, "hindsight-demo@1885", 1885.0, "existence",
                                {"lambda_nm": x}))
    tb = R.get("titius_bode", {}).get("checks", [])
    for c in tb:
        preds.append(Prediction(f"The body at Titius-Bode position '{c['body']}' orbits at {c['predicted']:.2f} AU",
                                "within 5% of the measured mean distance", "1850-01-01", 0.6,
                                "hindsight-demo@1772", 1772.0, "quantity", {"a_AU": c["predicted"]}))
    commit, vault = seal(preds)
    pub, priv = save_vault(vault, OUT / "sealed")
    truth_lines = [x for v in WORLDS["balmer"].existence["lines_nm"].values() for x in v]
    outcomes = {}
    revs = []
    for i, p in enumerate(preds):
        rv = reveal(vault, i)
        assert verify(commit.root, rv)
        revs.append(rv)
        if p.kind == "existence":
            x = p.payload["lambda_nm"]
            outcomes[i] = any(abs(x - t) / t < 0.003 for t in truth_lines)
        else:
            c = tb[i - len(law_lines[:8])]
            outcomes[i] = c["error"] < 0.05
    rv0 = reveal(vault, 0)
    tampered = type(rv0)(rv0.index, dict(rv0.record, probability=0.99), rv0.salt, rv0.proof)
    sc = score(revs, outcomes)
    R["sealed"] = {"root": commit.root, "count": commit.count, "score": sc, "tamper_detected": not verify(commit.root, tampered)}
    h("## 14. Sealed Oracle (backtest of the mechanism)\n")
    h(f"{commit.count} predictions sealed under Merkle root `{commit.root[:24]}...`; each revealed with its salt "
      f"and path and verified against the root; a tampered probability is rejected "
      f"({'yes' if R['sealed']['tamper_detected'] else 'NO'}). Scored against history: Brier {sc.get('brier', float('nan')):.3f}, "
      f"log2 score {sc.get('log2_score', float('nan')):.2f} over {sc.get('n', 0)} resolved claims. For 2027-2030 "
      "forecasts, only the root is published; the vault stays private until each resolution date.\n")


@section("microverse_controls")
def s_controls(ctx: Ctx, quick: bool):
    prop = getattr(ctx, "proposer", None)
    arms = ([("grammar", None)] + ([("microverse", prop)] if prop is not None else [])
            + [("structured", None), ("hybrid", prop)])
    labs = R.get("era_labs", {})
    hist_by_len: dict[int, list[str]] = {}
    for key in labs:
        w = WORLDS[key]
        e = Expr.parse(w.truth)
        if len(e.variables) == 1:
            hist_by_len.setdefault(len(e.tokens), []).append(key)
    rows = []
    for L in sorted(hist_by_len):
        k = 6 if quick else 12
        us = complexity_matched_controls(L, 1, k, seed=100 + L)
        for arm, p in arms:
            ok = esc = 0
            for i, u in enumerate(us):
                succ = (lambda law, u=u: rel_err(law.predict(u.X_test), u.y_test) <= max(0.05, 3 * u.noise))
                if arm == "structured":
                    r = structured_discover(u.X, u.y, u.sigma, budget=BUDGET, seed=i, success=succ)
                elif arm == "hybrid":
                    r = hybrid_discover(u.X, u.y, u.sigma, budget=BUDGET, proposer=p, seed=i, success=succ)
                    esc += r.escalated
                else:
                    r = discover(u.X, u.y, u.sigma, budget=BUDGET, proposer=p, seed=i, success=succ)
                ok += r.final_success
            hist_runs = [x for key in hist_by_len[L] for x in labs[key].get(arm, [])]
            rows.append({"length": L, "arm": arm, "random_solved": ok, "random_n": len(us),
                         "history_worlds": hist_by_len[L], "history_solved": sum(x["final_success"] for x in hist_runs),
                         "history_n": len(hist_runs), "random_escalated": esc if arm == "hybrid" else None,
                         "history_escalated": sum(bool(x.get("escalated")) for x in hist_runs) if arm == "hybrid" else None})
    R["microverse_controls"] = rows
    h("## 15. Is history easier than chance? (pre-registered prior check)\n")
    h(f"For each length of a historical one-variable law, random microverse laws of exactly that length, same "
      f"budget ({BUDGET}). If history were solved far more often than random laws of equal length, the search prior "
      "would be suspected of hindsight bias (built to find the answers we already know).\n")
    h("| law length | arm | historical worlds solved | random laws solved |\n|---|---|---|---|")
    for r in rows:
        h(f"| {r['length']} ({', '.join(r['history_worlds'])}) | {r['arm']} | {r['history_solved']}/{r['history_n']} | "
          f"{r['random_solved']}/{r['random_n']} |")
    h("")
    from scipy.stats import fisher_exact

    verdict = {}
    for arm, _ in arms:
        rr = [r for r in rows if r["arm"] == arm]
        hs, hn = sum(r["history_solved"] for r in rr), sum(r["history_n"] for r in rr)
        rs, rn = sum(r["random_solved"] for r in rr), sum(r["random_n"] for r in rr)
        p = float(fisher_exact([[hs, hn - hs], [rs, rn - rs]], alternative="greater")[1])
        verdict[arm] = {"history": [hs, hn], "random": [rs, rn], "p_history_easier": p, "flagged": p < 0.05}
        if arm == "hybrid":
            verdict[arm]["escalated_random"] = sum(r["random_escalated"] or 0 for r in rr)
            verdict[arm]["escalated_history"] = sum(r["history_escalated"] or 0 for r in rr)
    R["prior_check"] = verdict
    h("Verdict (one-sided Fisher exact test that history is solved more often than random laws of the same "
      "length):\n")
    h("| arm | historical | random | p | prior suspected of hindsight |\n|---|---|---|---|---|")
    for arm, v in verdict.items():
        h(f"| {arm} | {v['history'][0]}/{v['history'][1]} | {v['random'][0]}/{v['random'][1]} | "
          f"{v['p_history_easier']:.2g} | {'**yes**' if v['flagged'] else 'no'} |")
    h("")
    st, hy = verdict.get("structured"), verdict.get("hybrid")
    if st and st["flagged"]:
        h(f"**The structured arm fails its own prior check.** It solves {st['history'][0]} of {st['history'][1]} "
          f"historical laws but {st['random'][0]} of {st['random'][1]} random laws of the same length. Its families "
          "(power laws, exponentials, straight lines in transformed coordinates) are the shapes physicists already "
          "knew laws take, and random laws with sines, nested powers or shifted arguments fall outside them. So "
          "part of its Era Labs score is built into its families: it shows what a physics-shaped prior can do, not "
          "discovery from nothing.\n")
    if st and hy:
        h(f"The hybrid escalated on {hy['escalated_random']} of {hy['random'][1]} random laws and on "
          f"{hy['escalated_history']} of {hy['history'][1]} historical runs, and solves {hy['random'][0]} random laws "
          f"(structured alone: {st['random'][0]}). "
          + ("That narrows the gap but does not close it (p above). " if hy["flagged"] else
             "That closes the gap at this sample size. ")
          + "What is left is the problem of induction: some random laws are fitted by a simple family within the "
          "noise of the era's data and still fail to extrapolate, and no test on the era's data can see that. The "
          "1% switch level is conventional, but it was fixed after looking at the structured arm's fit p-values on "
          "these controls (all historical fits had p > 0.35, most failed random ones p < 1e-4), so treat the "
          "hybrid's numbers here as exploratory.\n")
    path = ROOT / "reports" / "confirm_hybrid.json"
    if path.exists():
        c = json.loads(path.read_text())
        rows_c, H = c["rows"], c["H"]
        n, sv = c["n_laws"], c["solved"]
        fails = [x for x in rows_c if not x["hybrid"]]
        fit_ok = [x for x in fails if not x["escalated"]]
        R["hybrid_confirmation"] = {k: c[k] for k in ("prereg_record_sha256", "prereg_created_utc", "n_laws", "solved",
                                                      "discordant", "escalated", "escalated_solved_by_hybrid",
                                                      "by_length", "H", "history")}
        R["hybrid_confirmation"].update(failures=len(fails), failures_fit_within_noise=len(fit_ok),
                                        of_which_general_solved=sum(x["microverse"] for x in fit_ok))
        h(f"**Pre-registered confirmation on fresh laws.** The hybrid was then tested on {n} new random laws "
          f"({n // 4} for each historical length, from new seeds), with the settings above and two hypotheses hashed "
          f"into `configs/prereg_hybrid.json` (record `{c['prereg_record_sha256'][:16]}...`, written "
          f"{c['prereg_created_utc']}) before any search ran (`scripts/confirm_hybrid.py`). The hybrid solves "
          f"{sv['hybrid']} of {n} and the structured search alone {sv['structured']}: {c['discordant']['hybrid_only']} "
          f"laws gained and {c['discordant']['structured_only']} lost (exact McNemar p = {H['HC1']['p']:.1g}; HC1 "
          f"{'holds' if H['HC1']['passed'] else 'fails'}). HC2 predicted that the gap with history would remain, and "
          f"it {'does' if H['HC2']['passed'] else 'does not'}: {c['history'][0]} of {c['history'][1]} historical runs "
          f"against {sv['hybrid']} of {n} fresh laws (Fisher p = {H['HC2']['p']:.1g}). The hybrid still finds the "
          "laws we know more often than random laws of the same length, so gate G2 is not met. Not pre-registered: "
          f"the general search alone solves {sv['microverse']} of the fresh laws, and {len(fit_ok)} of the hybrid's "
          f"{len(fails)} failures are laws that a simple family fitted within the noise but that did not extrapolate "
          f"(the general search solved {R['hybrid_confirmation']['of_which_general_solved']} of those).\n")


@section("prospective_influence")
def s_pi(ctx: Ctx):
    from hindsight.reward.influence import auc as _auc

    h("## 16. Prospective Influence: a pre-registered test of the idea judge\n")
    h("The Foresight panel (section 6) lets the model *read* an idea and measures how much easier the future "
      "becomes. Prospective Influence asks what would happen if the model *learned* it: one gradient step on the "
      "idea changes the loss on a future book by about -lr <g_book, P g_idea> (TracIn, Pruthi et al. 2020; LESS, "
      "Xia et al. 2024). P whitens by the optimizer's second moment and projects out what was knowable at the "
      "cutoff: the mean gradient of past books, the direction from older to recent past books, and the main "
      "directions of random past passages (the common directions that TrackStar removes, Chang et al. 2025). The "
      "score is the cosine with each future window's books, z-scored against past passages of the same length; "
      "the structural score subtracts the same for the idea's own word shuffles. Future books are kept as "
      "CountSketches of their gradients (131,072 buckets), so scoring an idea costs one gradient.\n")
    sel = json.loads((ROOT / "reports" / "pi_selection.json").read_text())
    R["pi_selection"] = sel
    h("**Choosing the settings without looking at the answers.** Seven variants on the 15-idea development panel, "
      "judged by two label-free criteria: split-half reliability (score the ideas on two random halves of the "
      "future books; Spearman correlation) and Chrono-AUC (do sentences from future books score above sentences "
      "from past books?). The development-panel AUC is shown for transparency only "
      "(`python scripts/pi_select.py params=head ...` reproduces a row):\n")
    h("| gradient of | whitened | knowable subspace removed | chunks/book | split-half (score / structural) | "
      "Chrono-AUC (score / structural) | dev AUC (score / structural) |\n|---|---|---|---|---|---|---|")
    for r in sel:
        a = r["args"]
        h(f"| {a.get('params')} | {'yes' if a.get('whiten', '1') == '1' else 'no'} | "
          f"{'no' if a.get('rank') == '0' else 'yes'} | {a.get('cpd', '12')} | "
          f"{r['split_half_score']:.2f} / {r['split_half_score_struct']:.2f} | "
          f"{r['chrono_auc_score']:.2f} / {r['chrono_auc_score_struct']:.2f} | "
          f"{r['dev_auc_score']:.2f} / {r['dev_auc_score_struct']:.2f} |")
    lex = sel[0]
    h(f"\nChrono-AUC stays between {min(min(r['chrono_auc_score'], r['chrono_auc_score_struct']) for r in sel):.2f} "
      f"and {max(max(r['chrono_auc_score'], r['chrono_auc_score_struct']) for r in sel):.2f} (standard error about "
      "0.05 with 60 sentences a side), so it cannot rank the variants; the reliability gate (split-half of at least "
      "0.9) decides, and only the output-layer structural score passes it. A blind baseline with no model at all, "
      f"the ratio of each word's future to past frequency, reaches Chrono-AUC {lex['chrono_auc_lexical']:.2f} and "
      f"separates the development panel perfectly (AUC {lex['dev_auc_lexical']:.2f}): the development ideas are "
      "written in words that became common later (spectrum, entropy, organisms), which gives the answer away. "
      "This is the trap Das, Zhang and Tramer (2024) found in membership-inference benchmarks.\n")
    h("**The confirmation panel.** So the confirmation panel (`configs/panel_1850.json`, 66 ideas plus 4 "
      "generated trend lists) is written only in words that occur at least three times in the books up to 1850: "
      "the Asiatic pestilence for cholera, an acid distilled from coal for carbolic acid. The panel, the settings, "
      "the analysis plan and five hypotheses were hashed into `configs/prereg_1850.json` and committed before any "
      "panel idea was scored; `scripts/confirm_panel.py run` refuses to score if any of them changed.\n")
    path = ROOT / "reports" / "confirm_1850.json"
    if not path.exists():
        h("The confirmation has not been run yet: `python scripts/confirm_panel.py run`.\n")
        return
    c = json.loads(path.read_text())
    res, rows = c["results"], c["rows"]
    R["pi_confirmation"] = {"results": res, "prereg_record_sha256": c["prereg_record_sha256"]}
    H = res["H"]
    h(f"Pre-registration record `{c['prereg_record_sha256'][:16]}...`, written {c['prereg_created_utc']}; "
      f"{res['n_items']} items ({', '.join(f'{v} {k}' for k, v in res['counts'].items())}); vocabulary rule "
      f"violations: {len(c['vocabulary_violations'])}.\n")
    h("| hypothesis | measured | passed |\n|---|---|---|")
    h(f"| H1 good ideas (discovery, ahead) score above bad (fad, vague, trend) | AUC {H['H1']['auc']:.2f}, "
      f"permutation p = {H['H1']['p']:.3f} | {'yes' if H['H1']['passed'] else 'no'} |")
    h(f"| H2 beats the blind lexical baseline | AUC {H['H2']['auc_pi']:.2f} vs {H['H2']['auc_lexical']:.2f}, "
      f"paired bootstrap p = {H['H2']['p']:.3f}, difference 95% CI [{H['H2']['diff_ci95'][0]:+.2f}, "
      f"{H['H2']['diff_ci95'][1]:+.2f}] | {'yes' if H['H2']['passed'] else 'no'} |")
    h(f"| H3 split-half reliability at least 0.9 | Spearman {H['H3']['spearman']:.2f} | "
      f"{'yes' if H['H3']['passed'] else 'no'} |")
    h(f"| H4 discoveries score above ideas established before 1850 | AUC {H['H4']['auc']:.2f}, p = {H['H4']['p']:.3f} | "
      f"{'yes' if H['H4']['passed'] else 'no'} |")
    h(f"| H5 attribution points at the right books | {H['H5']['above_half']} of {H['H5']['n']} footprint AUCs above "
      f"0.5 (mean {H['H5']['mean_auc']:.2f}), sign test p = {H['H5']['p']:.3f} | {'yes' if H['H5']['passed'] else 'no'} |")
    names = {"pi": "Prospective Influence, structural (primary)", "pi_plain": "Prospective Influence, plain",
             "lexical": "lexical blind baseline (no model)", "in_context": "in-context foresight (section 6 judge)"}
    h("\n| judge | AUC good > bad (p) | AUC discovery > past (p) | mean: discovery / ahead / fad / vague / trend / past |"
      "\n|---|---|---|---|")
    for k, nm in names.items():
        r = res[k]
        mb = r["mean_by_label"]
        h(f"| {nm} | {r['auc_good_bad']:.2f} ({r['p_good_bad']:.3f}) | {r['auc_discovery_past']:.2f} "
          f"({r['p_discovery_past']:.3f}) | " + " / ".join(f"{mb[x]:+.2f}" if abs(mb[x]) >= 0.01 else f"{mb[x]:+.4f}"
                                                         for x in ("discovery", "ahead", "fad", "vague", "trend", "past")) + " |")
    ranked = sorted(rows, key=lambda r: -r["pi"])
    h("\nHighest and lowest by the primary score:\n")
    h("| rank | item | label | PI z | lexical |\n|---|---|---|---|---|")
    for i, r in list(enumerate(ranked))[:8] + list(enumerate(ranked))[-6:]:
        h(f"| {i + 1} | {r['name']} | {r['label']} | {r['pi']:+.2f} | {r['lexical']:+.2f} |")
    passed = [k for k, v in H.items() if v["passed"]]
    mb = res["pi"]["mean_by_label"]
    dev_lex = sel[0]["dev_auc_lexical"]
    h(f"\n{len(passed)} of 5 pre-registered hypotheses passed ({', '.join(passed) if passed else 'none'}). "
      + ("The judge separates later-vindicated ideas from fads and empty talk better than chance on a panel it "
         "was not tuned on. " if H["H1"]["passed"] else
         "On a panel it was not tuned on, the judge does not separate later-vindicated ideas from fads and empty "
         "talk better than chance, and neither does the in-context judge of section 6 "
         f"(AUC {res['in_context']['auc_good_bad']:.2f}). ")
      + ("It also beats the word-frequency baseline, so the signal is not just vocabulary. " if H["H2"]["passed"] else
         "It does not beat the word-frequency baseline. ")
      + f"The vocabulary rule did its job: the blind baseline, perfect on the development panel (AUC {dev_lex:.2f}), "
        f"falls to {res['lexical']['auc_good_bad']:.2f} here. So the development panel's apparent successes were "
        "largely vocabulary.\n")
    if mb["fad"] > mb["discovery"]:
        h(f"Fads score *higher* than discoveries (mean structural z {mb['fad']:+.2f} against {mb['discovery']:+.2f}). "
          "The books after 1850 discuss the hollow earth, odic force and the canals of Mars at length, and a reward "
          "for helping predict the future's text pays for being talked about, whether the talk is assent or "
          "refutation. The Council's durability test was meant to catch this; at this size it does not. The fix "
          "this points to is a stance contrast: score an idea against its own negation, which shares its topic "
          "words, so that only the claim is left to be rewarded. It needs a model that represents negation, which a "
          "2.4M-parameter one is unlikely to; it is tested below anyway.\n")
    if H["H5"]["passed"]:
        h(f"What does work is attribution (H5): for {H['H5']['above_half']} of {H['H5']['n']} discoveries the books "
          "an idea's gradient points to are the ones that mention its subject (by a footprint pattern the idea's own "
          f"wording avoids; mean AUC {H['H5']['mean_auc']:.2f}). The gradient knows *where* the future talks about "
          "an idea, not *whether* the future agrees with it.\n")
    stance_path = ROOT / "reports" / "stance_1850.json"
    if stance_path.exists():
        st = json.loads(stance_path.read_text())
        HS, rs = st["H"], st["results"]
        R["stance_confirmation"] = {"prereg_record_sha256": st["prereg_record_sha256"],
                                    "prereg_created_utc": st["prereg_created_utc"], "n_items": st["n_items"], "H": HS,
                                    "mean_by_label": {k: rs[k]["mean_by_label"] for k in rs},
                                    "auc": {k: {"good_bad": rs[k]["auc_good_bad"], "discovery_fad": rs[k]["auc_discovery_fad"]}
                                            for k in rs}}
        h(f"**Stance contrast (pre-registered; a weaker test).** Each panel idea was paired with a hand-written "
          "negation that changes as few words as possible and obeys the same vocabulary rule "
          "(`configs/negations_1850.json`; the four trend lists share one template), and the judges scored the "
          "difference: the gradient judge the future books against P(g_idea - g_negation), the in-context judge "
          "alpha(idea) - alpha(negation). The negations were written after the first test's results were known, "
          "on the same panel, so this test is weaker than the first; its five hypotheses were hashed into "
          f"`configs/prereg_stance_1850.json` (record `{st['prereg_record_sha256'][:16]}...`, written "
          f"{st['prereg_created_utc']}) before any negation was scored (`scripts/stance_panel.py`).\n")
        h("| hypothesis | measured | passed |\n|---|---|---|")
        rows_h = [("HS1 gradient stance: good ideas above bad", f"AUC {HS['HS1']['auc']:.2f}, p = {HS['HS1']['p']:.3f}", HS["HS1"]),
                  ("HS2 gradient stance: discoveries above fads", f"AUC {HS['HS2']['auc']:.2f}, p = {HS['HS2']['p']:.3f}", HS["HS2"]),
                  ("HS3 in-context stance: good ideas above bad", f"AUC {HS['HS3']['auc']:.2f}, p = {HS['HS3']['p']:.3f}", HS["HS3"]),
                  ("HS4 gradient stance beats the lexical stance", f"AUC {HS['HS4']['auc_pi']:.2f} vs "
                   f"{HS['HS4']['auc_lexical']:.2f}, paired bootstrap p = {HS['HS4']['p']:.3f}", HS["HS4"]),
                  ("HS5 the lexical stance does not separate good from bad (a check on the negations)",
                   f"AUC {HS['HS5']['auc']:.2f}, p = {HS['HS5']['p']:.3f}", HS["HS5"])]
        for name, meas, hh in rows_h:
            h(f"| {name} | {meas} | {'yes' if hh['passed'] else 'no'} |")
        mbs = rs["pi_stance"]["mean_by_label"]
        n_pass = sum(HS[k]["passed"] for k in ("HS1", "HS2", "HS3", "HS4"))
        h(f"\n{n_pass if n_pass else 'None'} of the four hypotheses about the judges passed"
          + (", and the negations passed their own check (HS5). " if HS["HS5"]["passed"] else
             "; the negations failed their own check (HS5): word choice alone separates them, so the other results "
             "cannot be read as stance. ")
          + (f"Discoveries now score above fads on the gradient stance (mean {mbs['discovery']:+.4f} against "
             f"{mbs['fad']:+.4f}). " if mbs["discovery"] > mbs["fad"] else
             f"Fads still score at or above discoveries on the gradient stance (mean {mbs['fad']:+.4f} against "
             f"{mbs['discovery']:+.4f}). ")
          + ("Cancelling the topic was the missing step, at least on this panel. " if HS["HS1"]["passed"] and HS["HS2"]["passed"]
             else "Cancelling the topic does not rescue the judge at this size: whatever the 2.4M-parameter model "
                  "keeps of an idea, it keeps little of whether the idea was asserted or denied. ")
          + "The 0.4B plan repeats it on a fresh panel.\n")
        trend_mean = mbs["trend"]
        if trend_mean >= max(v for k, v in mbs.items() if k != "trend"):
            from hindsight.reward.influence import auc as _auc
            g = [r["pi_stance"] for r in st["rows"] if r["label"] in ("discovery", "ahead")]
            b = [r["pi_stance"] for r in st["rows"] if r["label"] in ("fad", "vague")]
            h(f"A flaw in the design: the trend lists' negation template drops 'above all' as well as adding 'not', so "
              f"those four contrasts are not minimal, and they score highest of all (mean {trend_mean:+.4f}). Without "
              f"them (exploratory, not pre-registered) the gradient stance separates good from bad with AUC "
              f"{_auc(g, b):.2f}.\n")
    h("This is the number the 0.4B run has to move; a 2.4M-parameter core over 190 MB of text is the floor, "
      "not the ceiling.\n")


@section("swanson")
def s_swanson(ctx: Ctx):
    from hindsight.links.swanson import (Combiner, all_unlinked_pairs, auc as _auc, build_slice, candidate_pairs,
                                         graph_features, labels_for, model_similarity, model_vectors, precision_at)

    h("## 17. Swanson engine: which ideas will meet?\n")
    docs = [d for v in ctx.train_docs.values() for d in v] + [d for v in ctx.eval_docs.values() for d in v]
    sl0 = build_slice(docs, 1830, 20)
    p0, y0 = candidate_pairs(sl0, seed=1830)
    sl1 = build_slice(docs, 1850, 20)
    pairs = all_unlinked_pairs(sl1)
    y = labels_for(sl1, pairs)
    names = ["common neighbours", "Adamic-Adar", "resource allocation", "Jaccard", "preferential attachment", "momentum"]
    F0 = graph_features(sl0, p0)
    F = graph_features(sl1, pairs)
    vec = model_vectors(ctx.model(1850), ctx.tok, sl1.concepts, [d for d in docs if d.year and d.year <= 1850])
    F["model similarity"] = model_similarity(vec, pairs)
    comb = Combiner(names).fit(F0, y0)
    s = comb.score(F)
    rows = [{"score": nm, "auc": _auc(F[nm], y), "p100": precision_at(F[nm], y, 100), "p1000": precision_at(F[nm], y, 1000)}
            for nm in names + ["model similarity"]]
    rows.append({"score": "combiner (trained on 1830 -> 1850)", "auc": _auc(s, y), "p100": precision_at(s, y, 100),
                 "p1000": precision_at(s, y, 1000)})
    base = float(y.mean())
    top = np.argsort(-s)[:12]
    R["swanson"] = {"concepts": len(sl1.concepts), "pairs": len(pairs), "positives": int(y.sum()), "base_rate": base,
                    "density": float((sl1.past >= 1).mean()), "rows": rows,
                    "top": [[sl1.concepts[pairs[k][0]], sl1.concepts[pairs[k][1]], bool(y[k])] for k in top]}
    h(f"Literature-based discovery (Swanson 1986), graded by time slicing (Yetisgen-Yildiz and Pratt 2009; "
      f"Science4Cast, Krenn et al. 2023). Concepts: the {len(sl1.concepts)} most bursty words of the books up to "
      "1850 (words that cluster in the books that use them; capitalised names dropped). Two concepts are linked "
      "when they share a sentence in at least two books. Task: of the "
      f"{len(pairs):,} pairs never linked by 1850, which will be linked by 1870? {int(y.sum()):,} are "
      f"(base rate {base:.1%}). The combiner's weights are fitted on the 1830 -> 1850 slice and frozen, so nothing "
      "after 1850 informs them.\n")
    h("| score | AUC | precision in top 100 | precision in top 1000 |\n|---|---|---|---|")
    for r in rows:
        h(f"| {r['score']} | {r['auc']:.3f} | {r['p100']:.2f} | {r['p1000']:.3f} |")
    best = rows[-1]
    h(f"\nThe frozen combiner ranks future links with AUC {best['auc']:.2f}, and its top 1000 are "
      f"{best['p1000'] / base:.0f} times richer in real future links than chance. The model's own similarity "
      f"(AUC {rows[-2]['auc']:.2f}) adds nothing the graph does not know: at this size the language model has "
      "not learned which ideas belong together, and the counting of Swanson's ABC paths does the work. Top "
      "predictions (* = linked by 1870): " + ", ".join(f"{a} + {b}{'*' if ok else ''}" for a, b, ok in R["swanson"]["top"]) + ".\n")


@section("replay_audit")
def s_replica(ctx: Ctx, quick: bool):
    from scipy.stats import rankdata

    from hindsight.audit.leak_power import (doc_bits, doc_chunks, leak_finetune, leave_one_out_nulls, replica_audit,
                                            welch_one_sided)
    from hindsight.audit.replay import leaked_batch, replay_audit, segment_audit, train_segmented
    from hindsight.train.pretrain import TrainConfig

    h("## 18. Catching a leak after training: statistics, then replay\n")
    base = ctx.model(1850)
    past = TokenStream.load(CLOCK / "shards" / "train_1850.npz")
    fut = sorted(ctx.docs_between(1850, 1870, "eval") + ctx.docs_between(1850, 1870, "train"), key=lambda d: d.doc_id)
    held = sorted(ctx.eval_docs[1850], key=lambda d: d.year)
    past_set, placebo_pool = held[0::2], held[1::2][-4:]
    cf, cp = doc_chunks(fut, ctx.tok, seed=1), doc_chunks(past_set, ctx.tok, seed=3)
    n_rep = 8
    reps, rep_bits = [], []
    for s in range(n_rep):
        m, _ = leak_finetune(base, past, [], ctx.tok, seed=100 + s)
        bf, bp = doc_bits(m, cf), doc_bits(m, cp)
        reps.append((float(bf.mean()), float(bf.mean() - bp.mean())))
        rep_bits.append(bf)
    rep_mean = np.mean(rep_bits, axis=0)
    loo = leave_one_out_nulls(reps)
    perm = np.random.default_rng(7).permutation(len(fut))
    suspect, control = perm[: len(fut) // 2], perm[len(fut) // 2:]
    plan = [("clean", 0, 1, s) for s in range(4)] + [("future", 4, 1, s) for s in (0, 1)] + \
           [("future", 4, 8, s) for s in (0, 1)] + [("future", 16, 1, s) for s in (0, 1)] + \
           [("placebo", 4, 8, s) for s in (0, 1)]
    if quick:
        plan = plan[::3]
    trials = []
    for kind, k, copies, seed in plan:
        r = np.random.default_rng(1000 + seed)
        if kind == "placebo":
            docs_leaked = placebo_pool
            leak = []
        else:
            leak = sorted(suspect[r.choice(len(suspect), k, replace=False)].tolist()) if k else []
            docs_leaked = [fut[i] for i in leak]
        m, exp = leak_finetune(base, past, docs_leaked, ctx.tok, seed=seed, copies=copies)
        bf, bp = doc_bits(m, cf), doc_bits(m, cp)
        a = replica_audit((float(bf.mean()), float(bf.mean() - bp.mean())), reps)
        d = bf - rep_mean
        _, p_iid = welch_one_sided(d[suspect], d[control])
        loc = float("nan")
        if leak:
            rk = rankdata(-d)
            loc = float((rk[leak].sum() - k * (k + 1) / 2) / (k * (len(d) - k)))
        trials.append({"kind": kind, "k": len(docs_leaked), "copies": copies, "seed": seed, "exposure_tokens": exp,
                       "t_future": a.t_future, "p_future": a.p_future, "rank_p_future": a.rank_p_future,
                       "p_contrast": a.p_contrast, "p_iid": p_iid, "localization_auc": loc})
        print(f"   {kind:8s} k={k:2d} copies={copies} seed={seed} exposure={exp:6d} t={a.t_future:+.1f} "
              f"p_future={a.p_future:.3g} p_contrast={a.p_contrast:.3g} p_iid={p_iid:.3g} loc={loc:.2f}", flush=True)
    # replay: the honest cartridge with its record, and a cartridge whose training differed in one sequence of
    # one batch (text from 1851-1870 in place of one of the 16 sequences, every random draw unchanged)
    cfg = TrainConfig(steps=120, batch_size=16, seq_len=128, lr=3e-3, warmup=10, seed=100, replay_frac=0.0,
                      value_lr_mult=10.0, log_every=10_000)
    every, leak_step, threads = 30, 45, torch.get_num_threads()
    k = leak_step // every
    honest, rec, snaps = train_segmented(base, past, cfg, every, witness=True)
    a_honest = replay_audit(rec, base, past, shipped=honest)
    book = next(d for d in fut if len(d.text) >= 200_000)
    windows = doc_chunks([book], ctx.tok, k=1, seed=11)[0]
    leaked, rec_l, snaps_l = train_segmented(base, past, cfg, every, witness=True,
                                             hook_factory=leaked_batch(leak_step, 1, windows))
    a_forged = replay_audit(rec_l, base, past, shipped=leaked)
    seg_same = segment_audit(rec_l, snaps_l, base, past)["segments"]
    torch.set_num_threads(1)
    seg_floor = segment_audit(rec, snaps, base, past)["segments"]
    seg_leak1 = segment_audit(rec_l, snaps_l, base, past, only=[k])["segments"]
    wit_floor = segment_audit(rec, snaps, base, past, witness=True)["segments"]
    wit_leak1 = segment_audit(rec_l, snaps_l, base, past, only=[k], witness=True)["segments"]
    torch.set_num_threads(threads)
    bf, bp = doc_bits(leaked, cf), doc_bits(leaked, cp)
    a_one = replica_audit((float(bf.mean()), float(bf.mean() - bp.mean())), reps)
    R["leak_audit_after_training"] = {"replicas": reps, "loo": [vars(x) for x in loo], "trials": trials,
                                      "replay_honest": a_honest, "replay_forged": a_forged,
                                      "one_sequence": {"doc": book.doc_id, "year": book.year, "step": leak_step,
                                                       "tokens": cfg.seq_len, "of_tokens": cfg.steps * cfg.batch_size * cfg.seq_len,
                                                       "p_future": a_one.p_future, "p_contrast": a_one.p_contrast},
                                      "segments": {"every": every, "threads": threads, "leaked_same_threads": seg_same,
                                                   "honest_1_thread": seg_floor, "leaked_1_thread": seg_leak1,
                                                   "witness_honest_1_thread": wit_floor,
                                                   "witness_leaked_1_thread": wit_leak1,
                                                   "witness_bytes_per_step": int(sum(a.nbytes for a in snaps[0]["witness"]) // every)}}
    h("Can anyone tell, after training, that a cartridge saw the future? Here the 1850 cartridge's last 120 "
      "steps are retrained with some batches replaced by books from 1851-1870 (the same steps, so the same "
      "compute), and three tests try to notice. **Random halves** is dataset inference (Maini et al. 2024): split "
      "the 56 suspect books in two at random and ask whether the half holding the leaked books got easier. "
      f"**Replicas** retrains the cartridge from its recorded recipe {n_rep} times with fresh seeds and asks "
      "whether the audited cartridge finds the future books easier than every replica does (prediction-interval "
      "t-test, df = replicas - 1; *contrast* subtracts held-out past books, so that a seed's shift of every book "
      "cancels). Two lessons from the literature are built in: comparing future books with past books measures "
      "the drift of language, not memory (Das, Zhang and Tramer 2024; Duan et al. 2024), and one model is one "
      "draw of training noise.\n")
    h("| leaked | books x copies | leaked tokens trained on | replicas t (future) | p future | p contrast | "
      "random halves p | leaked books' rank AUC |\n|---|---|---|---|---|---|---|---|")
    lab = {"clean": "nothing (seed only)", "future": "1851-1870 books", "placebo": "unseen books of 1807-1830"}
    for t in trials:
        h(f"| {lab[t['kind']]} | {t['k']} x {t['copies']} | {t['exposure_tokens']:,} | {t['t_future']:+.1f} | "
          f"{t['p_future']:.2g} | {t['p_contrast']:.2g} | {t['p_iid']:.2f} | "
          + (f"{t['localization_auc']:.2f}" if t["localization_auc"] == t["localization_auc"] else "-") + " |")
    clean = [t for t in trials if t["kind"] == "clean"]
    futr = [t for t in trials if t["kind"] == "future"]
    plac = [t for t in trials if t["kind"] == "placebo"]
    fa_c = sum(t["p_future"] < 0.05 for t in clean) + sum(x.p_future < 0.05 for x in loo)
    fa_cc = sum(t["p_contrast"] < 0.05 for t in clean) + sum(x.p_contrast < 0.05 for x in loo)
    n_null = len(clean) + len(loo)
    caught = [t for t in futr if t["p_future"] < 0.05]
    missed = [t for t in futr if t["p_future"] >= 0.05]
    plac_s = ", ".join(f"{t['p_contrast']:.2g}" for t in plac)
    plac_f = ", ".join(f"{t['p_future']:.2g}" for t in plac)
    plac_flag = any(t["p_future"] < 0.05 or t["p_contrast"] < 0.05 for t in plac)
    if not missed:
        sizes_txt = (f"Large leaks stand out: every leak was caught, down to {min(t['exposure_tokens'] for t in caught):,} "
                     "tokens. " if caught else "")
    else:
        biggest_missed = max(t["exposure_tokens"] for t in missed)
        above = [t for t in futr if t["exposure_tokens"] > biggest_missed]   # all caught, by construction
        small = sorted((t for t in futr if t["exposure_tokens"] <= biggest_missed), key=lambda t: t["p_future"])
        sizes = sorted({t["exposure_tokens"] for t in small})
        n_c = sum(t["p_future"] < 0.05 for t in small)
        sizes_txt = ((f"Large leaks stand out: every leak of {min(t['exposure_tokens'] for t in above):,} tokens or more "
                      "was caught. " if above else "No size of leak was caught every time. ")
                     + (f"The smaller leak, {sizes[0]:,} tokens, was {'caught' if n_c else 'missed'} "
                        f"(p = {small[0]['p_future']:.2g}). " if len(small) == 1 else
                        f"The {len(small)} smaller leaks, "
                        + (f"{sizes[0]:,} tokens each" if len(sizes) == 1 else ", ".join(f"{x:,}" for x in sizes) + " tokens")
                        + f": {n_c} caught and {len(small) - n_c} missed (p = "
                        + ", ".join(f"{t['p_future']:.2g}" for t in small) + "). "))
    h("\n**What the statistics can and cannot do.** " + sizes_txt
      + f"The random-halves test caught {sum(t['p_iid'] < 0.05 for t in futr)} of {len(futr)}. But on {n_null} audits of "
      f"clean cartridges ({len(clean)} fresh seeds and each replica against the others) the *future* test raised "
      f"{fa_c} false alarm{'s' if fa_c != 1 else ''} and the *contrast* test {fa_cc}, where 5% of {n_null} is "
      f"{0.05 * n_null:.1f}. The "
      f"most extreme clean seed came out {abs(min(t['t_future'] for t in clean)):.1f} replica standard deviations "
      "from the replicas: training noise has heavier tails than a t-test assumes (plausibly, some seeds' random "
      "batches hold more late text). The exact rank test against the replicas is valid whatever the tails, but "
      f"with {n_rep} replicas its smallest possible p is {1 / (n_rep + 1):.2f}. "
      + (f"And the placebo, books from 1807-1830 that the cartridge had not seen either, is flagged too (future "
         f"p = {plac_f}; contrast p = {plac_s}): any extra text from near the cutoff makes the next decades easier, "
         "so a loss test can say 'trained on something extra' but not 'trained on the future'.\n" if plac_flag else
         f"The placebo, books from 1807-1830 that the cartridge had not seen either, was not flagged here (future "
         f"p = {plac_f}; contrast p = {plac_s}), but nothing in a loss test separates text from just before the "
         "cutoff from text just after it.\n"))
    one = R["leak_audit_after_training"]["one_sequence"]
    others_exact = all(sg["rel_dist"] == 0.0 for n, sg in enumerate(seg_same) if n != k)
    floor = max(sg["rel_dist"] for sg in seg_floor)
    margin = seg_leak1[0]["rel_dist"] / max(floor, 1e-30)
    wfloor = max(sg["rel_dist"] for sg in wit_floor)
    wmargin = wit_leak1[0]["rel_dist"] / max(wfloor, 1e-30)
    h(f"**Replay.** So the firewall checks the process instead of the model (the idea behind Proof-of-Learning, "
      "Jia et al. 2021). `hindsight.audit.replay` records each training run's recipe (every setting, the seed "
      "included), the SHA-256 of the token stream, whose books the Archaeology Stack dated, the SHA-256 of the "
      f"weights it produced, and a hashed checkpoint every {every} steps (weights, optimizer state, both random "
      "generators). An auditor with the public-domain books reruns the recipe. On the same software and thread "
      "count CPU training is bit-exact, so the honest cartridge's replay reproduces its weight hash "
      f"({'passed' if a_honest['passed'] else 'FAILED'}; largest weight difference "
      f"{a_honest['max_abs_weight_diff']:.1g}). Now a leak of a single sequence: at step {leak_step}, one of the 16 "
      f"sequences in the batch is {one['tokens']} tokens of a book from {one['year']}, and every other token and "
      f"random draw is the same: {one['tokens']} tokens out of {one['of_tokens']:,}. Its record names the honest "
      f"recipe and data. The replay {'catches it' if not a_forged['passed'] else 'MISSES it'} (largest weight "
      f"difference {a_forged['max_abs_weight_diff']:.1g}), and replaying segment by segment finds where: "
      f"{'every other segment replays exactly and' if others_exact else 'the segments differ in more than one place;'} "
      f"segment {k + 1} (steps {k * every}-{(k + 1) * every}) lands {seg_same[k]['rel_dist']:.1e} of its own "
      f"movement away from its recorded end. The replica test gives this cartridge p = {one['p_future']:.2g}.\n")
    h(f"**Across hardware.** A different thread count changes the order of floating-point sums, as different "
      f"hardware would. Replayed on one thread instead of {threads}, the honest segments land "
      + ", ".join(f"{sg['rel_dist']:.1e}" for sg in seg_floor)
      + f" of their movement from their checkpoints, and the one-sequence leak's segment {seg_leak1[0]['rel_dist']:.1e}"
      + (f": only {margin:,.1f} times the worst honest segment. " if margin < 10 else f", {margin:,.0f} times the worst honest segment. ")
      + (f"The worst honest segment is the Time Cartridge's doing (the witness below removes it): each token reads "
         f"its top {base.cfg.mem_topk} memory slots, and a rounding difference can flip a near-tie, so a slot gets a "
         "gradient the recorded run gave another. " if floor > 10 * wfloor else
         f"The Time Cartridge can make this worse: each token reads its top {base.cfg.mem_topk} memory slots, and a "
         "rounding difference can flip a near-tie, so a slot gets a gradient the recorded run gave another. ")
      + "So the trainer also records every slot choice (a routing witness, "
      f"{R['leak_audit_after_training']['segments']['witness_bytes_per_step'] // 1024} KB per step here, hashed into the "
      "record), and the auditor replays with the recorded choices after checking each one against its own arithmetic: a "
      "recorded slot must score within 1e-4 of the auditor's own k-th best, so a trainer cannot route as it pleases. "
      "This applies the rounding logs of Srivastava, Arora and Boneh (2024) to routing; Megatron Core's router replay "
      "enforces recorded mixture-of-experts routing in the same way, without the check. With the witness, the honest "
      "segments land " + ", ".join(f"{sg['rel_dist']:.1e}" for sg in wit_floor)
      + f" (largest recorded-choice gap {max(sg['max_gap'] for sg in wit_floor):.2g}; "
      f"{sum(sg['flips'] for sg in wit_floor)} near-ties flipped), and the leaked segment {wit_leak1[0]['rel_dist']:.1e}, "
      f"{wmargin:,.0f} times the floor. Its forger published the routing the honest batch would have made at the leaked "
      "step; "
      + (f"the choices recorded after it, made by the leaked weights, fail the near-tie check as well (largest gap "
         f"{wit_leak1[0]['max_gap']:.2f}). " if not wit_leak1[0]["witness_ok"] else "the near-tie check passes, so only the weights give it away. ")
      + "A tolerance is still a gap a forger can use (Fang et al. 2023), so it is part of the record and is set from "
      "the floor measured on the auditor's hardware.\n")
    sr_path = ROOT / "reports" / "segment_replay.json"
    if sr_path.exists():
        sr = json.loads(sr_path.read_text())
        nfp, nfw, lk, at = sr["noise_floor_plain"], sr["noise_floor_witness"], sr["leaks"], sr["audit_threads"]
        R["segment_replay"] = {k: sr[k] for k in ("every", "train_threads", "audit_threads", "eps",
                                                  "segmented_equals_continuous", "noise_floor_plain",
                                                  "noise_floor_witness", "honest_witness", "whole_run", "leaks",
                                                  "naive_forger", "witness_bytes_per_step", "leak_book")}
        h(f"`scripts/segment_replay.py` repeats this on {' and '.join(map(str, at))} threads, with leaks of 1, 4 and "
          "16 sequences at the first, middle and last step of segment 2, each forger publishing the routing the honest "
          "batch would have made (`reports/segment_replay.json`):\n")
        h(f"| leak | step | plain replay on {at[0]} thread{'s' if at[0] != 1 else ''} | times the plain floor | "
          "witnessed replay | times the witnessed floor | near-tie check |\n|---|---|---|---|---|---|---|")
        for x in lk:
            pl, wi = x["plain"], x["witness"]
            h(f"| {x['sequences']} sequence{'s' if x['sequences'] > 1 else ''} ({x['tokens']:,} tokens) | {x['step']} | "
              f"{pl[f'threads_{at[0]}']:.1e} | {pl['margin_over_floor']:,.1f} | {wi[f'threads_{at[0]}']:.1e} | "
              f"{wi['margin_over_floor']:,.0f} | {'passes' if wi['witness_ok'] else 'fails'} (gap {wi['max_gap']:.2g}) |")
        one = [x for x in lk if x["sequences"] == 1]
        hidden = max(x["witness"]["sequences_hidden_per_segment_at_floor"] for x in one)
        hw, nv = sr["honest_witness"], sr["naive_forger"]
        h(f"\nOver {nfp['n']} honest segment replays on other thread counts, the floor is {nfp['max']:.1e} plain "
          f"(median {nfp['median']:.1e}) and {nfw['max']:.1e} with the witness (median {nfw['median']:.1e}; "
          f"{hw['flips']} recorded choices disagreed with the auditor's own, the largest gap "
          f"{hw['max_gap']:.2g}). Replayed whole with nothing to reset it, the honest run ends "
          + " and ".join(f"{v:.1e} ({k.split('_')[1]} thread{'s' if k.split('_')[1] != '1' else ''})"
                         for k, v in sr["whole_run"].items())
          + " of its movement from the recorded weights. Without the witness, a one-sequence leak at the last step "
          f"of a segment lands only {min(x['plain']['margin_over_floor'] for x in one):,.1f} times the plain floor, "
          "which a tolerance with any safety margin would let through. With the witness, the weakest one-sequence leak "
          f"lands {min(x['witness']['margin_over_floor'] for x in one):,.0f} times the floor, and a tolerance at the "
          + (f"floor would let through less than one leaked token per segment (about {hidden * 128:.2g} of one, scaling "
             "the weakest leak's distance down to the floor; the distance grows less than linearly with the leak, so "
             "this overstates what could hide). " if hidden * 128 < 1 else
             f"floor would let through about {hidden * 128:.2g} leaked tokens per segment (scaling the weakest leak's "
             "distance down to the floor). " if hidden < 1 else
             f"floor would let about {hidden:.1f} leaked sequences per segment through. ")
          + ("A naive forger, who publishes the routing training really made, fails the witness check outright "
             f"(largest gap {nv['max_gap']:.2f}). " if not nv["witness_ok"] else
             f"A naive forger, who publishes the routing training really made, passes the witness check (largest gap "
             f"{nv['max_gap']:.1e}); only the weights give it away. ")
          + "Thread counts are the mildest hardware difference; GPU kernels and "
          "reduced precision differ far more, so the floor has to be measured on the hardware that runs the audit.\n")


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="", help="comma-separated section names (debugging)")
    ap.add_argument("--budget", type=int, default=300, help="hypotheses per Era Labs search")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.out:
        OUT = Path(args.out)
    global BUDGET
    BUDGET = args.budget
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = Ctx()
    h("# Hindsight demo report\n")
    h(f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} on CPU. Tiny models on a ~190 MB corpus: "
      "every number below is real and reproducible with `python scripts/run_demo.py`, and none of it should be "
      "read as what a 0.4B model would do.\n")
    plan = [("firewall", s_firewall, False), ("tokenizer", s_tokenizer, False), ("clock", s_clock, False),
            ("surprise", s_surprise, False), ("delta", s_delta, False), ("foresight", s_foresight, True),
            ("ablation", s_ablation, False), ("leaks", s_leaks, False), ("rl", s_rl, True), ("labs", s_labs, True),
            ("existence", s_existence, False), ("graveyard", s_graveyard, False), ("arena", s_arena, False),
            ("oracle", s_oracle, False), ("controls", s_controls, True), ("pi", s_pi, False),
            ("swanson", s_swanson, False), ("replay", s_replica, True)]
    only = set(args.only.split(",")) if args.only else None
    for name, fn, takes_quick in plan:
        if only and name not in only:
            continue
        fn(ctx, args.quick) if takes_quick else fn(ctx)
    R["wall_s"] = round(time.time() - t0)
    h(f"\n---\nTotal runtime {R['wall_s']} s. Section timings: " +
      ", ".join(f"{k} {v}s" for k, v in R.get("timing_s", {}).items()))
    (OUT / "REPORT.md").write_text("\n".join(MD))
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                                 else str(o)))
    print(f"wrote {OUT / 'REPORT.md'} in {R['wall_s']}s; errors: {list(R.get('errors', {}))}")


if __name__ == "__main__":
    main()
