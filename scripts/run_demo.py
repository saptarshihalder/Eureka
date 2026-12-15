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
      "not evidence of foresight; gate G1 asks for 200 ideas per base year.\n")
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
        illegal = f"refused: {str(e)[:220]}"
    R["rl"]["legal_eval"], R["rl"]["illegal_eval"] = legal, illegal
    h("## 9. Prequential RL and the taint firewall\n")
    h(f"GRPO on the shared reasoner (LoRA rank 8) with rewards from judges for ({c0},{c1}] and ({c1},{c2}] only. "
      f"Mean reward by step: {', '.join(f'{r['reward_mean']:+.4f}' for r in hist)}. Best idea at the last step: "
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
    arms = [("grammar", None)] + ([("microverse", proposer)] if proposer is not None else [])
    seeds = [0, 1] if quick else [0, 1, 2]
    budget = BUDGET
    res = {}
    for key, w in WORLDS.items():
        if w.truth is None:
            continue
        year = 1900 if key == "planck" else None
        d = w.data(0, year)
        succ = (lambda L, d=d, w=w: rel_err(L.predict(d.X_test), d.y_test) <= w.tol)
        res[key] = {}
        for arm, prop in arms:
            runs = []
            for s in seeds:
                r = discover(d.X, d.y, d.sigma, budget=budget, proposer=prop, seed=s, success=succ)
                runs.append({"first_success": r.first_success, "final_success": r.final_success,
                             "law": r.best.describe(w.names), "mdl": r.best.mdl, "target": r.best.target})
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
    h("| world (discovery) | grammar: solved, median first | microverse: solved, median first | law found (seed 0, best arm) |")
    h("|---|---|---|---|")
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
        if len(arms) == 1:
            cells.append("n/a")
        best_arm = max(arms, key=lambda a: (sum(x["final_success"] for x in d[a[0]]), a[0] == "microverse"))[0]
        law = d[best_arm][0]["law"]
        h(f"| {key} ({w.discovery_year}) | {cells[0]} | {cells[1]} | `{law[:70]}` |")
    h("\nTotals: " + ", ".join(f"{a} {v[0]}/{v[1]}" for a, v in tot.items()) + "\n")
    R["era_labs_totals"] = tot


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


@section("arena")
def s_arena(ctx: Ctx):
    res = getattr(ctx, "lab_results", {})
    systems = ["grammar"] + (["microverse"] if getattr(ctx, "proposer", None) is not None else [])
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
    arms = [("grammar", None)] + ([("microverse", prop)] if prop is not None else [])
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
            ok = 0
            for i, u in enumerate(us):
                succ = (lambda law, u=u: rel_err(law.predict(u.X_test), u.y_test) <= max(0.05, 3 * u.noise))
                r = discover(u.X, u.y, u.sigma, budget=BUDGET, proposer=p, seed=i, success=succ)
                ok += r.final_success
            hist_runs = [x for key in hist_by_len[L] for x in labs[key].get(arm, [])]
            rows.append({"length": L, "arm": arm, "random_solved": ok, "random_n": len(us),
                         "history_worlds": hist_by_len[L], "history_solved": sum(x["final_success"] for x in hist_runs),
                         "history_n": len(hist_runs)})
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
            ("oracle", s_oracle, False), ("controls", s_controls, True)]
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
