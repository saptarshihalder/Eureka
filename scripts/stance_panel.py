"""Pre-registered stance-contrast test of the 1850 judges: score each idea against its own negation.

The first confirmation (scripts/confirm_panel.py) failed partly because fads scored above
discoveries: the books after 1850 discuss the hollow earth at length, and a reward for helping
predict the future's text pays for being talked about. An idea and its negation share their
topic, so scoring the difference leaves only the claim. This reuses the 70-item panel; the
negations (configs/negations_1850.json) were written after the first test's results were known,
so this is a weaker test than the first and is reported as such.

    python scripts/stance_panel.py check     # vocabulary rule on the negations (must pass before prereg)
    python scripts/stance_panel.py prereg    # hash negations, settings and hypotheses (commit before `run`)
    python scripts/stance_panel.py run       # refuses if anything changed; writes reports/stance_1850.json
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

import confirm_panel as CP  # noqa: E402
from hindsight.reward.influence import auc, perm_test_auc  # noqa: E402
from hindsight.reward.panel import (file_sha256, period_vocabulary, preregister, verify_prereg,  # noqa: E402
                                    vocabulary_violations)

NEG = ROOT / "configs" / "negations_1850.json"
PREREG = ROOT / "configs" / "prereg_stance_1850.json"
OUT = ROOT / "reports" / "stance_1850.json"
TREND_PREFIX = "In the coming years men of science will be occupied above all with "

ANALYSIS = {
    "scores": {
        "pi_stance": "mean over the three future windows of the projected cosine between P(g_idea - g_negation) and "
                     "the mean future book (the gradient judge's settings are those pre-registered for the first test)",
        "in_context_stance": "alpha_struct(idea) - alpha_struct(negation) from the section 6 judge (48 chunks)",
        "lexical_stance": "LexicalFuture(idea) - LexicalFuture(negation), the blind baseline",
    },
    "groups": {"good": CP.GOOD, "bad": CP.BAD},
    "tests": "one-sided exact-style permutation tests of AUC (20000 permutations); paired bootstrap over items "
             "(10000 draws) for the comparison with the lexical baseline; level 0.05 for each hypothesis",
    "descriptive": "pi drift (future minus past placebo), per-label means, discovery vs past, fad vs past",
}
HYPOTHESES = [
    "HS1: the stance-contrast gradient judge scores good ideas (discovery, ahead) above bad ones (fad, vague, trend)",
    "HS2: the stance-contrast gradient judge scores discoveries above fads",
    "HS3: the stance-contrast in-context judge scores good ideas above bad ones",
    "HS4: the stance-contrast gradient judge beats the stance-contrast lexical baseline on good versus bad",
    "HS5 (a check on the negations): the lexical stance contrast does not separate good from bad ideas (p >= 0.05)",
]


def config() -> dict:
    return {"judge": CP.CFG.to_dict(), "panel": CP.PANEL.name, "panel_sha256": file_sha256(CP.PANEL),
            "n_perm": CP.N_PERM, "n_boot": CP.N_BOOT, "in_context_chunks": 48}


def negation_of(label: str, name: str, text: str, negs: dict) -> str:
    if label == "trend":
        if not text.startswith(TREND_PREFIX):
            raise ValueError(f"unexpected trend text: {text[:80]}")
        return negs["trend_template"].format(words=text[len(TREND_PREFIX):].rstrip("."))
    return negs["negations"][name]


def _vocab(ctx):
    docs = ctx.docs_between(-10000, CP.CUTOFF + 1, "train") + ctx.docs_between(-10000, CP.CUTOFF + 1, "eval")
    return period_vocabulary(docs, CP.CUTOFF)


def cmd_check():
    ctx, items = CP.ctx_and_items()
    negs = json.loads(NEG.read_text())
    vocab = _vocab(ctx)
    bad = {}
    for lab, name, text, _ in items:
        v = vocabulary_violations(negation_of(lab, name, text, negs), vocab)
        if v:
            bad[name] = v
    missing = [n for lab, n, _, _ in items if lab != "trend" and n not in negs["negations"]]
    print(f"items {len(items)}; missing negations: {missing or 'none'}; vocabulary violations: {bad or 'none'}")
    if bad or missing:
        raise SystemExit(1)


def cmd_prereg():
    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists: a pre-registration is written once")
    rec = preregister(NEG, config(), HYPOTHESES, PREREG, analysis=ANALYSIS)
    print(json.dumps({k: rec[k] for k in ("panel_sha256", "config_sha256", "record_sha256", "created_utc")}, indent=1))


def _boot_diff(a_good, a_bad, b_good, b_bad):
    return CP.paired_bootstrap(a_good, a_bad, b_good, b_bad, n=CP.N_BOOT)


def cmd_run():
    rec = verify_prereg(PREREG, NEG, config())
    if rec.get("analysis") != json.loads(json.dumps(ANALYSIS)) or rec.get("hypotheses") != HYPOTHESES:
        raise SystemExit("the analysis plan or the hypotheses differ from the pre-registration")
    torch.manual_seed(0)
    t0 = time.time()
    ctx, items = CP.ctx_and_items()
    negs = json.loads(NEG.read_text())
    vocab = _vocab(ctx)
    pi, lex, ic = CP.judges(ctx)
    print(f"judges built in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for lab, name, text, _ in items:
        neg = negation_of(lab, name, text, negs)
        c = pi.contrast(text, neg)
        a_i, a_n = ic.score(text).alpha_struct, ic.score(neg).alpha_struct
        rows.append({"label": lab, "name": name, "text": text, "negation": neg,
                     "vocabulary_violations": vocabulary_violations(neg, vocab),
                     "pi_stance": c["score"], "pi_drift": c["drift"], "pi_windows": c["proj"],
                     "in_context_idea": a_i, "in_context_negation": a_n, "in_context_stance": a_i - a_n,
                     "lexical_stance": lex.score(text) - lex.score(neg)})
        r = rows[-1]
        print(f"  {name:34s} {lab:9s} PI={r['pi_stance']:+.4f} drift={r['pi_drift']:+.4f} "
              f"ic={r['in_context_stance']:+.4f} lex={r['lexical_stance']:+.3f}", flush=True)

    def grp(key, labels):
        return [r[key] for r in rows if r["label"] in labels]

    res = {}
    for key in ("pi_stance", "in_context_stance", "lexical_stance", "pi_drift"):
        g, b = grp(key, CP.GOOD), grp(key, CP.BAD)
        d, f, p = grp(key, ["discovery"]), grp(key, ["fad"]), grp(key, ["past"])
        res[key] = {"auc_good_bad": auc(g, b), "p_good_bad": perm_test_auc(g, b, n=CP.N_PERM),
                    "auc_discovery_fad": auc(d, f), "p_discovery_fad": perm_test_auc(d, f, n=CP.N_PERM),
                    "auc_discovery_past": auc(d, p), "auc_past_fad": auc(p, f),
                    "mean_by_label": {lab: float(np.mean(grp(key, [lab])))
                                      for lab in ("discovery", "ahead", "fad", "vague", "trend", "past")}}
    p4, lo, hi = _boot_diff(grp("pi_stance", CP.GOOD), grp("pi_stance", CP.BAD),
                            grp("lexical_stance", CP.GOOD), grp("lexical_stance", CP.BAD))
    H = {
        "HS1": {"auc": res["pi_stance"]["auc_good_bad"], "p": res["pi_stance"]["p_good_bad"]},
        "HS2": {"auc": res["pi_stance"]["auc_discovery_fad"], "p": res["pi_stance"]["p_discovery_fad"]},
        "HS3": {"auc": res["in_context_stance"]["auc_good_bad"], "p": res["in_context_stance"]["p_good_bad"]},
        "HS4": {"auc_pi": res["pi_stance"]["auc_good_bad"], "auc_lexical": res["lexical_stance"]["auc_good_bad"],
                "p": p4, "ci95": [lo, hi]},
        "HS5": {"auc": res["lexical_stance"]["auc_good_bad"], "p": res["lexical_stance"]["p_good_bad"]},
    }
    for k in ("HS1", "HS2", "HS3", "HS4"):
        H[k]["passed"] = bool(H[k]["p"] < 0.05)
    H["HS5"]["passed"] = bool(H["HS5"]["p"] >= 0.05)
    out = {"prereg_record_sha256": rec["record_sha256"], "prereg_created_utc": rec["created_utc"],
           "n_items": len(rows), "results": res, "H": H, "rows": rows, "wall_s": round(time.time() - t0)}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({"H": H, "wall_s": out["wall_s"]}, indent=1))


if __name__ == "__main__":
    {"check": cmd_check, "prereg": cmd_prereg, "run": cmd_run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
