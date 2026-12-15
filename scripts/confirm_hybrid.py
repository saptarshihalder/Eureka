"""Pre-registered confirmation of the hybrid law search on fresh random laws.

The hybrid's switch level (chi-square p < 1%) was fixed after looking at the structured arm's
fits on the demo's controls (generator seeds 100 + length). This script tests it on laws
nobody has looked at: new generator seeds, the same lengths, the same budget.

    python scripts/confirm_hybrid.py panel     # draw the fresh laws, write configs/hybrid_controls.json
    python scripts/confirm_hybrid.py prereg    # hash panel, settings and hypotheses (commit before `run`)
    python scripts/confirm_hybrid.py run       # refuses if anything changed; writes reports/confirm_hybrid.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scipy.stats import binomtest, fisher_exact  # noqa: E402

from hindsight.labs.expr import Expr  # noqa: E402
from hindsight.labs.microverse import PRIOR_SIGNATURE, complexity_matched_controls  # noqa: E402
from hindsight.labs.search import discover  # noqa: E402
from hindsight.labs.structured import hybrid_discover, structured_discover  # noqa: E402
from hindsight.labs.worlds import rel_err  # noqa: E402
from hindsight.reward.panel import file_sha256, preregister, verify_prereg  # noqa: E402

PANEL = ROOT / "configs" / "hybrid_controls.json"
PREREG = ROOT / "configs" / "prereg_hybrid.json"
OUT = ROOT / "reports" / "confirm_hybrid.json"
PROPOSER = ROOT / "runs" / "proposer" / "proposer.pt"
LENGTHS = (3, 5, 6, 8)          # the lengths of the historical one-variable laws
PER_LENGTH = 24
SEED_BASE = 1000                # the demo's controls used 100 + length
HISTORY = [33, 33]              # historical one-variable runs the hybrid solved in the demo run (runs/demo/results.json)

CONFIG = {
    "budget": 300,
    "alpha": 0.01,
    "min_rest": 20,
    "search_seed": "index of the law within its length",
    "success": "median relative error on the held-out points <= max(0.05, 3 * noise)",
    "proposer_prior_signature": PRIOR_SIGNATURE,
}
ANALYSIS = {
    "primary": "exact one-sided McNemar test (binomial on discordant pairs) that the hybrid solves more fresh laws "
               "than the structured search alone",
    "secondary": "one-sided Fisher exact test that history (33/33 in the demo run) is solved more often than the "
                 "fresh random laws by the hybrid",
    "descriptive": "microverse proposer alone on the same laws; escalation counts; solve rate among escalated laws",
    "level": 0.05,
}
HYPOTHESES = [
    "HC1: on the 96 fresh random laws the hybrid solves more than the structured search alone (McNemar p < 0.05)",
    "HC2: the gap between history and random laws remains for the hybrid (Fisher p < 0.05)",
]


def config() -> dict:
    return {**CONFIG, "proposer_sha256": file_sha256(PROPOSER)}


def cmd_panel():
    if PANEL.exists():
        raise SystemExit(f"{PANEL} exists: the panel is drawn once")
    laws = []
    for L in LENGTHS:
        for i, u in enumerate(complexity_matched_controls(L, 1, PER_LENGTH, seed=SEED_BASE + L)):
            laws.append({"length": L, "index": i, "law": " ".join(u.expr.tokens), "consts": u.consts.tolist(),
                         "noise": u.noise, "X": u.X.tolist(), "y": u.y.tolist(), "sigma": u.sigma.tolist(),
                         "X_test": u.X_test.tolist(), "y_test": u.y_test.tolist()})
    PANEL.write_text(json.dumps({"generator_seeds": {L: SEED_BASE + L for L in LENGTHS}, "laws": laws}))
    print(f"wrote {len(laws)} laws to {PANEL} (sha256 {file_sha256(PANEL)[:16]}...)")


def cmd_prereg():
    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists: a pre-registration is written once")
    rec = preregister(PANEL, config(), HYPOTHESES, PREREG, analysis=ANALYSIS)
    print(json.dumps({k: rec[k] for k in ("panel_sha256", "config_sha256", "record_sha256", "created_utc")}, indent=1))


def _proposer():
    from hindsight.labs.proposer import LawProposer

    ck = torch.load(PROPOSER, map_location="cpu", weights_only=False)
    m = LawProposer(d=ck["d"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def cmd_run():
    rec = verify_prereg(PREREG, PANEL, config())
    if rec.get("analysis") != json.loads(json.dumps(ANALYSIS)) or rec.get("hypotheses") != HYPOTHESES:
        raise SystemExit("the analysis plan or the hypotheses differ from the pre-registration")
    torch.manual_seed(0)
    prop = _proposer()
    laws = json.loads(PANEL.read_text())["laws"]
    t0 = time.time()
    rows = []
    for d in laws:
        X, y, s = np.array(d["X"]), np.array(d["y"]), np.array(d["sigma"])
        Xt, yt = np.array(d["X_test"]), np.array(d["y_test"])
        tol = max(0.05, 3 * d["noise"])
        succ = (lambda law, Xt=Xt, yt=yt, tol=tol: rel_err(law.predict(Xt), yt) <= tol)
        st = structured_discover(X, y, s, budget=CONFIG["budget"], seed=d["index"], success=succ)
        hy = hybrid_discover(X, y, s, budget=CONFIG["budget"], proposer=prop, seed=d["index"], success=succ,
                             alpha=CONFIG["alpha"], min_rest=CONFIG["min_rest"])
        mv = discover(X, y, s, budget=CONFIG["budget"], proposer=prop, seed=d["index"], success=succ)
        rows.append({"length": d["length"], "index": d["index"], "law": Expr.parse(d["law"]).infix(np.array(d["consts"])),
                     "structured": bool(st.final_success), "hybrid": bool(hy.final_success),
                     "microverse": bool(mv.final_success), "escalated": bool(hy.escalated), "fit_p": hy.gof_p,
                     "hybrid_stage": hy.stage})
        r = rows[-1]
        print(f"  L={r['length']} #{r['index']:2d} S={'+' if r['structured'] else '.'} H={'+' if r['hybrid'] else '.'} "
              f"M={'+' if r['microverse'] else '.'} esc={'y' if r['escalated'] else 'n'} {r['law'][:60]}", flush=True)
    n = len(rows)
    s_ok, h_ok, m_ok = (sum(r[a] for r in rows) for a in ("structured", "hybrid", "microverse"))
    gain = sum(r["hybrid"] and not r["structured"] for r in rows)
    loss = sum(r["structured"] and not r["hybrid"] for r in rows)
    p1 = binomtest(gain, gain + loss, 0.5, alternative="greater").pvalue if gain + loss else 1.0
    p2 = float(fisher_exact([[HISTORY[0], HISTORY[1] - HISTORY[0]], [h_ok, n - h_ok]], alternative="greater")[1])
    esc = [r for r in rows if r["escalated"]]
    res = {
        "prereg_record_sha256": rec["record_sha256"], "prereg_created_utc": rec["created_utc"], "n_laws": n,
        "solved": {"structured": s_ok, "hybrid": h_ok, "microverse": m_ok},
        "discordant": {"hybrid_only": gain, "structured_only": loss},
        "escalated": len(esc), "escalated_solved_by_hybrid": sum(r["hybrid"] for r in esc),
        "escalated_solved_by_structured": sum(r["structured"] for r in esc),
        "by_length": {L: {a: sum(r[a] for r in rows if r["length"] == L) for a in ("structured", "hybrid", "microverse")}
                      for L in LENGTHS},
        "H": {"HC1": {"p": p1, "passed": bool(p1 < ANALYSIS["level"])},
              "HC2": {"p": p2, "passed": bool(p2 < ANALYSIS["level"])}},
        "history": HISTORY, "rows": rows, "wall_s": round(time.time() - t0),
    }
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("solved", "discordant", "escalated", "escalated_solved_by_hybrid", "H",
                                          "wall_s")}, indent=1))


if __name__ == "__main__":
    {"panel": cmd_panel, "prereg": cmd_prereg, "run": cmd_run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
