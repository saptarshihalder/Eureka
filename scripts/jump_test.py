"""The jump test: predictions from dated 1899 inputs, registered before they are scored.

    python scripts/jump_test.py register   # run the engine; write reports/jump_predictions.json and
                                           # configs/prereg_jump.json (hashes of inputs, engine, predictions)
    python scripts/jump_test.py score      # verify the registration, rerun the engine, then score against
                                           # configs/jump_checks.json; write reports/jump_1899.json

The engine (hindsight/jump) never opens jump_checks.json; only hindsight/jump/score.py does.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hindsight.jump import engine as E  # noqa: E402
from hindsight.jump import score as SC  # noqa: E402
from hindsight.reward.panel import preregister, verify_prereg  # noqa: E402

PRED = ROOT / "reports" / "jump_predictions.json"
PREREG = ROOT / "configs" / "prereg_jump.json"
OUT = ROOT / "reports" / "jump_1899.json"
WORLDS, SEED = 400, 0

HYPOTHESES = [
    "H1 (muon, CERN 1977). Muons circulating at p = 29.313 mc live sqrt(1 + kappa c^2 (p/mc)^2) times longer than "
    "at rest, with kappa c^2 taken from the 1886 drag. Passes if mu+ and mu- each lie within 2 combined standard "
    "deviations. Expected: pass.",
    "H2 (rest energy, Rainville et al. 2005). A nucleus that emits a gamma ray of energy E loses mass with "
    "Delta(m c^2)/E = kappa c^2. Passes within 2 combined standard deviations. Expected: pass.",
    "H3 (redshift, Pound and Rebka 1960). Gamma rays sent down 22.5 m shift in frequency by g h / c^2. Passes within "
    "2 combined standard deviations. Expected: pass.",
    "H4 (light bending, 1919 and Cassini 2003). Starlight grazing the Sun bends by 2 tan(k)^2 (1 - e^2) / sin(rho), "
    "and PPN gamma = 0. Expected: FAIL. The engine has the equivalence principle but nothing that curves space, so "
    "it should miss half the bending.",
    "H5 (Mercury). The engine leaves Mercury's 43 arcseconds per century unexplained: its only candidate, the "
    "cosmological deformation, rests on one experiment. Expected: FAIL.",
    "H6 (cosmological constant, Planck 2018). The cosmological constant lies below the engine's bound. Expected: "
    "pass, though the bound is far too loose to mean much.",
]

ANALYSIS = {
    "primary_kappa": "the 1886 drag with the dispersion term of Lorentz (1895), water indices of the Fraunhofer lines",
    "sensitivity": "kappa c^2 without the dispersion term and with n^2 = 1.78, as Michelson and Morley computed it; "
                   "reported alongside, not used for the verdicts",
    "dependence": "H1 and H2 use the same kappa estimate, so they stand or fall together",
    "known_in_advance": "The later measurements are famous and were known while the engine was written. "
                        "Registration fixes the predictions, the thresholds and the expected failures before the "
                        "scorer runs; it cannot make the test blind.",
    "pipeline_check": "the simulated worlds in the predictions file were run before registration and are a check "
                      "of the estimator and the rule, not a test",
}


def config() -> dict:
    return {
        "inputs": "configs/jump_inputs_1899.json", "inputs_sha256": E.file_sha256(E.INPUTS),
        "questions": "configs/jump_questions.json", "questions_sha256": E.file_sha256(E.QUESTIONS),
        "engine_sha256": E.engine_sha256(), "jump_sigma": E.JUMP_SIGMA, "consilience_z": E.CONSILIENCE_Z,
        "z_pass": SC.Z_PASS, "worlds": WORLDS, "seed": SEED,
    }


def predict() -> tuple[dict, str]:
    out = E.run(E.load_inputs(), E.load_questions(), worlds=WORLDS, seed=SEED)
    return out, json.dumps(out, indent=1, default=str)


def cmd_register(force: bool) -> None:
    if PREREG.exists() and not force:
        raise SystemExit(f"{PREREG.relative_to(ROOT)} exists; pass --force to register again (and say so)")
    out, text = predict()
    PRED.write_text(text)
    rec = preregister(PRED, config(), HYPOTHESES, PREREG, analysis=ANALYSIS)
    p = out["predictions"]
    print(f"registered {PREREG.relative_to(ROOT)} at {rec['created_utc']}")
    k = out["kappa"]
    print(f"  kappa c^2 = {k['kc2']:.4f} ± {k['sigma']:.4f}; jump: {out['decisions']['kappa']['jump']}")
    print(f"  muon {p['muon']['value']:.3f} ± {p['muon']['sigma']:.3f}; rest energy {p['rest_energy']['value']:.4f}; "
          f"redshift {p['redshift']['value']:.4g}; bending {p['deflection']['value_arcsec']:.4f} arcsec")


def _same(a, b, path="") -> list[str]:
    """Numbers equal to 1e-9 relative, everything else exactly; returns the paths that differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [path or "/"]
        return [d for k in a for d in _same(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [path]
        return [d for x, y, i in zip(a, b, range(len(a))) for d in _same(x, y, f"{path}/{i}")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b)) else [path]
    return [] if a == b else [path]


def cmd_score() -> None:
    rec = verify_prereg(PREREG, PRED, config())
    out, _ = predict()
    pred = json.loads(PRED.read_text())
    fresh = json.loads(json.dumps(out, default=str))
    diff = [d for key in ("kappa", "consilience_1887", "decisions", "predictions", "counterfactual")
            for d in _same(pred[key], fresh[key], key)]
    if diff:
        raise SystemExit(f"the engine no longer reproduces the registered predictions: {diff[:5]}")
    rows = SC.score(pred, SC.load_checks())
    kap = pred["kappa"]
    alt = dict(pred)
    k2, s2 = kap["without_dispersion"]["kc2"], kap["without_dispersion"]["sigma"]
    pm = E.load_questions()["questions"]["muon"]["p_over_mc"]
    g2 = (1 + k2 * pm ** 2) ** 0.5
    alt["predictions"] = {**pred["predictions"],
                          "muon": {**pred["predictions"]["muon"], "value": g2, "sigma": pm ** 2 * s2 / (2 * g2)},
                          "rest_energy": {**pred["predictions"]["rest_energy"], "value": k2, "sigma": s2}}
    sens = [r for r in SC.score(alt, SC.load_checks()) if r["id"] in ("muon+", "muon-", "rest_energy")]
    report = {
        "prereg": {"file": str(PREREG.relative_to(ROOT)), "created_utc": rec["created_utc"],
                   "record_sha256": rec["record_sha256"], "predictions_sha256": rec["panel_sha256"]},
        "results": rows,
        "sensitivity_without_dispersion": sens,
        "as_registered": all(r["as_registered"] for r in rows),
        "passed": [r["id"] for r in rows if r["pass"]],
        "failed": [r["id"] for r in rows if not r["pass"]],
    }
    OUT.write_text(json.dumps(report, indent=1))
    for r in rows:
        z = "" if r["z"] is None else f"z = {r['z']:+.2f}"
        print(f"  {r['id']:20s} {'pass' if r['pass'] else 'FAIL':4s} (expected {r['expected']}) {z}")
    print(f"every outcome as registered: {report['as_registered']}; wrote {OUT.relative_to(ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["register", "score", "predict"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step == "register":
        cmd_register(a.force)
    elif a.step == "score":
        cmd_score()
    else:
        print(predict()[1])


if __name__ == "__main__":
    main()
