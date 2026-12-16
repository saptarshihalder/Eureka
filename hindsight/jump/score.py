"""Score registered predictions against measurements made after 1899.

This is the only module that opens configs/jump_checks.json. A prediction passes when the measured
value lies within Z_PASS combined standard deviations of it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "configs" / "jump_checks.json"
Z_PASS = 2.0
C_M_S = 299792458.0
MPC_M = 3.0856775814913673e22


def _z(meas: float, sm: float, pred: float, sp: float) -> float:
    return (meas - pred) / math.hypot(sm, sp)


def score(pred: dict, checks: dict) -> list[dict]:
    P, C = pred["predictions"], checks["checks"]
    rows = []

    mu = C["muon"]
    rest, rs = mu["rest_tau_us"]
    for sign, key in (("+", "tau_plus_us"), ("-", "tau_minus_us")):
        t, ts = mu[key]
        ratio = t / rest
        rsig = ratio * math.hypot(ts / t, rs / rest)
        z = _z(ratio, rsig, P["muon"]["value"], P["muon"]["sigma"])
        rows.append({"id": f"muon{sign}",
                     "what": f"lifetime of circulating mu{sign} over its rest lifetime (CERN 1977)",
                     "predicted": P["muon"]["value"], "sigma_pred": P["muon"]["sigma"], "measured": ratio,
                     "sigma_meas": rsig, "z": z, "pass": abs(z) <= Z_PASS, "expected": "pass",
                     "galilei": P["muon"]["galilei"]})

    om, oms = C["rest_energy"]["one_minus_ratio"]
    z = _z(1 - om, oms, P["rest_energy"]["value"], P["rest_energy"]["sigma"])
    rows.append({"id": "rest_energy",
                 "what": "loss of mass times c^2 over the gamma-ray energy (Rainville et al. 2005)",
                 "predicted": P["rest_energy"]["value"], "sigma_pred": P["rest_energy"]["sigma"], "measured": 1 - om,
                 "sigma_meas": oms, "z": z, "pass": abs(z) <= Z_PASS, "expected": "pass",
                 "electromagnetic_mass": P["rest_energy"]["electromagnetic_mass"]})

    s, ss = C["redshift"]["shift"]
    z = _z(s, ss, P["redshift"]["value"], P["redshift"]["sigma"])
    rows.append({"id": "redshift", "what": "frequency shift of gamma rays over 22.5 m (Pound and Rebka 1960)",
                 "predicted": P["redshift"]["value"], "sigma_pred": P["redshift"]["sigma"], "measured": s,
                 "sigma_meas": ss, "z": z, "pass": abs(z) <= Z_PASS, "expected": "pass"})

    d = P["deflection"]["value_arcsec"]
    for site in ("sobral", "principe"):
        m, ms = C["deflection"][f"{site}_arcsec"]
        z = _z(m, ms, d, 0.0)
        rows.append({"id": f"deflection_{site}",
                     "what": f"starlight bent at the Sun's limb, arcseconds ({site.title()}, 1919)",
                     "predicted": d, "sigma_pred": 0.0, "measured": m, "sigma_meas": ms, "z": z,
                     "pass": abs(z) <= Z_PASS, "expected": "fail"})
    g, gs = C["ppn_gamma"]["gamma_minus_one"]
    z = _z(1 + g, gs, P["deflection"]["ppn_gamma"], 0.0)
    rows.append({"id": "deflection_cassini",
                 "what": "PPN gamma, the space-curvature part of light bending (Cassini 2003)",
                 "predicted": P["deflection"]["ppn_gamma"], "sigma_pred": 0.0, "measured": 1 + g, "sigma_meas": gs,
                 "z": z, "pass": abs(z) <= Z_PASS, "expected": "fail"})

    rows.append({"id": "mercury", "what": "Mercury's extra 43 arcseconds per century",
                 "predicted": "unexplained", "measured": C["mercury"]["explained_by"], "z": None,
                 "pass": bool(P["mercury"]["explained"]), "expected": "fail"})

    ol, ols = C["lambda"]["omega_lambda"]
    h0, h0s = C["lambda"]["H0_km_s_Mpc"]
    H0 = h0 * 1e3 / MPC_M
    lam = 3 * ol * H0 ** 2 / C_M_S ** 2
    lam_s = lam * math.hypot(ols / ol, 2 * h0s / h0)
    bound = P["lambda"]["lambda_bound_m-2"]
    rows.append({"id": "lambda", "what": "cosmological constant, per square metre (Planck 2018)",
                 "predicted": f"below {bound:.3g}", "measured": lam, "sigma_meas": lam_s, "z": None,
                 "pass": lam + 2 * lam_s <= bound, "expected": "pass",
                 "orders_of_magnitude_below_bound": math.log10(bound / lam)})

    for r in rows:
        r["as_registered"] = (r["pass"] and r["expected"] == "pass") or (not r["pass"] and r["expected"] == "fail")
    return rows


def load_checks(path: str | Path = CHECKS) -> dict:
    return json.loads(Path(path).read_text())
