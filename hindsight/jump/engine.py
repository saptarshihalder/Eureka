"""The jump engine's pipeline: dated 1899 inputs in, decisions and predictions out.

Two rules do the jumping, and both are written down before anything is scored:

  Deformation rule. Take the symmetry algebra of the best-tested theory (Galilei, from Newton's
  Corollary V). List the directions in which it can be deformed (the invariant H^2). For each, read
  off the dimension of the new constant, derive its first observable effect, and estimate it from
  1899 data. Jump along a direction only if the constant differs from zero by more than
  JUMP_SIGMA standard deviations in one experiment and a second, independent experiment agrees with
  the fitted value within CONSILIENCE_Z. Otherwise keep the old algebra and report a bound.

  Enlargement rule. Search the frame changes under which the laws keep their form. If a larger group
  works only on a condition between measured constants, and no experiment has seen the condition
  fail, promote the larger group from mechanics to all of physics, light and clocks included.

The engine reads configs/jump_inputs_1899.json and configs/jump_questions.json and nothing else.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

from . import gravity as G
from . import kinematics as K
from .algebra import (dimension, directions, h2, jacobi_residual, kinematical_space, plane_space,
                      read_dimension, solve_family)

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "configs" / "jump_inputs_1899.json"
QUESTIONS = ROOT / "configs" / "jump_questions.json"

JUMP_SIGMA = 5.0
CONSILIENCE_Z = 2.0
OUTCOME_WORDS = ("measured", "observed", "result", "outcome", "lifetime_us", "tau")

ALGEBRAS = {  # ([H,P]->K, [H,K]->P, [P,K]->H)
    "static": (0, 0, 0), "Galilei": (0, 1, 0), "Carroll": (0, 0, 1), "para-Galilei": (1, 0, 0),
    "Newton-Hooke, expanding": (1, 1, 0), "Newton-Hooke, oscillating": (-1, 1, 0), "Poincare": (0, 1, 1),
    "Euclidean": (0, 1, -1), "para-Poincare": (1, 0, 1), "de Sitter": (1, 1, 1), "anti-de Sitter": (-1, 1, 1),
}


# ------------------------------------------------------------------------------ inputs
def load_inputs(path: str | Path = INPUTS) -> dict:
    d = json.loads(Path(path).read_text())
    late = {k: v["date"] for k, v in d["items"].items() if v["date"] > d["cutoff"]}
    if late:
        raise ValueError(f"inputs dated after {d['cutoff']}: {late}")
    return d


def load_questions(path: str | Path = QUESTIONS) -> dict:
    d = json.loads(Path(path).read_text())
    for name, q in d["questions"].items():
        bad = [k for k in q if any(w in k.lower() for w in OUTCOME_WORDS)]
        if bad:
            raise ValueError(f"question {name} carries outcome-like fields {bad}")
    return d


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def engine_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "hindsight" / "jump").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------ the algebra
def survey(S, F) -> dict:
    a, b, k = (dict(zip(F.labels, F.params))[x] for x in ("[H,P]->K", "[H,K]->P", "[P,K]->H"))
    rows = []
    for name, (x, y, z) in ALGEBRAS.items():
        C = F.tensor({a: x, b: y, k: z})
        assert jacobi_residual(C) == 0.0
        rows.append({"algebra": name, "[H,P]->K": x, "[H,K]->P": y, "[P,K]->H": z,
                     "H2": h2(S, C)["H2"], "H2_rotations_only": h2(S, C, use_signs=False)["H2"]})
    lab = {str(p): l for p, l in zip(F.params, F.labels)}
    solved = {lab[str(p)]: str(e.subs({q: sp.Symbol(lab[str(q)]) for q in F.params})) for p, e in F.solved.items()}
    dims = {l: read_dimension(dimension(S, phi)) for l, phi in zip(F.labels, F.phis)}
    # the deformation directions at Galilei: free parameters whose tangent is not a change of basis
    gal = dict(zip((a, b, k), ALGEBRAS["Galilei"]))
    reading = {"1/speed^2": "an invariant speed, c* = kappa^(-1/2)",
               "1/time^2": "a universal time scale, tau = alpha^(-1/2)"}
    found = directions(F, gal)
    jumps = [{"bracket": x["label"], "dimension": dims[x["label"]], "reading": reading.get(dims[x["label"]], "")}
             for x in found if x["deforms"]]
    trivial = [x["label"] for x in found if not x["deforms"]]
    P = plane_space()
    FP = solve_family(P)
    (lam,) = FP.free
    plane = [{"geometry": g, "[P,P]->J": x, "H2": h2(P, FP.tensor({lam: x}))["H2"]}
             for g, x in (("Euclidean plane", 0), ("sphere", 1), ("hyperbolic plane", -1))]
    return {
        "brackets": F.labels, "free": [lab[str(p)] for p in F.free], "solved": solved, "dimensions": dims,
        "groebner": [str(g.subs({q: sp.Symbol(lab[str(q)]) for q in F.params})) for g in F.groebner],
        "algebras": rows, "directions_from_galilei": jumps, "basis_changes_at_galilei": trivial,
        "plane": {"brackets": FP.labels, "dimension": read_dimension(dimension(P, FP.phis[0])), "geometries": plane},
    }


# ------------------------------------------------------------------------------ kappa from the 1886 drag
def cauchy_fit(items: dict) -> tuple[float, float]:
    idx, wl = items["water_dispersion"]["refractive_index"], items["line_wavelengths"]["wavelength_nm"]
    lines = sorted(idx)
    x = np.array([1 / wl[l] ** 2 for l in lines])
    y = np.array([idx[l] for l in lines])
    B, A = np.polyfit(x, y, 1)
    return float(A), float(B)


def drag_inverter(items: dict, derived: dict):
    """Solve the derived drag law for kappa c^2: returns kc2(f_obs, n, lambda, dn/dlambda) and d kc2 / d f."""
    f_sym = derived["drag"]["f"]
    c, N, lam, dN = derived["drag"]["symbols"]
    kc2, f_obs = sp.Symbol("kc2"), sp.Symbol("f_obs")
    sol = sp.solve(sp.Eq(f_sym.subs(K.kappa, kc2 / c ** 2), f_obs), kc2)
    assert len(sol) == 1
    return sp.lambdify((f_obs, N, lam, dN), sol[0]), sp.lambdify((N,), sp.diff(sol[0], f_obs))


def water_at(items: dict, lam0: float) -> tuple[float, float]:
    A, B = cauchy_fit(items)
    return A + B / lam0 ** 2, -2 * B / lam0 ** 3


def estimate_kappa(items: dict, derived: dict) -> dict:
    """kappa c^2 from the 1886 drag coefficient, by solving the derived drag law for kappa."""
    kc2_of, slope_of = drag_inverter(items, derived)
    dr = items["drag_1886"]
    lam0 = dr["wavelength_nm"]
    n0, dn0 = water_at(items, lam0)
    A, B = cauchy_fit(items)
    with_disp = float(kc2_of(dr["value"], n0, lam0, dn0))
    sigma = abs(float(slope_of(n0))) * dr["sigma"]
    n2_auth = dr["n_squared_used_by_authors"]
    without = float(kc2_of(dr["value"], math.sqrt(n2_auth), lam0, 0.0))
    return {"kc2": with_disp, "sigma": sigma, "z_vs_galilei": with_disp / sigma,
            "n_at_570nm": n0, "dispersion_term": -(lam0 / n0) * dn0, "cauchy": {"A": A, "B_nm2": B},
            "without_dispersion": {"kc2": without, "sigma": abs(float(slope_of(math.sqrt(n2_auth)))) * dr["sigma"],
                                   "n2": n2_auth},
            "law": f"f = {derived['drag']['f']}"}


def consilience_1887(items: dict, derived: dict, kc2: float, sigma: float) -> dict:
    nul = items["null_1887"]
    ratio = derived["mm_ratio"]                        # 1 - kappa c^2
    c = sp.Symbol("c", positive=True)
    pred = float(ratio.subs(K.kappa, kc2 / c ** 2))
    psig = sigma                                       # d(1 - kc2)/d kc2 = -1
    obs, osig = 0.0, nul["bound_probable"]
    z = (obs - pred) / math.hypot(psig, osig)
    z_ether = (obs - 1.0) / osig                       # Galilean kinematics, ether at rest: the full shift
    return {"predicted_shift_over_expected": pred, "sigma": psig, "observed": obs, "observed_sigma": osig,
            "z": z, "agrees": abs(z) <= CONSILIENCE_Z, "z_galilean_ether": z_ether,
            "predicted_fringes": pred * nul["expected_fringe"]}


def decide(z_param: float, consilient: bool) -> dict:
    jump = abs(z_param) > JUMP_SIGMA and consilient
    return {"jump": bool(jump), "z": z_param, "second_experiment_agrees": bool(consilient)}


# ------------------------------------------------------------------------------ everything
def run(inputs: dict, questions: dict, worlds: int = 400, seed: int = 0) -> dict:
    items = inputs["items"]
    qs = questions["questions"]
    S = kinematical_space()
    F = solve_family(S)
    out = {"survey": survey(S, F)}

    d = K.derive(F)
    kap = estimate_kappa(items, d)
    con = consilience_1887(items, d, kap["kc2"], kap["sigma"])
    dk = decide(kap["z_vs_galilei"], con["agrees"])
    c_km = items["light_speed_1879"]["value_km_s"]
    cstar = c_km / math.sqrt(kap["kc2"])
    cstar_sig = cstar * 0.5 * kap["sigma"] / kap["kc2"]

    alpha_max = G.alpha_from_precession(items["mercury_1882"]["anomaly_arcsec_per_century"],
                                        items["mercury_orbit"]["period_days"], items["mercury_orbit"]["eccentricity"])
    c_m = c_km * 1e3
    da = {"jump": False, "z": None, "second_experiment_agrees": False,
          "why": "only Mercury's orbit bears on alpha; with no second experiment the rule keeps alpha = 0 "
                 "and reports a bound"}

    thomas = K.thomas_factor(S, F, 1.0)
    barg = K.bargmann_shift(F)
    frames = G.frame_changes()
    eot = items["eotvos_1890"]["bound"]
    promote = all(v["symmetry"] == "always" or "m1/q1 = m2/q2" in (v["condition"] or "") for v in frames.values())
    dep = {"promote": bool(promote and eot < 1e-6),
           "why": f"every frame change is a symmetry if m/q is universal, and Eotvos saw no difference to {eot:g}"}

    out["derived"] = {
        "boost": str(d["boost_matrix"].tolist()), "velocity_of_boost": str(d["velocity"]),
        "time_dilation": str(d["gamma"]), "velocity_addition": str(d["addition"]), "drag_law": kap["law"],
        "michelson_morley_ratio": str(d["mm_ratio"]), "thomas_factor": thomas,
        "rest_energy_shift": f"H' = H + ({barg['shift']}) M",
        "rest_energy_coefficient": int(barg["rest_energy_coefficient"]),
        "frame_changes": frames,
    }
    out["kappa"] = kap
    out["consilience_1887"] = con
    out["invariant_speed_km_s"] = {"value": cstar, "sigma": cstar_sig, "light_speed_1879": c_km}
    out["alpha"] = {"bound_s-2": alpha_max, "time_scale_years": 1 / math.sqrt(alpha_max) / 3.15576e7,
                    "lambda_bound_m-2": 3 * alpha_max / c_m ** 2}
    why_k = ("the 1886 drag needs kappa > 0 and the 1887 null result agrees with the same value" if dk["jump"] else
             "kappa is not far enough from zero, or the 1887 null result disagrees with it")
    out["decisions"] = {"kappa": {**dk, "why": why_k},
                        "alpha": da, "equivalence_principle": dep}

    # ---------------------------------------------------------------- predictions
    kc2, ks = kap["kc2"], kap["sigma"]
    pm = qs["muon"]["p_over_mc"]
    gam = math.sqrt(1 + kc2 * pm ** 2)
    gam_sig = pm ** 2 * ks / (2 * gam)
    gsurf, gsig = items["gravity_surface"]["value_m_s2"], items["gravity_surface"]["sigma"]
    h = qs["redshift"]["height_m"]
    z_rs, rs_formula = G.redshift(gsurf, h, c_m)
    z_rs_sig = z_rs * math.hypot(gsig / gsurf, 2 * items["light_speed_1879"]["limit_km_s"] / c_km)
    defl, _ = G.deflection_ep(items["aberration_1896"]["value_arcsec"], items["sun_radius_1891"]["value_arcsec"],
                                         items["earth_orbit"]["eccentricity"])
    preds = {
        "muon": {"value": gam, "sigma": gam_sig, "formula": "sqrt(1 + kappa c^2 (p/mc)^2)", "galilei": 1.0},
        "rest_energy": {"value": kc2, "sigma": ks, "formula": "Delta(m c^2)/E = kappa c^2 (rest energy M/kappa)",
                        "electromagnetic_mass": 4 / 3,
                        "note": "the electromagnetic theories of the electron (1902-1905) gave 4/3"},
        "redshift": {"value": z_rs, "sigma": z_rs_sig, "formula": rs_formula},
        "deflection": {"value_arcsec": defl, "sigma": 0.0, "formula": "2 tan(k)^2 (1 - e^2) / sin(rho)",
                       "ppn_gamma": 0.0, "note": "light falls like a body; nothing in the engine bends space"},
        "mercury": {"explained": False, "alpha_needed_s-2": alpha_max, "lambda_needed_m-2": 3 * alpha_max / c_m ** 2,
                    "note": "the rule does not jump along alpha on one experiment, so the 43 arcseconds "
                            "stay unexplained"},
        "lambda": {"alpha_bound_s-2": alpha_max, "lambda_bound_m-2": 3 * alpha_max / c_m ** 2,
                   "note": "a direction that exists, with a size 1899 data cannot fix"},
    }
    if not dk["jump"]:
        preds["muon"] = {"value": 1.0, "sigma": 0.0, "formula": "Galilei: no dilation", "galilei": 1.0}
    if not dep["promote"]:
        for q in ("redshift", "deflection"):
            preds[q] = {"value": None, "note": "no equivalence principle, no prediction"}
    out["predictions"] = preds
    out["counterfactual"] = counterfactual(items, d, pm, worlds, seed)
    return out


# ------------------------------------------------------------------------------ simulated worlds
def counterfactual(items: dict, derived: dict, pm: float, worlds: int, seed: int) -> dict:
    """Run the same estimator and rule in worlds with other invariant speeds (and one where m/q varies)."""
    rng = np.random.default_rng(seed)
    dr, nul = items["drag_1886"], items["null_1887"]
    kc2_of, slope_of = drag_inverter(items, derived)
    lam0 = dr["wavelength_nm"]
    n0, dn0 = water_at(items, lam0)
    disp = -(lam0 / n0) * dn0
    ks = abs(float(slope_of(n0))) * dr["sigma"]
    rows = []
    for k_true in (0.0, 0.5, 1.0, 2.0):
        jumps, cover, cover_j, est = 0, 0, 0, []
        g_true = math.sqrt(1 + k_true * pm ** 2)
        for _ in range(worlds):
            f_obs = 1 - k_true / n0 ** 2 + disp + rng.normal(0, dr["sigma"])
            r_obs = (1 - k_true) + rng.normal(0, nul["bound_probable"])
            kc2 = float(kc2_of(f_obs, n0, lam0, dn0))
            z_con = (r_obs - (1 - kc2)) / math.hypot(ks, nul["bound_probable"])
            dec = decide(kc2 / ks, abs(z_con) <= CONSILIENCE_Z)
            est.append(kc2)
            if dec["jump"]:
                jumps += 1
                g = math.sqrt(1 + kc2 * pm ** 2)
                hit = abs(g - g_true) <= 2 * pm ** 2 * ks / (2 * g)
                cover += hit
                cover_j += hit
            else:
                cover += g_true == 1.0
        rows.append({"kc2_true": k_true, "worlds": worlds, "jump_rate": jumps / worlds,
                     "kc2_mean": float(np.mean(est)), "muon_2sigma_coverage": cover / worlds,
                     "muon_2sigma_coverage_when_jumped": cover_j / jumps if jumps else None,
                     "muon_true": g_true})
    # a world where inertial and gravitational mass differ by 1e-3 between materials
    eot_sigma = items["eotvos_1890"]["bound"] / 2
    seen = 1e-3 + rng.normal(0, eot_sigma)
    ep_world = {"mass_ratio_difference": 1e-3, "measured": seen, "violation_seen": abs(seen) > 3 * eot_sigma,
                "promote": not (abs(seen) > 3 * eot_sigma)}
    return {"worlds": rows, "unequal_masses": ep_world}
