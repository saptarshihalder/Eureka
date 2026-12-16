"""Tests for the jump engine: the algebra, the derived kinematics, gravity, the firewall and the rule."""
import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hindsight.jump import engine as E  # noqa: E402
from hindsight.jump import gravity as G  # noqa: E402
from hindsight.jump import kinematics as K  # noqa: E402
from hindsight.jump.algebra import (cochains, h2, jacobi_residual, kinematical_space, plane_space,  # noqa: E402
                                    solve_family)

S = kinematical_space()
F = solve_family(S)
P = dict(zip(F.labels, F.params))


def _alg(name):
    x, y, z = E.ALGEBRAS[name]
    return F.tensor({P["[H,P]->K"]: x, P["[H,K]->P"]: y, P["[P,K]->H"]: z})


def test_symmetries_alone_give_the_bacry_levy_leblond_family():
    assert len(cochains(S, 2, use_signs=False)) == 16      # rotations only
    assert len(cochains(S, 2)) == 5                         # with parity and time reversal
    assert sorted(F.labels) == sorted(["[P,P]->J", "[K,K]->J", "[H,P]->K", "[H,K]->P", "[P,K]->H"])
    a, b, k = P["[H,P]->K"], P["[H,K]->P"], P["[P,K]->H"]
    assert sp.simplify(F.solved[P["[P,P]->J"]] - a * k) == 0
    assert sp.simplify(F.solved[P["[K,K]->J"]] + b * k) == 0
    for name in E.ALGEBRAS:
        assert jacobi_residual(_alg(name)) == 0.0


def test_deformation_counts():
    want = {"static": 3, "Galilei": 2, "Carroll": 2, "Newton-Hooke, expanding": 1, "Poincare": 1,
            "Euclidean": 1, "de Sitter": 0, "anti-de Sitter": 0}
    for name, n in want.items():
        assert h2(S, _alg(name))["H2"] == n, name
    Pl = plane_space()
    FP = solve_family(Pl)
    (lam,) = FP.free
    assert [h2(Pl, FP.tensor({lam: x}))["H2"] for x in (0, 1, -1)] == [1, 0, 0]


def test_kinematics_come_out_of_the_algebra():
    d = K.derive(F)
    _, v, v1, v2 = d["symbols"]
    k = K.kappa
    assert sp.simplify(d["gamma"] - 1 / sp.sqrt(1 - k * v ** 2)) == 0
    assert sp.simplify(d["addition"] - (v1 + v2) / (1 + k * v1 * v2)) == 0
    c, N, lam, dN = d["drag"]["symbols"]
    lorentz_1895 = 1 - 1 / N ** 2 - lam / N * dN
    assert sp.simplify(d["drag"]["f"].subs(k, 1 / c ** 2) - lorentz_1895) == 0
    assert sp.simplify(d["mm_ratio"] - (1 - c ** 2 * k)) == 0


def test_thomas_half_and_exact_wigner_angle():
    assert abs(K.thomas_factor(S, F, 1.0) - 0.5) < 1e-6
    assert abs(K.thomas_factor(S, F, 0.3) - 0.5) < 1e-6
    C = np.array(K.flat_family_tensor(F, 1.0), dtype=float)
    for e1, e2 in ((0.3, 0.6), (1.1, 0.4)):
        th = K.wigner_angle(S, C, 1.0, math.tanh(e1), math.tanh(e2))
        assert abs(abs(th) - 2 * math.atan(math.tanh(e1 / 2) * math.tanh(e2 / 2))) < 1e-12


def test_rest_energy_has_coefficient_one():
    b = K.bargmann_shift(F)
    assert b["rest_energy_coefficient"] == 1
    assert sp.simplify(b["shift"] - sp.Symbol("mu") / K.kappa) == 0


def test_equivalence_needs_one_mass_ratio_for_all_bodies():
    fc = G.frame_changes()
    assert fc["uniform motion a = V t"]["symmetry"] == "always"
    for k in ("uniform acceleration a = A t^2/2", "any motion a(t)"):
        assert fc[k]["symmetry"] == "only if" and "m1/q1 = m2/q2" in fc[k]["condition"]


def test_precession_formula_matches_an_integrated_orbit():
    for alpha in (1e-5, -1e-5):
        exact = G.integrate_precession(alpha, ecc=0.2, orbits=12)
        assert abs(exact / G.precession_per_orbit(alpha, 1.0, 1.0, 0.2) - 1) < 2e-3


def test_light_numbers():
    z, _ = G.redshift(9.80, 22.5, 299944e3)
    assert abs(z - 2.451e-15) < 1e-18
    theta, _ = G.deflection_ep(20.47, 959.63, 0.01675)
    assert abs(theta - 0.873) < 1e-3


def test_inputs_are_dated_and_questions_hold_no_outcomes():
    inp = E.load_inputs()
    assert all(it["date"] <= inp["cutoff"] == 1899 for it in inp["items"].values())
    E.load_questions()
    root = Path(__file__).resolve().parents[1] / "hindsight" / "jump"
    for f in ("engine.py", "algebra.py", "kinematics.py", "gravity.py"):
        assert "jump_checks" not in (root / f).read_text()


def test_late_input_is_refused(tmp_path):
    import json
    d = json.loads(E.INPUTS.read_text())
    d["items"]["drag_1886"]["date"] = 1905
    p = tmp_path / "late.json"
    p.write_text(json.dumps(d))
    try:
        E.load_inputs(p)
    except ValueError:
        return
    raise AssertionError("an input dated 1905 was accepted")


def test_rule_jumps_only_when_the_data_ask():
    items = E.load_inputs()["items"]
    d = K.derive(F)
    cf = E.counterfactual(items, d, 29.313, worlds=100, seed=1)
    rates = {r["kc2_true"]: r["jump_rate"] for r in cf["worlds"]}
    assert rates[0.0] == 0.0
    assert all(rates[k] >= 0.85 for k in (0.5, 1.0, 2.0))
    assert cf["unequal_masses"]["promote"] is False


def test_engine_finds_the_two_jump_directions_at_galilei():
    sv = E.survey(S, F)
    assert {d["bracket"]: d["dimension"] for d in sv["directions_from_galilei"]} == {
        "[H,P]->K": "1/time^2", "[P,K]->H": "1/speed^2"}
    assert sv["basis_changes_at_galilei"] == ["[H,K]->P"]
