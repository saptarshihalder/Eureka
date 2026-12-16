"""What a deformed kinematical algebra says about clocks, rods and light.

Spacetime is the space of translations (H, P) and the boosts act on it through the adjoint action.
With [H, P] = 0 the translations form an abelian ideal, so a boost acts on coordinates (t, x) by the
matrix exp(s ad_K) read off the structure constants. Everything observable below (time dilation,
velocity addition, the drag of light by moving water, the Michelson-Morley fringe shift, the Thomas
rotation, the rest energy) is derived from that matrix with sympy, not typed in.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sl
import sympy as sp

from .algebra import Family, Space

kappa = sp.Symbol("kappa", positive=True)


def _zero(x) -> bool:
    if isinstance(x, sp.Basic):
        return bool(sp.simplify(x) == 0)
    return float(x) == 0.0


def boost_generator(space: Space, C, axis: int = 0) -> sp.Matrix:
    """Matrix of ad_{K_axis} on the translations (H, P1, P2, P3): column j holds [K, X_j]."""
    T = [space.idx(x) for x in ("H", "P1", "P2", "P3")]
    K = space.idx(f"K{axis + 1}")
    for a in T:
        for b in T:
            assert all(_zero(C[a, b, c]) for c in range(space.n)), "translations do not commute"
    M = sp.zeros(4, 4)
    for j, x in enumerate(T):
        for i, y in enumerate(T):
            M[i, j] = sp.sympify(C[K, x, y])
        assert all(_zero(C[K, x, c]) for c in range(space.n) if c not in T), "boost leaves spacetime"
    return M


def flat_family_tensor(F: Family, kap=kappa, beta=1):
    """The deformed algebra with no cosmological term: [H,P]=0, [H,K]=beta P, [P,K]=kappa H."""
    a, b, k = _free(F)
    return F.tensor({a: 0, b: beta, k: kap})


def _free(F: Family):
    by = dict(zip(F.labels, F.params))
    return by["[H,P]->K"], by["[H,K]->P"], by["[P,K]->H"]


def derive(F: Family) -> dict:
    """Time dilation, velocity addition, Fresnel drag and the Michelson-Morley shift for any kappa."""
    C = flat_family_tensor(F)
    M = boost_generator(F.space, C, 0)
    s = sp.Symbol("s", real=True)
    block = M[:2, :2]
    L = (s * block).exp().applyfunc(lambda e: sp.simplify(e.rewrite(sp.cosh)))
    v_of_s = sp.simplify(-L[1, 0] / L[1, 1])                 # the moving origin x' = 0 has x = v t
    dt_dtau = sp.simplify(1 / (L[0, 0] + L[0, 1] * v_of_s))  # clock at x' = 0: tau = t'
    v, v1, v2 = sp.symbols("v v1 v2", positive=True)
    s_of_v = sp.atanh(sp.sqrt(kappa) * v) / sp.sqrt(kappa)
    assert sp.simplify(v_of_s.subs(s, s_of_v) - v) == 0
    gamma = sp.simplify(dt_dtau.subs(s, s_of_v))
    s1, s2 = sp.symbols("s1 s2", real=True)
    # two boosts along one line compose into one boost whose parameters add ...
    assert sp.simplify(L.subs(s, s1) * L.subs(s, s2) - L.subs(s, s1 + s2)) == sp.zeros(2, 2)
    # ... so the velocity of the composite is v(s1 + s2), written in terms of v1 = v(s1), v2 = v(s2)
    added = v_of_s.subs(s, s1 + s2).replace(sp.tanh, lambda a: sp.expand_trig(sp.tanh(sp.expand(a))))
    added = sp.simplify(added.subs({s1: s_of_v.subs(v, v1), s2: s_of_v.subs(v, v2)}))
    drag = fresnel_drag(added, v1, v2)
    mm = michelson_morley(gamma, v)
    return {"boost_matrix": L, "velocity": v_of_s, "gamma": gamma, "addition": added, "drag": drag,
            "mm_ratio": mm, "symbols": (s, v, v1, v2)}


def fresnel_drag(addition, v1, v2) -> dict:
    """Light in water moving at v: the lab speed to first order in v.

    In the water's frame light moves at c/n(w'), where w' = w (1 - n v / c) is the Doppler-shifted
    frequency the moving water sees. Adding v with the algebra's law gives the drag coefficient f in
    u = c/n + f v, with the dispersion term of Lorentz (1895).
    """
    c, w, vel = sp.symbols("c omega v", positive=True)
    n = sp.Function("n")
    u_medium = c / n(w * (1 - n(w) * vel / c))
    u_lab = addition.subs({v1: u_medium, v2: vel})
    f = sp.simplify(sp.diff(u_lab, vel).subs(vel, 0))
    lam, N, dN = sp.symbols("lambda n dn_dlambda")
    # omega dn/domega = -lambda dn/dlambda
    f_lam = sp.simplify(f.subs(sp.Derivative(n(w), w), -lam * dN / w).subs(n(w), N))
    return {"f": f_lam, "symbols": (c, N, lam, dN)}


def michelson_morley(gamma, v) -> sp.Expr:
    """Arm-time difference of a Michelson interferometer moving at v through the frame where light is
    isotropic, divided by its Galilean value (L/c)(v/c)^2. Arms equal in their own frame; the arm along
    the motion is shortened by the algebra's own transformation, the other is not."""
    c, Lr = sp.symbols("c L", positive=True)
    t_par = (Lr / gamma) / (c - v) + (Lr / gamma) / (c + v)
    t_perp = 2 * Lr / sp.sqrt(c ** 2 - v ** 2)
    lead = sp.series(t_par - t_perp, v, 0, 3).removeO()
    return sp.simplify(lead / (Lr / c * v ** 2 / c ** 2))


def boost_from_algebra(space: Space, C_num, direction, rapidity: float) -> np.ndarray:
    """exp(rapidity * n.ad_K) on (t, x, y, z): the algebra's own boost along the unit vector n."""
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    M = sum(n[i] * np.array(boost_generator(space, C_num, i), dtype=float) for i in range(3))
    return sl.expm(rapidity * M)


def wigner_angle(space: Space, C_num, kap: float, v1: float, v2: float) -> float:
    """Rotation left over after a boost along x followed by one along y. The composite is split into
    the algebra's boost along the composite velocity and a rotation; the rotation's angle is returned."""
    def rap(u):
        return np.arctanh(np.sqrt(kap) * u) / np.sqrt(kap)
    L = boost_from_algebra(space, C_num, [0, 1, 0], rap(v2)) @ boost_from_algebra(space, C_num, [1, 0, 0], rap(v1))
    w = -np.linalg.solve(L[1:, 1:], L[1:, 0])        # velocity of the composite frame's origin
    R = L @ np.linalg.inv(boost_from_algebra(space, C_num, w, rap(np.linalg.norm(w))))
    assert np.allclose(R[0, 1:], 0, atol=1e-12) and np.allclose(R[1:, 0], 0, atol=1e-12) and abs(R[0, 0] - 1) < 1e-12
    return float(np.arctan2(R[2, 1], R[1, 1]))


def thomas_factor(space: Space, F: Family, kap: float = 1.0, v: float = 1e-4) -> float:
    """Small-velocity Wigner angle over kappa v1 v2: the factor Thomas found in 1926."""
    C = np.array(flat_family_tensor(F, kap), dtype=float)
    vv = v / np.sqrt(kap)
    return abs(wigner_angle(space, C, kap, vv, vv)) / (kap * vv * vv)


# ------------------------------------------------------------------------------ rest energy
def bargmann_shift(F: Family) -> dict:
    """Add a central element M to the deformed algebra, [P_i, K_j] = delta_ij (kappa H + mu M), and find
    the change of basis that removes it. With mu = 1, the Galilean normalisation in which M is the
    inertial mass (the boost integral K = M x - t P of Newtonian mechanics), the energy that belongs to
    the Poincare subalgebra is H' = H + M / kappa: a body at rest carries M c*^2, with c*^2 = 1/kappa."""
    sp_ = F.space
    names = sp_.names + ["M"]
    n = len(names)
    C0 = flat_family_tensor(F)
    mu, c = sp.symbols("mu c")
    C = np.zeros((n, n, n), dtype=object)
    C[...] = sp.Integer(0)
    C[:n - 1, :n - 1, :n - 1] = C0
    for i in range(3):
        p, k = sp_.idx(f"P{i + 1}"), sp_.idx(f"K{i + 1}")
        C[p, k, n - 1], C[k, p, n - 1] = mu, -mu
    from .algebra import jacobi
    assert all(sp.simplify(e) == 0 for e in jacobi(C)), "central extension breaks Jacobi"
    # new basis: H' = H + c M; express brackets in (H', P, K, J, M): e_H = H' - c M
    Hn = sp_.idx("H")
    conds = []
    for a in range(n - 1):
        for b in range(n - 1):
            coeff_H, coeff_M = C[a, b, Hn], C[a, b, n - 1]
            conds.append(sp.expand(coeff_M - c * coeff_H))  # M-component after substituting H = H' - cM
    sol = sp.solve([e for e in conds if e != 0], c, dict=True)
    assert len(sol) == 1
    shift = sp.simplify(sol[0][c])
    return {"shift": shift, "rest_energy_coefficient": sp.simplify(shift.subs(mu, 1) * kappa)}
