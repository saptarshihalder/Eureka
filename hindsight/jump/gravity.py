"""Gravity: enlarging the symmetry group of Newton's equations, and what follows if light shares it.

The search: for which time-dependent changes of frame x -> x - a(t) do the equations
m_k x_k'' = q_k g(x_k, t) + F_k(x_1 - x_2) keep their form, with some new field g' in place of g?
m is the inertial mass and q the gravitational one. The answer, found with sympy below, is: for
uniform motions always (Newton's Corollary V), and for every a(t) exactly when m/q is the same for
all bodies. That condition is what Eotvos measured. Promoting the enlarged symmetry from mechanics to
all of physics (light, clocks) is the equivalence principle; its consequences for light are computed
here too, including the one that comes out wrong by a factor of two.
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

ARCSEC = math.pi / (180 * 3600)


def frame_changes() -> dict:
    """Which families of frame change are symmetries of two gravitating bodies, and on what condition."""
    t, A, V = sp.symbols("t A V", real=True)
    m1, m2, q1, q2 = sp.symbols("m1 m2 q1 q2", positive=True)
    y1, y2 = sp.Function("y1")(t), sp.Function("y2")(t)
    g, F = sp.Function("g"), sp.Function("F")
    out = {}
    a_func = sp.Function("a")(t)
    for name, a in (("uniform motion a = V t", V * t), ("uniform acceleration a = A t^2/2", A * t ** 2 / 2),
                    ("any motion a(t)", a_func)):
        # x_k = y_k + a: m_k (y_k'' + a'') = q_k g(y_k + a, t) + F_k(y_1 - y_2).
        # Form invariance needs m_k y_k'' = q_k g'(y_k, t) + F_k with one g' for both bodies:
        # g'_k(y, t) = g(y + a, t) - (m_k / q_k) a''.
        yy = sp.Symbol("y")
        g1 = g(yy + a, t) - (m1 / q1) * sp.diff(a, t, 2)
        g2 = g(yy + a, t) - (m2 / q2) * sp.diff(a, t, 2)
        diff = sp.simplify(g1 - g2)
        if diff == 0:
            out[name] = {"symmetry": "always", "condition": None}
        else:
            cond = sp.solve(sp.simplify(diff / sp.diff(a, t, 2)), m1)
            out[name] = {"symmetry": "only if", "condition": f"m1/q1 = m2/q2 (m1 = {cond[0]})"}
    return out


def redshift(g: float, h: float, c: float) -> tuple[float, str]:
    """Frequency shift of light crossing height h, by the equivalence principle plus the Doppler effect.

    In a box accelerating at g, light needs h/c to cross it, during which the receiver gains speed g h/c;
    the first-order Doppler shift is that speed over c."""
    G, H, Cc = sp.symbols("g h c", positive=True)
    shift = sp.simplify((G * H / Cc) / Cc)
    return float(shift.subs({G: g, H: h, Cc: c})), str(shift)


def deflection_ep(aberration_arcsec: float, semidiameter_arcsec: float, ecc_earth: float) -> tuple[float, str]:
    """Bending of light grazing the Sun if light falls like any body (Soldner 1801, Einstein 1911).

    Straight-line impulse: theta = 2 G M / (b c^2). With the Sun's G M from the Earth's orbit,
    G M = (k c)^2 (1 - e^2) a, where k is the constant of aberration (the Earth's mean orbital speed
    over c), and b = a sin(rho) for the Sun's angular radius rho, the result needs no distances at all:
    theta = 2 tan(k)^2 (1 - e^2) / sin(rho)."""
    x, b, c, GM = sp.symbols("x b c GM", positive=True)
    impulse = sp.integrate(GM * b / (b ** 2 + x ** 2) ** sp.Rational(3, 2), (x, -sp.oo, sp.oo)) / c ** 2
    assert sp.simplify(impulse - 2 * GM / (b * c ** 2)) == 0
    k = aberration_arcsec * ARCSEC
    rho = semidiameter_arcsec * ARCSEC
    theta = 2 * math.tan(k) ** 2 * (1 - ecc_earth ** 2) / math.sin(rho)
    return theta / ARCSEC, str(impulse)


def precession_per_orbit(alpha: float, gm: float, a: float, ecc: float) -> float:
    """Perihelion advance per orbit from the cosmological deformation, a radial force alpha r.

    First-order perturbation theory gives 3 pi alpha a^3 sqrt(1 - e^2) / (G M); tests check it against
    a direct integration of the orbit."""
    return 3 * math.pi * alpha * a ** 3 * math.sqrt(1 - ecc ** 2) / gm


def alpha_from_precession(arcsec_per_century: float, period_days: float, ecc: float) -> float:
    """The alpha that would by itself produce a given perihelion advance (Kepler: G M / a^3 = (2 pi/P)^2)."""
    P = period_days * 86400.0
    per_orbit = arcsec_per_century * ARCSEC * period_days / 36525.0
    return per_orbit * (2 * math.pi / P) ** 2 / (3 * math.pi * math.sqrt(1 - ecc ** 2))


def integrate_precession(alpha: float, gm: float = 1.0, a: float = 1.0, ecc: float = 0.2, orbits: int = 20) -> float:
    """Measure the perihelion advance per orbit by integrating the orbit (for the tests)."""
    from scipy.integrate import solve_ivp

    r0 = a * (1 - ecc)
    v0 = math.sqrt(gm * (1 + ecc) / (a * (1 - ecc)))

    def rhs(_, s):
        x, y, vx, vy = s
        r = math.hypot(x, y)
        f = -gm / r ** 3 + alpha
        return [vx, vy, f * x, f * y]

    def peri(_, s):  # radial velocity crosses zero going outward: perihelion
        x, y, vx, vy = s
        return x * vx + y * vy
    peri.direction = 1
    T = 2 * math.pi * math.sqrt(a ** 3 / gm)
    sol = solve_ivp(rhs, (0, orbits * T * 1.02), [r0, 0, 0, v0], events=peri, rtol=1e-11, atol=1e-13,
                    method="DOP853")
    angles = np.unwrap([math.atan2(s[1], s[0]) for s in sol.y_events[0]])
    k = np.arange(len(angles))
    return float(np.polyfit(k, angles, 1)[0])
