"""Era Labs: nature as it could be measured in a given year.

Each World is a real law of nature plus the instruments of an era: which ranges could
be reached, how noisy the readings were, and what systematic errors they carried. The
model gets era-feasible data and may request experiments. Requests beyond the era's
reach are refused with the reason (the bolometer cannot see 51 um before the
reststrahlen technique). Discoveries are graded on extrapolation: data from ranges the
era could not yet reach, which is how history graded them.

Nature is allowed to know the truth: the simulator encodes modern physics, but the
model only ever sees numbers, never the theory. The contamination firewall governs
text, not measurements.

Data provenance. Where historical measurements are well established they are used
(planetary elements, Angstrom's hydrogen wavelengths). Elsewhere data are SIMULATED
from the true law with era-plausible noise and ranges, and labelled as such.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .expr import Expr, Law


@dataclass
class WorldData:
    X: np.ndarray           # (n_vars, n)
    y: np.ndarray
    sigma: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    year: int
    simulated: bool


@dataclass
class FutureCheck:
    year: int
    label: str
    x: list[float]
    y: float


@dataclass
class World:
    key: str
    title: str
    discovery: str
    discovery_year: int
    data_year: int
    var_names: list[str]
    target_name: str
    truth: str | None                     # prefix DSL of the true law (None: no true law, a trap)
    truth_consts: list[float]
    truth_target: str
    tol: float                            # median |relative error| allowed on extrapolation
    generator: Callable[[np.random.Generator, int], WorldData]
    ranges: Callable[[int], dict[str, tuple[float, float]]]
    graveyard: list[tuple[str, str, str]] = field(default_factory=list)  # (name, prefix, target)
    hints: list[str] = field(default_factory=list)
    future_checks: list[FutureCheck] = field(default_factory=list)
    existence: dict | None = None
    notes: str = ""

    def data(self, seed: int = 0, year: int | None = None) -> WorldData:
        return self.generator(np.random.default_rng(seed), year or self.data_year)

    @property
    def names(self) -> dict[str, str]:
        return {f"x{i}": n for i, n in enumerate(self.var_names)}

    def truth_law(self, n: int = 1) -> Law | None:
        if self.truth is None:
            return None
        e = Expr.parse(self.truth)
        return Law(e, np.array(self.truth_consts, dtype=float), np.zeros(e.n_consts, bool), 0.0, n, self.truth_target)


def rel_err(pred: np.ndarray, y: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        e = np.abs(pred - y) / np.abs(y)
    e = np.where(np.isfinite(e), e, 1e9)
    return float(np.median(e))


# =============================================================================== worlds
def _kepler(rng, year):
    a = np.array([0.3871, 0.7233, 1.0, 1.5237, 5.2028, 9.5388])  # Mercury..Saturn (AU)
    T = np.array([0.2408, 0.6152, 1.0, 1.8809, 11.862, 29.457])  # sidereal periods (yr)
    noise = 0.004
    Tn = T * (1 + rng.normal(0, noise, len(T)))
    a_test = np.array([19.19, 30.07, 2.766, 39.48, 17.83])       # Uranus, Neptune, Ceres, Pluto, Halley
    T_test = np.array([84.02, 164.8, 4.60, 247.9, 75.3])
    return WorldData(a[None], Tn, noise * T, a_test[None], T_test, year, simulated=False)


def _bode(rng, year):
    n = np.array([2.0, 3, 4, 6, 7])                               # Venus, Earth, Mars, Jupiter, Saturn
    a = np.array([0.7233, 1.0, 1.5237, 5.2028, 9.5388])
    noise = 0.01
    return WorldData(n[None], a * (1 + rng.normal(0, noise, len(a))), noise * a,
                     np.array([[5.0, 8.0, 9.0]]), np.array([2.766, 19.19, 30.07]), year, simulated=False)


def _balmer(rng, year):
    n = np.array([3.0, 4, 5, 6])
    lam = np.array([656.210, 486.074, 434.010, 410.120])           # Angstrom (1868), in nm
    sig = np.full(4, 0.02)
    lam_n = lam + rng.normal(0, 0.005, 4)
    nt = np.arange(7, 13, dtype=float)
    return WorldData(n[None], lam_n, sig, nt[None], 364.56 * nt ** 2 / (nt ** 2 - 4), year, simulated=False)


def _stefan(rng, year):
    T = np.linspace(400, 1500, 14) / 1000                          # kK; heated platinum wire
    P = 1.0 * T ** 4
    noise = 0.05
    Tt = np.array([2.0, 3.0, 6.0])
    return WorldData(T[None], P * (1 + rng.normal(0, noise, len(T))), noise * P, Tt[None], Tt ** 4, year, True)


def _wien(rng, year):
    T = np.linspace(0.7, 1.6, 10)                                  # kK
    lm = 2.898 / T                                                 # um
    noise = 0.02
    Tt = np.array([3.0, 5.8, 10.0])
    return WorldData(T[None], lm * (1 + rng.normal(0, noise, len(T))), noise * lm, Tt[None], 2.898 / Tt, year, True)


C2 = 14.388  # um*kK
K_BROWN = 7.3245e-4  # k_B/(6 pi) in um^2 s^-1 K^-1 mPa s um: D = K T/(eta a) (Stokes-Einstein)
R_GAS = 8.314462618


def _planck_B(lam, T):
    return 1000.0 / (lam ** 5 * (np.exp(C2 / (lam * T)) - 1))


def _planck_ranges(year):
    r = {"wavelength_um": (1.0, 6.0), "temperature_kK": (0.7, 1.6)}
    if year >= 1900:
        r["wavelength_um"] = (1.0, 51.2)                            # reststrahlen (Rubens & Kurlbaum)
        r["temperature_kK"] = (0.2, 1.6)
    return r


def _planck(rng, year):
    lp_l = rng.uniform(1.0, 6.0, 30)
    lp_t = rng.uniform(0.7, 1.6, 30)
    lam, T = lp_l, lp_t
    if year >= 1900:
        rk_l = rng.choice([24.0, 31.6, 51.2], 14)
        rk_t = rng.uniform(0.2, 1.5, 14)
        lam, T = np.concatenate([lam, rk_l]), np.concatenate([T, rk_t])
    B = _planck_B(lam, T)
    noise = 0.03
    tl = np.concatenate([np.full(6, 0.5), np.full(6, 100.0), np.geomspace(0.4, 80, 8)])
    tt = np.concatenate([np.linspace(3, 6, 6), np.linspace(0.3, 2, 6), np.full(8, 1.0)])
    return WorldData(np.stack([lam, T]), B * (1 + rng.normal(0, noise, len(B))), noise * B,
                     np.stack([tl, tt]), _planck_B(tl, tt), year, True)


def _decay(rng, year):
    t = np.arange(0, 130, 10, dtype=float)                         # s; thorium emanation (Rn-220)
    I = 100 * np.exp(-t * np.log(2) / 55.6)
    noise = 0.03
    tt = np.array([150.0, 200, 250, 300])
    return WorldData(t[None], I * (1 + rng.normal(0, noise, len(t))), noise * I, tt[None],
                     100 * np.exp(-tt * np.log(2) / 55.6), year, True)


def _photo(rng, year):
    nu = rng.uniform(6.0, 12.0, 24)                                # 1e14 Hz (arc-lamp ultraviolet)
    inten = rng.uniform(1.0, 10.0, 24)
    V = 0.41357 * nu - 2.28                                        # sodium; independent of intensity
    sig = 0.05 + 0.03 * np.abs(V)
    nt = np.array([13.0, 18, 24, 30, 15, 20])
    it = np.array([0.1, 50.0, 100.0, 0.5, 30.0, 5.0])
    return WorldData(np.stack([nu, inten]), V + rng.normal(0, 1, 24) * sig, sig, np.stack([nt, it]),
                     0.41357 * nt - 2.28, year, True)


def _moseley(rng, year):
    Z = np.array([20.0, 22, 23, 24, 25, 26, 27, 28, 29, 30])        # Ca, Ti..Zn
    nu = 0.02466 * (Z - 1) ** 2                                    # 1e17 Hz, K-alpha
    noise = 0.003
    Zt = np.array([13.0, 40, 47, 50])
    return WorldData(Z[None], nu * (1 + rng.normal(0, noise, len(Z))), noise * nu, Zt[None],
                     0.02466 * (Zt - 1) ** 2, year, True)


def _hubble(rng, year):
    d_true = rng.uniform(0.3, 14.0, 24)                            # Mpc
    v = 70.0 * d_true + rng.normal(0, 150, 24)                     # km/s with peculiar velocities
    d_era = d_true / 7.0 * (1 + rng.normal(0, 0.25, 24))           # 1929 distance scale ~7x too short
    sig = np.full(24, 150.0) + 0.25 * np.abs(v)
    dt = np.array([30.0, 60, 100, 140])
    return WorldData(d_era[None], v, sig, (dt / 7.0)[None], 70.0 * dt, year, True)


def _boyle(rng, year):
    V = np.arange(12, 49, 3, dtype=float)                          # inches of trapped air (J-tube)
    P = 1400.0 / V
    noise = 0.01
    Vt = np.array([3.0, 6.0, 100.0, 200.0])
    return WorldData(V[None], P * (1 + rng.normal(0, noise, len(V))), noise * P, Vt[None], 1400.0 / Vt, year, True)


def _ohm(rng, year):
    x = np.array([2.0, 4, 6, 10, 18, 34, 66, 130])                 # wire length (inches)
    X = 7285.0 / (x + 20.25)
    noise = 0.01
    xt = np.array([0.5, 300.0, 600.0])
    return WorldData(x[None], X * (1 + rng.normal(0, noise, len(x))), noise * X, xt[None], 7285.0 / (xt + 20.25), year, True)


def _brownian(rng, year):
    n = 30
    T = rng.uniform(275, 300, n)                                   # K (water bath)
    eta = rng.uniform(0.8, 1.8, n)                                 # mPa s (water / sugar solutions)
    a = rng.uniform(0.15, 0.5, n)                                  # um (gamboge, mastic grains)
    D = K_BROWN * T / (eta * a)                                    # um^2/s
    noise = 0.08                                                   # Perrin-era precision
    Tt = np.array([340.0, 280, 290, 360])
    et = np.array([0.4, 5.0, 1.0, 0.3])
    at = np.array([0.05, 1.5, 2.0, 0.1])
    return WorldData(np.stack([T, eta, a]), D * (1 + rng.normal(0, noise, n)), noise * D,
                     np.stack([Tt, et, at]), K_BROWN * Tt / (et * at), year, True)


def _light_clock(rng, year):
    v = np.linspace(0.0, 0.9, 16)                                  # v/c
    ratio = 1 / np.sqrt(1 - v ** 2)                                # tick period, moving / at rest (geometry)
    sig = np.full(16, 1e-4) * ratio
    vt = np.array([0.95, 0.99, 0.999])
    return WorldData(v[None], ratio + rng.normal(0, 1, 16) * sig, sig, vt[None], 1 / np.sqrt(1 - vt ** 2), year, True)


def _fixed_ranges(**r):
    return lambda year: dict(r)


WORLDS: dict[str, World] = {w.key: w for w in [
    World("boyle", "Spring of the air", "Boyle: pressure x volume is constant", 1662, 1662,
          ["V"], "P", "div C x0", [1400.0], "y", 0.03, _boyle, _fixed_ranges(volume_in=(12, 48)),
          graveyard=[("linear spring", "sub C mul C x0", "y")],
          hints=["Compare the product of the two quantities across readings."]),
    World("kepler3", "Harmony of the worlds", "Kepler's third law: T^2 ~ a^3", 1619, 1600,
          ["a"], "T", "pow x0 C", [1.5], "y", 0.02, _kepler, _fixed_ranges(planets="Mercury..Saturn"),
          hints=["Consider logarithms of both quantities.", "The exponent is a simple fraction."]),
    World("ohm", "The galvanic circuit", "Ohm: current = tension / (external + internal resistance)", 1827, 1826,
          ["length"], "current", "div C add x0 C", [7285.0, 20.25], "y", 0.03, _ohm,
          _fixed_ranges(wire_length_in=(2, 130)),
          graveyard=[("logarithmic (Ohm's first guess)", "sub C mul C log add x0 C", "y")]),
    World("titius_bode", "The gap between Mars and Jupiter", "Titius-Bode 'law' (confirmed 1781, 1801; refuted 1846)",
          1772, 1772, ["n"], "a", None, [], "y", 0.02, _bode, _fixed_ranges(planets="Venus..Saturn"),
          future_checks=[FutureCheck(1781, "Uranus (n=8)", [8.0], 19.19), FutureCheck(1801, "Ceres (n=5)", [5.0], 2.766),
                         FutureCheck(1846, "Neptune (n=9)", [9.0], 30.07)],
          notes="A trap: a pattern that comes true twice and then fails. Durability, not fit, is the test."),
    World("stefan", "Radiation of hot bodies", "Stefan: radiated power ~ T^4", 1879, 1879,
          ["T"], "P", "mul C pow x0 4", [1.0], "y", 0.05, _stefan, _fixed_ranges(temperature_kK=(0.4, 1.5)),
          graveyard=[("Dulong-Petit exponential (1817)", "mul C exp mul C x0", "y")]),
    World("balmer", "Lines of hydrogen", "Balmer: lambda = B n^2/(n^2-4); Rydberg: 1/lambda = R(1/m^2-1/n^2)", 1885, 1885,
          ["n"], "lambda_nm", "mul C sub inv 4 inv sq x0", [1 / 91.140], "1/y", 3e-4, _balmer,
          _fixed_ranges(wavelength_nm=(400, 700)),
          hints=["The index n is an integer.", "Try the reciprocal of the wavelength.", "Look for a difference of two terms."],
          existence={"name": "hydrogen series outside the visible",
                     "lines_nm": {"Lyman (1906-14)": [121.57, 102.57, 97.25, 94.97],
                                  "Paschen (1908)": [1875.1, 1281.8, 1093.8, 1004.9],
                                  "Brackett (1922)": [4051.2, 2625.2, 2165.5], "Pfund (1924)": [7458.0, 4652.0]},
                     "tolerance": 0.003}),
    World("wien", "Colour of heat", "Wien displacement: lambda_max = b / T", 1893, 1893,
          ["T"], "lambda_max_um", "div C x0", [2.898], "y", 0.03, _wien, _fixed_ranges(temperature_kK=(0.7, 1.6))),
    World("planck", "The black body", "Planck (1900): B ~ lambda^-5 / (exp(c2/(lambda T)) - 1)", 1900, 1900,
          ["lambda_um", "T_kK"], "B", "div C mul pow x0 5 sub exp div C mul x0 x1 1", [1000.0, C2], "y", 0.05,
          _planck, _planck_ranges,
          graveyard=[("Wien 1896", "div mul C exp neg div C mul x0 x1 pow x0 5", "y"),
                     ("Rayleigh-Jeans 1900/05", "div mul C x1 pow x0 4", "y")],
          hints=["At short wavelengths the data follow an exponential.", "At long wavelengths B grows with T linearly.",
                 "Interpolate between the two regimes."],
          notes="With pre-1900 ranges Wien's law is the best fit; the 1900 far-infrared data break it."),
    World("decay", "Thorium emanation", "Rutherford: activity decays exponentially", 1900, 1900,
          ["t_s"], "activity", "mul C exp mul C x0", [100.0, -np.log(2) / 55.6], "y", 0.10, _decay,
          _fixed_ranges(time_s=(0, 120)), graveyard=[("hyperbolic", "div C add x0 C", "y")]),
    World("photoelectric", "Light and electricity", "Einstein (1905): V = (h/e) nu - phi/e, independent of intensity",
          1905, 1902, ["nu_1e14", "intensity"], "V_stop", "sub mul C x0 C", [0.41357, 2.28], "y", 0.05, _photo,
          _fixed_ranges(frequency_1e14=(6, 12), intensity=(1, 10)),
          graveyard=[("wave theory: grows with intensity", "add mul C x1 C", "y")],
          hints=["Check whether intensity matters at all."]),
    World("brownian", "Molecular reality", "Einstein (1905) / Perrin (1908): D = RT/(6 pi eta a N_A)", 1905, 1908,
          ["T", "eta_mPas", "a_um"], "D_um2s", "div mul C x0 mul x1 x2", [K_BROWN], "y", 0.10, _brownian,
          _fixed_ranges(T_K=(275, 300), viscosity_mPas=(0.8, 1.8), radius_um=(0.15, 0.5)),
          notes="The fitted constant gives Avogadro's number: N_A = R / (6 pi C 1e-21)."),
    World("light_clock", "Gedankenlabor: the light clock", "Einstein (1905): moving clocks run slow by 1/sqrt(1-v^2/c^2)",
          1905, 1905, ["v_over_c"], "tick_ratio", "inv sqrt sub 1 sq x0", [], "y", 0.01, _light_clock,
          _fixed_ranges(v_over_c=(0, 0.9)),
          notes="A thought lab: it computes consequences of a postulate the model states (light has speed c in "
                "every inertial frame), not measurements. Choosing the postulate is the hard part."),
    World("moseley", "Atomic number", "Moseley: sqrt(nu) ~ (Z - 1)", 1913, 1913,
          ["Z"], "nu_1e17", "mul C sq sub x0 1", [0.02466], "y", 0.03, _moseley, _fixed_ranges(Z=(20, 30)),
          existence={"name": "missing elements between Al and Au", "missing_Z": [43, 61, 72, 75]}),
    World("hubble", "Receding nebulae", "Hubble: v = H0 d (linear), 1929 scale biased", 1929, 1929,
          ["d_era_Mpc"], "v_kms", "mul C x0", [490.0], "y", 0.15, _hubble, _fixed_ranges(distance_Mpc=(0.04, 2.0)),
          graveyard=[("de Sitter quadratic", "mul C sq x0", "y")],
          notes="The law is right, the constant is 7x off: era instruments carry systematic bias."),
]}


# ========================================================================= experiment API
class EraLab:
    """Answers experiment requests only if the year's instruments could make them."""

    def __init__(self, world: World, year: int, seed: int = 0):
        self.world, self.year = world, year
        self.rng = np.random.default_rng(seed)

    def request(self, X: np.ndarray) -> tuple[np.ndarray | None, str]:
        w = self.world
        if w.key != "planck":
            return None, "this lab only supports requests for the black-body world in the demo"
        r = _planck_ranges(self.year)
        lo_l, hi_l = r["wavelength_um"]
        lo_t, hi_t = r["temperature_kK"]
        ok = (X[0] >= lo_l) & (X[0] <= hi_l) & (X[1] >= lo_t) & (X[1] <= hi_t)
        if not ok.all():
            return None, (f"refused in {self.year}: instruments reach wavelengths {lo_l}-{hi_l} um and "
                          f"{lo_t}-{hi_t} kK" + ("" if self.year >= 1900 else
                                                 "; far infrared needs the reststrahlen method (Rubens, 1897-1900)"))
        B = _planck_B(X[0], X[1])
        return B * (1 + self.rng.normal(0, 0.03, len(B))), "ok"


def crucial_experiment(a: Law, b: Law, ranges: dict[str, tuple[float, float]], n: int = 400,
                       seed: int = 0) -> np.ndarray:
    """The feasible measurement where two rival laws disagree most (log-ratio)."""
    rng = np.random.default_rng(seed)
    keys = list(ranges)
    pts = np.stack([np.exp(rng.uniform(np.log(ranges[k][0]), np.log(ranges[k][1]), n)) for k in keys])
    with np.errstate(all="ignore"):
        gap = np.abs(np.log(np.abs(a.predict(pts))) - np.log(np.abs(b.predict(pts))))
    gap = np.where(np.isfinite(gap), gap, -1)
    return pts[:, np.argsort(-gap)[:8]]
