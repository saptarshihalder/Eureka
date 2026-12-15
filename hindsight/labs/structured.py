"""Structured law discovery: what BACON knew, done with least squares, plus paradigm repair.

Random expression search almost never assembles a law like Brownian motion's D ~ T/(eta a)
or Planck's lambda^-5 / (exp(c/(lambda T)) - 1). Working scientists did not search that
way either. Three moves cover most of the laws in the Era Labs:

1. Look for straight lines in the right coordinates (Langley's BACON, 1978-87; the
   'transform and fit' step of AI Feynman, Udrescu & Tegmark 2020). For a target
   transform T(y) in {y, 1/y, y^2, 1/y^2, sqrt y, log y} and a basis phi(x) in {x, 1/x,
   1/x^2, x^2, sqrt x, log x}, the law T(y) = a + sum_i b_i phi_i(x_i) is linear in its
   constants, so weighted least squares scores it at once. Moseley (sqrt y linear in Z),
   Rydberg (1/y linear in 1/n^2), the light clock (1/y^2 linear in v^2), Ohm (1/y linear in
   x), the photoelectric law (y linear in nu, with intensity dropped by MDL) are all one
   solve each.
2. Power laws and their exponential cousins. log y = a + sum_i e_i log x_i (+ c psi(x)),
   with psi a variable or one product or ratio of two variables, which is how BACON built
   new terms. Exponents snap to simple fractions. Boyle, Kepler, Stefan, Wien, decay,
   Brownian motion and Wien's radiation law fall here.
3. Paradigm repair. When new data break the reigning law, Planck did not start again: he
   changed Wien's exp(-u) into 1/(exp(u) - 1). Repair search applies single edits from a
   small grammar of repairs (an exponential gets -1 or +1 or +C, exp(-u) becomes
   1/(exp(u) - 1), a variable gets an offset, an exponent is freed) to the incumbent law,
   and keeps what MDL prefers. The incumbent is whatever the engine itself selected on the
   previous era's data, so no answer is supplied.

Every candidate the engine scores, including those only screened by least squares, counts
against the same hypothesis budget as the other arms. The best candidates are refit with
the shared Levenberg-Marquardt fitter, snapped and selected by the same MDL, so the arms
are comparable.

Selection can also use an extrapolative code (`extrapolative_bits`): fit on the central
range of the main variable and pay for the outer points under that fit, a two-block
version of prequential MDL (Dawid 1984; Blier & Ollivier 2018). Laws that interpolate
well but extrapolate badly pay for it.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import numpy as np

from .expr import BITS_PER_TOKEN, CONST, Expr, Law, fit_law, subtree_end

TRANSFORMS = {  # name: (T(y), dT/dy, target, wrapper template for the inverse)
    "y": (lambda y: y, lambda y: np.ones_like(y), "y", "{E}"),
    "1/y": (lambda y: 1 / y, lambda y: -1 / y ** 2, "1/y", "{E}"),
    "y^2": (lambda y: y ** 2, lambda y: 2 * y, "y", "sqrt {E}"),
    "1/y^2": (lambda y: 1 / y ** 2, lambda y: -2 / y ** 3, "1/y", "sqrt {E}"),
    "sqrt y": (lambda y: np.sqrt(y), lambda y: 0.5 / np.sqrt(y), "y", "sq {E}"),
    "log y": (lambda y: np.log(y), lambda y: 1 / y, "y", "exp {E}"),
}
BASIS = {  # name: (phi(x), prefix template)
    "x": (lambda x: x, "{X}"),
    "1/x": (lambda x: 1 / x, "inv {X}"),
    "1/x^2": (lambda x: 1 / x ** 2, "inv sq {X}"),
    "x^2": (lambda x: x ** 2, "sq {X}"),
    "sqrt x": (lambda x: np.sqrt(x), "sqrt {X}"),
    "log x": (lambda x: np.log(x), "log {X}"),
}
SIMPLE_EXPONENTS = sorted({Fraction(n, d) for d in (1, 2, 3, 4) for n in range(-20, 21) if abs(Fraction(n, d)) <= 5})

_POWER_TOKENS = {1: "{X}", -1: "inv {X}", 2: "sq {X}", -2: "inv sq {X}", 3: "cube {X}", -3: "inv cube {X}",
                 Fraction(1, 2): "sqrt {X}", Fraction(-1, 2): "inv sqrt {X}", 4: "pow {X} 4", -4: "inv pow {X} 4",
                 5: "pow {X} 5", -5: "inv pow {X} 5"}


@dataclass
class Candidate:
    tokens: str                    # prefix expression
    target: str
    init: np.ndarray | None
    approx_bits: float
    family: str


@dataclass
class StructuredResult:
    best: Law
    top: list[Law]
    n_evaluated: int
    first_success: int | None
    final_success: bool
    wall_s: float
    families: dict = field(default_factory=dict)


def _wls(A: np.ndarray, t: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float]:
    w = 1.0 / s
    coef, *_ = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)
    r = (A @ coef - t) * w
    return coef, float(r @ r)


def _approx_bits(n_tokens: int, n_consts: int, chi2: float, n: int) -> float:
    return n_tokens * BITS_PER_TOKEN + 1 + n_consts * (0.5 * math.log2(max(n, 2)) + 1) + chi2 / (2 * math.log(2))


def _sum_terms(terms: list[str]) -> str:
    """Prefix sum of 'mul C <term>' pieces."""
    pieces = [f"mul C {t}" for t in terms]
    out = pieces[-1]
    for p in reversed(pieces[:-1]):
        out = f"add {p} {out}"
    return out


def _snap_exp(e: float, sd: float) -> Fraction | None:
    best = min(SIMPLE_EXPONENTS, key=lambda f: abs(float(f) - e))
    return best if abs(float(best) - e) <= max(0.06, 3 * sd) else None


def _power_term(var: str, e: Fraction | None) -> str:
    if e is None:
        return f"pow {var} C"
    if e in _POWER_TOKENS:
        return _POWER_TOKENS[e].format(X=var)
    return f"pow {var} C"


def affine_candidates(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, max_terms: int = 2,
                      min_terms: int = 1) -> list[Candidate]:
    """T(y) = a + sum_i b_i phi_i(x_i), with and without intercept; every variable subset."""
    n_vars, n = X.shape
    out = []
    for tname, (T, dT, target, wrap) in TRANSFORMS.items():
        with np.errstate(all="ignore"):
            t = T(y)
            s = np.abs(dT(y)) * sigma
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(s)) and np.all(s > 0)):
            continue
        for k in range(min_terms, min(n_vars, max_terms) + 1):
            for vars_ in itertools.combinations(range(n_vars), k):
                for phis in itertools.product(BASIS, repeat=k):
                    cols = []
                    ok = True
                    for v, ph in zip(vars_, phis):
                        with np.errstate(all="ignore"):
                            c = BASIS[ph][0](X[v])
                        if not np.all(np.isfinite(c)):
                            ok = False
                            break
                        cols.append(c)
                    if not ok:
                        continue
                    terms = [BASIS[ph][1].format(X=f"x{v}") for v, ph in zip(vars_, phis)]
                    for intercept in (True, False):
                        A = np.stack(([np.ones(n)] if intercept else []) + cols, axis=1)
                        coef, chi2 = _wls(A, t, s)
                        inner = _sum_terms(terms)
                        if intercept:
                            inner = f"add C {inner}"
                        toks = wrap.format(E=inner)
                        n_tok = len(toks.split())
                        out.append(Candidate(toks, target, coef, _approx_bits(n_tok, len(coef), chi2, n),
                                             f"affine:{tname}"))
    return out


def power_candidates(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, extra: bool | None = None) -> list[Candidate]:
    """log y = a + sum_i e_i log x_i (+ c psi), psi a variable, or a product or ratio of two variables."""
    n_vars, n = X.shape
    if np.any(y <= 0) or np.any(X <= 0):
        return []
    t = np.log(y)
    s = sigma / y
    L = np.log(X)
    out = []
    extras: list[tuple[str, np.ndarray | None]] = [("", None)]
    for i in range(n_vars):
        extras.append((f"x{i}", X[i]))
    for i, j in itertools.combinations(range(n_vars), 2):
        extras += [(f"mul x{i} x{j}", X[i] * X[j]), (f"inv mul x{i} x{j}", 1 / (X[i] * X[j])),
                   (f"div x{i} x{j}", X[i] / X[j]), (f"div x{j} x{i}", X[j] / X[i])]
    for k in range(0, n_vars + 1):
        for vars_ in itertools.combinations(range(n_vars), k):
            for ename, ecol in extras:
                if extra is not None and bool(ename) != extra:
                    continue
                cols = [np.ones(n)] + [L[v] for v in vars_] + ([ecol] if ecol is not None else [])
                A = np.stack(cols, axis=1)
                if A.shape[1] > n - 1:
                    continue
                coef, chi2 = _wls(A, t, s)
                # exponent standard errors from the WLS normal matrix
                w = 1.0 / s
                try:
                    cov = np.linalg.pinv((A * w[:, None]).T @ (A * w[:, None]))
                    sds = np.sqrt(np.clip(np.diag(cov), 0, None))
                except np.linalg.LinAlgError:
                    sds = np.full(len(coef), np.inf)
                exps = [_snap_exp(float(e), float(sd)) for e, sd in zip(coef[1 : 1 + k], sds[1 : 1 + k])]
                if any(e == 0 for e in exps):
                    continue                                    # a zero exponent is the smaller subset
                pieces = [_power_term(f"x{v}", e) for v, e in zip(vars_, exps)]
                if ename:
                    pieces.append(f"exp mul C {ename}")
                body = pieces[0] if pieces else None
                for p in pieces[1:]:
                    body = f"mul {body} {p}"
                toks = f"mul C {body}" if body else "C"
                if toks == "C":
                    continue
                if not np.isfinite(coef[0]) or abs(coef[0]) > 600:
                    continue
                init = [math.exp(coef[0])]
                for e, val in zip(exps, coef[1 : 1 + k]):
                    if e is None:
                        init.append(float(val))
                if ename:
                    init.append(float(coef[-1]))
                n_tok = len(toks.split())
                out.append(Candidate(toks, "y", np.array(init), _approx_bits(n_tok, len(init), chi2, n), "power"))
    return out


# ------------------------------------------------------------------------------ repair
def _subtree(tokens: tuple[str, ...], i: int) -> tuple[str, ...]:
    return tokens[i : subtree_end(tokens, i)]


def repair_candidates(incumbent: Law) -> list[Candidate]:
    """Single edits from the repair grammar applied to the incumbent law."""
    toks = incumbent.expr.tokens
    consts = list(incumbent.consts)
    out: list[Candidate] = []

    def emit(new: tuple[str, ...], insert_at: int | None, family: str, n_new: int = 1):
        init = list(consts)
        if insert_at is not None:
            k = sum(t == CONST for t in toks[:insert_at])
            for _ in range(n_new):
                init.insert(k, 1.0)
        out.append(Candidate(" ".join(new), incumbent.target, np.array(init), float("nan"), family))

    for i, t in enumerate(toks):
        if t == "exp" and i + 1 < len(toks) and toks[i + 1] == "neg":
            U = _subtree(toks, i + 2)
            end = i + 2 + len(U)
            for rep, fam in ((("inv", "sub", "exp") + U + ("1",), "repair:exp(-u)->1/(exp(u)-1)"),
                             (("inv", "add", "exp") + U + ("1",), "repair:exp(-u)->1/(exp(u)+1)")):
                emit(toks[:i] + rep + toks[end:], None, fam)
            emit(toks[:i] + ("inv", "sub", "exp") + U + ("C",) + toks[end:], end, "repair:exp(-u)->1/(exp(u)-C)")
        if t == "exp":
            U = _subtree(toks, i + 1)
            end = i + 1 + len(U)
            emit(toks[:i] + ("inv", "sub", "exp", "neg") + U + ("1",) + toks[end:], None, "repair:exp(u)->1/(exp(-u)-1)")
            emit(toks[:i] + ("inv", "add", "exp", "neg") + U + ("1",) + toks[end:], None, "repair:exp(u)->1/(exp(-u)+1)")
            emit(toks[:i] + ("sub", "exp") + U + ("1",) + toks[end:], None, "repair:exp(u)-1")
            emit(toks[:i] + ("add", "exp") + U + ("1",) + toks[end:], None, "repair:exp(u)+1")
            emit(toks[:i] + ("add", "exp") + U + ("C",) + toks[end:], end, "repair:exp(u)+C")
        if t in ("x0", "x1", "x2"):
            emit(toks[:i] + ("add", t, "C") + toks[i + 1 :], i + 1, "repair:offset variable")
        if t == "pow" and toks[subtree_end(toks, i + 1)] in ("1", "2", "3", "4", "5"):
            j = subtree_end(toks, i + 1)
            emit(toks[:j] + ("C",) + toks[j + 1 :], j, "repair:free exponent")
    emit(("add", "C") + toks, 0, "repair:add constant")
    return out


# ------------------------------------------------------------------------------ selection
def extrapolative_bits(law: Law, X: np.ndarray, y: np.ndarray, sigma: np.ndarray, main: int = 0,
                       inner: float = 0.7) -> float:
    """Fit on the central `inner` share of the main variable's range, pay for the rest under that fit."""
    order = np.argsort(X[main])
    n = len(order)
    k0 = int(round(n * (1 - inner) / 2))
    mid = order[k0 : n - k0]
    out = np.concatenate([order[:k0], order[n - k0 :]])
    if len(mid) < law.expr.n_consts + 2 or not len(out):
        return law.mdl
    fitted = fit_law(law.expr, X[:, mid], y[mid], sigma[mid], target=law.target, snap=False)
    if not np.isfinite(fitted.chi2):
        return float("inf")
    with np.errstate(all="ignore"):
        pred = fitted.predict(X[:, out])
    r = (pred - y[out]) / sigma[out]
    if not np.all(np.isfinite(r)):
        return float("inf")
    return fitted.mdl + float(r @ r) / (2 * math.log(2))


def prune_candidates(law: Law) -> list[Candidate]:
    """Occam pruning: drop one factor of a product (mul A B -> A or B)."""
    toks = law.expr.tokens
    out = []
    for i, t in enumerate(toks):
        if t != "mul":
            continue
        a_end = subtree_end(toks, i + 1)
        b_end = subtree_end(toks, a_end)
        A, B = toks[i + 1 : a_end], toks[a_end:b_end]
        cidx = np.cumsum([t == CONST for t in toks]) - 1            # constant index at each C token
        for keep, (lo, hi) in ((A, (a_end, b_end)), (B, (i + 1, a_end))):
            new = toks[:i] + keep + toks[b_end:]
            if any(v in new for v in ("x0", "x1", "x2")) and new != toks:
                dropped = {int(cidx[j]) for j in range(lo, hi) if toks[j] == CONST}
                init = np.array([c for k, c in enumerate(law.consts) if k not in dropped])
                out.append(Candidate(" ".join(new), law.target, init, float("nan"), "prune"))
    return out


def enumerate_candidates(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, incumbent: Law | None = None):
    """Every candidate in a fixed order of simplicity, the same for every world."""
    if incumbent is not None:
        yield from repair_candidates(incumbent)
    yield from power_candidates(X, y, sigma, extra=False)
    yield from affine_candidates(X, y, sigma, max_terms=1)
    yield from power_candidates(X, y, sigma, extra=True)
    if X.shape[0] > 1:
        yield from affine_candidates(X, y, sigma, max_terms=2, min_terms=2)


def structured_discover(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, budget: int = 300,
                        incumbent: Law | None = None, success: Callable[[Law], bool] | None = None,
                        refit_top: int = 16, select: str = "mdl", seed: int = 0) -> StructuredResult:
    """Anytime structured search under a hypothesis budget.

    Candidates arrive in a fixed order of simplicity. Each costs one hypothesis. A screened
    candidate that beats the best least-squares score so far is refit with the shared fitter
    and replaces the incumbent best law if its MDL is lower; `first_success` is the hypothesis
    count at which the best law first passes the success test. Repairs of an incumbent law
    are always refit. At the end the `refit_top` best screened candidates are refit as well and
    the final law is chosen by `select` ('mdl' or 'extrapolative').
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    best_law: Law | None = None
    best_screen = float("inf")
    first = None
    n = 0
    seen: set = set()
    screened: list[Candidate] = []
    pool: dict[tuple, Law] = {}
    families: dict[str, int] = {}

    def refit(c: Candidate) -> Law | None:
        key = (c.tokens, c.target)
        if key in pool:
            return pool[key]
        try:
            e = Expr.parse(c.tokens)
        except Exception:  # noqa: BLE001 - a malformed repair is just skipped
            return None
        law = fit_law(e, X, y, sigma, target=c.target, rng=rng, init=c.init)
        if not np.isfinite(law.mdl):
            return None
        pool[key] = law
        return law

    reserve = min(20, budget // 10)                     # kept for Occam pruning at the end
    for c in enumerate_candidates(X, y, sigma, incumbent):
        key = (c.tokens, c.target)
        if key in seen:
            continue
        if n >= budget - reserve:
            break
        seen.add(key)
        n += 1
        fam = c.family.split(":")[0]
        families[fam] = families.get(fam, 0) + 1
        is_repair = c.family.startswith("repair")
        if not is_repair:
            screened.append(c)
        if is_repair or c.approx_bits < best_screen:
            if not is_repair:
                best_screen = c.approx_bits
            law = refit(c)
            if law is not None and (best_law is None or law.mdl < best_law.mdl):
                best_law = law
                if success is not None and first is None and success(law):
                    first = n
    for c in sorted(screened, key=lambda c: c.approx_bits)[:refit_top]:
        law = refit(c)
        if law is not None and (best_law is None or law.mdl < best_law.mdl):
            best_law = law
    if best_law is None:
        raise RuntimeError("no structured candidate could be fit")
    improved = True
    while improved and n < budget:                      # Occam pruning of the selected law
        improved = False
        for c in prune_candidates(best_law):
            if n >= budget or (c.tokens, c.target) in seen:
                continue
            seen.add((c.tokens, c.target))
            n += 1
            families["prune"] = families.get("prune", 0) + 1
            law = refit(c)
            if law is not None and law.mdl < best_law.mdl:
                best_law, improved = law, True
                if success is not None and first is None and success(law):
                    first = n
                break
    laws = list(pool.values())
    if select == "extrapolative":
        crit = {id(l): extrapolative_bits(l, X, y, sigma) for l in sorted(laws, key=lambda l: l.mdl)[:12]}
        best_law = min((l for l in laws if id(l) in crit), key=lambda l: crit[id(l)])
    top = sorted(laws, key=lambda l: l.mdl)[:10]
    return StructuredResult(best=best_law, top=top, n_evaluated=n, first_success=first,
                            final_success=bool(success(best_law)) if success else False,
                            wall_s=time.time() - t0, families=families)


# ----------------------------------------------------------------------------- hybrid
@dataclass
class HybridResult:
    best: Law
    n_evaluated: int
    first_success: int | None
    final_success: bool
    wall_s: float
    stage: str                     # which stage produced the selected law: 'structured' or 'general'
    gof_p: float                   # chi-square p-value of the structured law on the era's own data
    escalated: bool                # whether the general search was run
    structured: StructuredResult
    general: object | None = None


def fit_p_value(law: Law) -> float:
    """Chi-square goodness of fit of a law on the data it was fitted to (the noise sigma is known)."""
    from scipy.stats import chi2 as chi2_dist

    return float(chi2_dist.sf(law.chi2, max(law.n - law.expr.n_consts, 1)))


def hybrid_discover(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, budget: int = 300, proposer=None,
                    incumbent: Law | None = None, success: Callable[[Law], bool] | None = None, seed: int = 0,
                    alpha: float = 0.01, min_rest: int = 20) -> HybridResult:
    """Normal science first; a wider search only when the era's own data reject it.

    The structured families run first. If the law they select fits the era's data within the
    measurement noise (chi-square p >= alpha), it stands. If not, the families have failed on data
    the era already had, so the rest of the same hypothesis budget goes to the general search (the
    microverse proposer when one is given) and MDL chooses between the two winners. The switch looks
    at the era's data only, never at the measurements used to grade extrapolation.

    Why: the structured families are the shapes physicists already knew laws take (power laws,
    exponentials, straight lines in transformed coordinates). On their own they solve history far
    more often than random laws of the same length, which is the signature of a prior built from
    hindsight. Escalating on a failed fit keeps their speed where they work and their bias out of
    the cases where they do not.
    """
    t0 = time.time()
    r1 = structured_discover(X, y, sigma, budget=budget, incumbent=incumbent, success=success, seed=seed)
    p = fit_p_value(r1.best)
    rest = budget - r1.n_evaluated
    if p >= alpha or rest < min_rest:
        return HybridResult(r1.best, r1.n_evaluated, r1.first_success, r1.final_success, time.time() - t0,
                            "structured", p, False, r1)
    from .search import discover

    r2 = discover(X, y, sigma, budget=rest, proposer=proposer, seed=seed, success=success)
    if r2.best.mdl < r1.best.mdl:
        best, stage = r2.best, "general"
        first = r1.n_evaluated + r2.first_success if r2.first_success is not None else None
    else:
        best, stage, first = r1.best, "structured", r1.first_success
    ok = bool(success(best)) if success else False
    return HybridResult(best, r1.n_evaluated + r2.n_evaluated, first if ok else None, ok, time.time() - t0,
                        stage, p, True, r1, r2)
