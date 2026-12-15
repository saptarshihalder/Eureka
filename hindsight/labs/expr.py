"""The hypothesis language: laws as prefix expressions, scored by Minimum Description Length.

A law is a short program. Its value is how many bits it saves when transmitting the
measurements, minus what it costs to state:

    MDL = L(structure) + L(constants) + L(data | law)

    L(structure)  ~4.6 bits per token (uniform over the token set: an Occam prior that
                  knows nothing about which laws turned out true)
    L(constants)  free real constant: 0.5*log2(n) + 1 bits (two-part code / BIC);
                  snapped simple number (2, 3/2, 1/4): log2(rank+1) + 1 bits
    L(data|law)   chi^2 / (2 ln 2) with the instrument's stated noise

Snapping is how 'T ~ a^1.4998' becomes 'T ~ a^(3/2)': if rounding a constant to a simple
fraction costs fewer residual bits than it saves, the fraction wins. Integer promotion
is how Balmer's 4 became Rydberg's m^2: a snapped integer may be a hidden variable,
so ask what the law predicts when nature uses a different one.
"""
from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

BINARY = ("add", "sub", "mul", "div", "pow")
UNARY = ("neg", "inv", "sq", "cube", "sqrt", "exp", "log", "sin", "cos")
VARS = ("x0", "x1", "x2")
INTS = ("1", "2", "3", "4", "5")
CONST = "C"
LEAVES = VARS + INTS + (CONST,)
TOKENS = BINARY + UNARY + LEAVES
ARITY = {**{t: 2 for t in BINARY}, **{t: 1 for t in UNARY}, **{t: 0 for t in LEAVES}}
BITS_PER_TOKEN = math.log2(len(TOKENS))

_NP = {"add": "np.add", "sub": "np.subtract", "mul": "np.multiply", "div": "np.divide", "pow": "np.power",
       "neg": "np.negative", "inv": "np.reciprocal", "sq": "np.square", "cube": "_cube", "sqrt": "np.sqrt",
       "exp": "np.exp", "log": "np.log", "sin": "np.sin", "cos": "np.cos"}
_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^"}


def _cube(a):
    return a * a * a


# simple numbers, ordered by complexity: 1, -1, 2, -2, 1/2, ...
def _simple_numbers(max_num: int = 12, dens: tuple[int, ...] = (1, 2, 3, 4)) -> list[Fraction]:
    seen, out = set(), []
    for total in range(2, max_num + 6):
        for q in dens:
            p = total - q
            if 1 <= p <= max_num:
                for s in (1, -1):
                    f = Fraction(s * p, q)
                    if f not in seen:
                        seen.add(f)
                        out.append(f)
    return out


SIMPLE = _simple_numbers()
SIMPLE_RANK = {f: i for i, f in enumerate(SIMPLE)}


def subtree_end(tokens: tuple[str, ...] | list[str], i: int) -> int:
    need = 1
    j = i
    while need:
        if j >= len(tokens):
            raise ValueError("incomplete expression")
        need += ARITY[tokens[j]] - 1
        j += 1
    return j


def is_complete(tokens) -> bool:
    try:
        return len(tokens) > 0 and subtree_end(tokens, 0) == len(tokens)
    except (ValueError, KeyError):
        return False


_COMPILED: dict[tuple, object] = {}


@dataclass(frozen=True)
class Expr:
    tokens: tuple[str, ...]

    @staticmethod
    def parse(s: str) -> "Expr":
        e = Expr(tuple(s.split()))
        if not is_complete(e.tokens):
            raise ValueError(f"not a complete prefix expression: {s}")
        return e

    def __str__(self) -> str:
        return " ".join(self.tokens)

    @property
    def n_consts(self) -> int:
        return sum(t == CONST for t in self.tokens)

    @property
    def variables(self) -> set[str]:
        return {t for t in self.tokens if t in VARS}

    def _src(self) -> str:
        k = 0

        def rec(i):
            nonlocal k
            t = self.tokens[i]
            if t == CONST:
                k += 1
                return f"c[{k - 1}]", i + 1
            if t in VARS:
                return f"X[{t[1]}]", i + 1
            if t in INTS:
                return f"{float(t)}", i + 1
            if ARITY[t] == 1:
                a, j = rec(i + 1)
                return f"{_NP[t]}({a})", j
            a, j = rec(i + 1)
            b, j2 = rec(j)
            return f"{_NP[t]}({a},{b})", j2

        return rec(0)[0]

    def fn(self):
        f = _COMPILED.get(self.tokens)
        if f is None:
            f = eval(f"lambda X, c: {self._src()}", {"np": np, "_cube": _cube})  # noqa: S307 - own DSL only
            _COMPILED[self.tokens] = f
        return f

    def __call__(self, X: np.ndarray, consts) -> np.ndarray:
        with np.errstate(all="ignore"):
            y = self.fn()(X, np.asarray(consts, dtype=np.float64))
        return np.broadcast_to(np.asarray(y, dtype=np.float64), X.shape[1:]).copy()

    def infix(self, consts=None, names: dict[str, str] | None = None, digits: int = 4) -> str:
        names = names or {}
        consts = list(consts) if consts is not None else None
        k = 0

        def fmt(v):
            fr = Fraction(v).limit_denominator(12)
            if abs(float(fr) - v) < 1e-12:
                return str(fr) if fr.denominator == 1 else f"({fr})"
            return f"{v:.{digits}g}"

        def rec(i):
            nonlocal k
            t = self.tokens[i]
            if t == CONST:
                k += 1
                return (fmt(consts[k - 1]) if consts is not None else "C"), i + 1
            if t in VARS:
                return names.get(t, t), i + 1
            if t in INTS:
                return t, i + 1
            if ARITY[t] == 1:
                a, j = rec(i + 1)
                return {"neg": f"-({a})", "inv": f"1/({a})", "sq": f"({a})^2", "cube": f"({a})^3"}.get(t, f"{t}({a})"), j
            a, j = rec(i + 1)
            b, j2 = rec(j)
            return f"({a} {_INFIX[t]} {b})", j2

        return rec(0)[0]


# --------------------------------------------------------------------------- fitting
@dataclass
class Law:
    expr: Expr
    consts: np.ndarray
    fixed: np.ndarray          # bool mask: constant snapped to a simple number
    chi2: float
    n: int
    target: str = "y"          # 'y' or '1/y' (representation the law was found in)
    const_sd: np.ndarray | None = None  # standard errors of the constants (from the fit Jacobian)

    @property
    def mdl(self) -> float:
        return mdl_bits(self)

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.expr(X, self.consts)
        if self.target == "1/y":
            with np.errstate(all="ignore"):
                p = 1.0 / p
        return p

    def describe(self, names: dict[str, str] | None = None) -> str:
        lhs = "y" if self.target == "y" else "1/y"
        return f"{lhs} = {self.expr.infix(self.consts, names)}"


def const_bits(value: float, fixed: bool, n: int, sd: float | None = None) -> float:
    """Bits to state a constant.

    Snapped simple number: its rank in the simple-number list.
    Free real: it must be written to the precision the data pin it to (its standard
    error), so cost ~ log2(|value| / sd) + 1. A sloppy 1.4985 +- 0.0014 costs ~11 bits;
    the exact 3/2 costs ~5. Without a standard error, fall back to 0.5*log2(n) + 1.
    """
    if fixed:
        fr = Fraction(value).limit_denominator(12)
        return math.log2(SIMPLE_RANK.get(fr, len(SIMPLE)) + 2) + 1
    if sd is None or not np.isfinite(sd):
        return 0.5 * math.log2(max(n, 2)) + 1
    delta = max(float(sd), 1e-9 * max(1.0, abs(value)))
    return math.log2(1.0 + abs(value) / delta) + 1.0


def mdl_bits(law: Law) -> float:
    if not np.isfinite(law.chi2):
        return float("inf")
    struct = len(law.expr.tokens) * BITS_PER_TOKEN + 1.0  # +1: which representation (y or 1/y)
    sds = law.const_sd if law.const_sd is not None else [None] * len(law.consts)
    consts = sum(const_bits(v, f, law.n, sd) for v, f, sd in zip(law.consts, law.fixed, sds))
    return struct + consts + law.chi2 / (2 * math.log(2))


def _chi2(expr: Expr, X, y, sigma, c) -> float:
    pred = expr(X, c)
    if not np.all(np.isfinite(pred)):
        return float("inf")
    r = (pred - y) / sigma
    return float(np.dot(r, r))


def fit_constants(expr: Expr, X: np.ndarray, y: np.ndarray, sigma: np.ndarray, restarts: int = 5,
                  rng: np.random.Generator | None = None, fixed: dict[int, float] | None = None,
                  init: np.ndarray | None = None, return_sd: bool = False):
    """Least-squares fit of the free constants (Levenberg-Marquardt with restarts).

    Returns (consts, chi2) or, with return_sd, (consts, chi2, standard_errors).
    """
    from scipy.optimize import least_squares

    rng = rng or np.random.default_rng(0)
    k = expr.n_consts
    fixed = fixed or {}
    free = [i for i in range(k) if i not in fixed]
    base = np.zeros(k)
    for i, v in fixed.items():
        base[i] = v
    if not free:
        ch = _chi2(expr, X, y, sigma, base)
        return (base, ch, np.zeros(k)) if return_sd else (base, ch)

    def full(theta):
        c = base.copy()
        c[free] = theta
        return c

    def resid(theta):
        pred = expr(X, full(theta))
        r = (pred - y) / sigma
        return np.where(np.isfinite(r), r, 1e6)

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    starts = [np.ones(len(free)), -np.ones(len(free))]
    if init is not None:
        starts.insert(0, np.asarray(init, dtype=np.float64)[free])
    for _ in range(max(0, restarts - len(starts))):
        starts.append(rng.choice([-1, 1], len(free)) * np.exp(rng.normal(0, 1.5, len(free))))
    best_c, best, best_jac = base, float("inf"), None
    for s0 in starts:
        try:
            r = least_squares(resid, s0, method="lm" if len(y) >= len(free) else "trf", max_nfev=60 * len(free) + 40)
        except Exception:  # noqa: BLE001 - numerical failure is just a bad hypothesis
            continue
        c = full(r.x)
        ch = _chi2(expr, X, y, sigma, c)
        if ch < best:
            best, best_c, best_jac = ch, c, r.jac
    if not return_sd:
        return best_c, best
    sd = np.zeros(k)
    sd_free = np.full(len(free), np.inf)
    if best_jac is not None and np.all(np.isfinite(best_jac)):
        with np.errstate(all="ignore"):
            jtj = best_jac.T @ best_jac
        # A huge Jacobian overflows J^T J to inf/nan, and LAPACK's SVD can loop forever on such input.
        if np.all(np.isfinite(jtj)) and np.abs(jtj).max() < 1e150:
            try:
                cov = np.linalg.pinv(jtj)
                sd_free = np.sqrt(np.clip(np.diag(cov), 0, None))
            except np.linalg.LinAlgError:
                pass
    sd[free] = np.where(sd_free > 0, sd_free, np.inf)
    return best_c, best, sd


def snap_constants(law: Law, X, y, sigma, rel_tol: float = 0.06) -> Law:
    """Greedily replace fitted constants by simple fractions when MDL improves."""
    best = law
    for i in range(law.expr.n_consts):
        if best.fixed[i]:
            continue
        v = best.consts[i]
        cands = sorted(SIMPLE, key=lambda f: abs(float(f) - v))[:2]
        for f in cands:
            fv = float(f)
            if abs(fv - v) > rel_tol * max(1.0, abs(v)):
                continue
            fixed = {j: best.consts[j] for j in range(law.expr.n_consts) if best.fixed[j]}
            fixed[i] = fv
            c, ch, sd = fit_constants(best.expr, X, y, sigma, restarts=2, fixed=fixed, init=best.consts, return_sd=True)
            mask = best.fixed.copy()
            mask[i] = True
            trial = Law(best.expr, c, mask, ch, best.n, best.target, sd)
            if trial.mdl < best.mdl:
                best = trial
                break
    return best


def fit_law(expr: Expr, X: np.ndarray, y: np.ndarray, sigma: np.ndarray, target: str = "y",
            rng: np.random.Generator | None = None, snap: bool = True, init: np.ndarray | None = None) -> Law:
    if expr.n_consts > max(1, len(y) - 2):  # more constants than the data can pin down
        return Law(expr, np.ones(expr.n_consts), np.zeros(expr.n_consts, bool), float("inf"), len(y), target)
    if target == "1/y":
        y, sigma = 1.0 / y, sigma / (y * y)
    if init is not None and len(init) != expr.n_consts:
        init = None
    c, ch, sd = fit_constants(expr, X, y, sigma, rng=rng, init=init, return_sd=True)
    law = Law(expr, c, np.zeros(expr.n_consts, dtype=bool), ch, len(y), target, sd)
    if snap and np.isfinite(ch) and expr.n_consts:
        law = snap_constants(law, X, y, sigma)
    return law


# --------------------------------------------------------------------------- generation
_CONST_ONLY_OK = {"inv", "neg", "sq", "sqrt"}  # unary ops that may act on an integer literal


def canonical_ok(tokens: tuple[str, ...]) -> bool:
    """Reject redundant forms that only waste search budget."""
    if not any(t in VARS for t in tokens):
        return False
    pairs = {("exp", "log"), ("log", "exp"), ("neg", "neg"), ("inv", "inv"), ("sqrt", "sq"), ("sq", "sqrt"),
             ("exp", "exp"), ("log", "log")}
    for i, t in enumerate(tokens):
        if ARITY[t] == 0:
            continue
        end = subtree_end(tokens, i)
        sub = tokens[i:end]
        if not any(s in VARS for s in sub):
            # constant subtree: allow C alone (not here: arity>0) or op(int)/op(int,int) with no C
            if CONST in sub or len(sub) > 3 or (ARITY[t] == 1 and t not in _CONST_ONLY_OK):
                return False
        if ARITY[t] == 1 and i + 1 < len(tokens) and (t, tokens[i + 1]) in pairs:
            return False
        if t in ("exp", "sin", "cos") and any(s in ("exp", "sin", "cos") for s in sub[1:]):
            return False
    return True


def random_expr(rng: random.Random, n_vars: int, max_len: int = 14, max_depth: int = 5,
                p_unary: float = 0.35, p_var: float = 0.5, p_const: float = 0.35,
                leaf_base: float = 0.25, leaf_slope: float = 0.17) -> Expr:
    """Occam-prior grammar sample: uniform over operators within each arity class."""
    vars_ = VARS[:n_vars]
    for _ in range(200):
        out: list[str] = []

        def grow(depth: int) -> None:
            if len(out) > max_len:
                raise ValueError
            p_leaf = min(0.95, leaf_base + leaf_slope * depth)
            if depth >= max_depth or (depth > 0 and rng.random() < p_leaf):
                r = rng.random()
                if r < p_var:
                    out.append(rng.choice(vars_))
                elif r < p_var + p_const:
                    out.append(CONST)
                else:
                    out.append(rng.choice(INTS))
                return
            if rng.random() < p_unary:
                out.append(rng.choice(UNARY))
                grow(depth + 1)
            else:
                out.append(rng.choice(BINARY))
                grow(depth + 1)
                grow(depth + 1)

        try:
            grow(0)
        except ValueError:
            continue
        toks = tuple(out)
        if len(toks) <= max_len and canonical_ok(toks):
            return Expr(toks)
    return Expr((CONST, "mul", vars_[0])[1:] if False else ("mul", CONST, vars_[0]))


def mutate(expr: Expr, rng: random.Random, n_vars: int, max_len: int = 18) -> Expr:
    """One random edit: subtree regrowth, operator swap, wrapping or unwrapping."""
    toks = list(expr.tokens)
    for _ in range(50):
        i = rng.randrange(len(toks))
        end = subtree_end(toks, i)
        kind = rng.random()
        if kind < 0.35:
            new = list(random_expr(rng, n_vars, max_len=6, max_depth=2).tokens)
            cand = toks[:i] + new + toks[end:]
        elif kind < 0.6:
            t = toks[i]
            pool = BINARY if ARITY[t] == 2 else UNARY if ARITY[t] == 1 else LEAVES[: n_vars] + INTS + (CONST,)
            cand = toks[:i] + [rng.choice(pool)] + toks[i + 1:]
        elif kind < 0.8:
            sub = toks[i:end]
            wrap = rng.choice([["mul", CONST], ["add", CONST], ["pow", None], [rng.choice(UNARY)], ["sub", None]])
            if wrap[0] == "pow":
                cand = toks[:i] + ["pow"] + sub + [CONST] + toks[end:]
            elif wrap[0] == "sub":
                cand = toks[:i] + ["sub"] + sub + [rng.choice(("1", CONST))] + toks[end:]
            elif len(wrap) == 2:
                cand = toks[:i] + wrap + sub + toks[end:]
            else:
                cand = toks[:i] + wrap + sub + toks[end:]
        else:
            if ARITY[toks[i]] == 0:
                continue
            c1 = i + 1
            c_end = subtree_end(toks, c1)
            if ARITY[toks[i]] == 2 and rng.random() < 0.5:
                c1, c_end = c_end, subtree_end(toks, c_end)
            cand = toks[:i] + toks[c1:c_end] + toks[end:]
        cand_t = tuple(cand)
        if 0 < len(cand_t) <= max_len and is_complete(cand_t) and canonical_ok(cand_t):
            return Expr(cand_t)
    return expr


# --------------------------------------------------------------------------- promotion
def literal_to_constant(law: Law, pos: int) -> Law:
    """Turn the integer literal at token `pos` into a fixed constant (same value)."""
    toks = list(law.expr.tokens)
    assert toks[pos] in INTS
    k = sum(t == CONST for t in toks[:pos])
    val = float(toks[pos])
    toks[pos] = CONST
    consts = np.insert(law.consts.astype(np.float64), k, val)
    fixed = np.insert(law.fixed.astype(bool), k, True)
    sd = None if law.const_sd is None else np.insert(law.const_sd.astype(np.float64), k, 0.0)
    return Law(Expr(tuple(toks)), consts, fixed, law.chi2, law.n, law.target, sd)


def promote_integers(law: Law, values=(1, 2, 3, 4, 5)) -> list[tuple[int, float, float, Law]]:
    """Variants of a law where an integer (literal or snapped) is swapped for another.

    Returns [(position, old_value, new_value, law_variant)]. A 4 that may be 2^2 is
    promoted through squares (1, 9, 16, 25); any other integer through `values`.
    """
    cands: list[tuple[int, Law, int]] = []
    for pos, t in enumerate(law.expr.tokens):
        if t in INTS:
            lw = literal_to_constant(law, pos)
            cands.append((pos, lw, sum(x == CONST for x in law.expr.tokens[:pos])))
    for i, (v, f) in enumerate(zip(law.consts, law.fixed)):
        if f:
            cands.append((-1 - i, law, i))
    out = []
    for pos, lw, ci in cands:
        v = lw.consts[ci]
        if abs(v - round(v)) > 1e-9 or round(v) == 0:
            continue
        iv = int(round(v))
        root = int(round(math.sqrt(abs(iv))))
        ladder = [s * s for s in values] if root * root == abs(iv) and abs(iv) > 1 else list(values)
        for nv in ladder:
            if nv == abs(iv):
                continue
            c = lw.consts.copy()
            c[ci] = math.copysign(nv, iv)
            out.append((pos, float(iv), float(c[ci]), Law(lw.expr, c, lw.fixed.copy(), float("nan"), lw.n, lw.target,
                                                          lw.const_sd)))
    return out
