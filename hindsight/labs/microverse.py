"""Microverse Gym: infinitely many universes with made-up physics.

The historical record is finite and every page of it is a contamination risk. The
*skill* of discovery (find the law, snap the constant, distrust the pretty pattern,
extrapolate) can be learned somewhere with neither problem: universes whose laws we
invent. Each microverse has its own law, its own instruments (noise, reachable range)
and a held-out 'future' range for extrapolation. No human text, so nothing to leak.

The real eras then become the exam, not the training ground.

Pre-registered prior. The law generator is a complexity-only grammar (uniform over
operators within each arity class, geometric depth). It is fixed in code and fingerprinted
(PRIOR_SIGNATURE) so that anyone can check it was not tuned toward the historical laws
it will be tested on. The report also compares historical laws against random laws of
equal length: if history were much 'easier' than chance, the prior would be suspect.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

import numpy as np

from .expr import CONST, SIMPLE, Expr, random_expr

PRIOR = {"grammar": "uniform-within-arity", "length": "uniform over [2, 13] by rejection", "p_unary": 0.35,
         "p_var": 0.5, "p_const": 0.35, "max_len": 13, "max_depth": 6, "leaf_base": 0.1, "leaf_slope": 0.12,
         "simple_const_frac": 0.4, "log10_const_range": [-1.5, 1.5], "noise_log10": [-3, -1.3],
         "integer_var_frac": 0.25, "n_vars": [1, 2], "n_points": 24}
PRIOR_SIGNATURE = hashlib.sha256(json.dumps(PRIOR, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class Universe:
    expr: Expr
    consts: np.ndarray
    X: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    noise: float
    integer_vars: tuple[bool, ...]


def _sample_consts(k: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(k)
    for i in range(k):
        if rng.random() < PRIOR["simple_const_frac"]:
            out[i] = float(SIMPLE[rng.integers(0, 24)])
        else:
            lo, hi = PRIOR["log10_const_range"]
            out[i] = rng.choice([-1, 1]) * 10 ** rng.uniform(lo, hi)
    return out


def _sample_X(n_vars: int, n: int, rng: np.random.Generator, integer: tuple[bool, ...], extrap: bool = False):
    cols, cols_t = [], []
    for j in range(n_vars):
        if integer[j]:
            lo = int(rng.integers(1, 4))
            hi = lo + int(rng.integers(3, 8))
            cols.append(rng.integers(lo, hi + 1, n).astype(float))
            cols_t.append(rng.integers(hi + 1, hi + 6, max(4, n // 4)).astype(float))
        else:
            lo = 10 ** rng.uniform(-1, 1)
            hi = lo * 10 ** rng.uniform(0.3, 1.0)
            cols.append(rng.uniform(lo, hi, n))
            cols_t.append(np.concatenate([rng.uniform(hi * 1.3, hi * 2.5, max(2, n // 8)),
                                          rng.uniform(lo / 2.5, lo / 1.3, max(2, n // 8))]))
    m = min(len(c) for c in cols_t)
    return np.stack(cols), np.stack([c[:m] for c in cols_t])


def sample_universe(rng: random.Random, nprng: np.random.Generator, tries: int = 30) -> Universe | None:
    target_len = rng.randint(2, PRIOR["max_len"])
    for _ in range(tries * 20):
        n_vars = int(nprng.choice(PRIOR["n_vars"]))
        expr = random_expr(rng, n_vars, max_len=PRIOR["max_len"], max_depth=PRIOR["max_depth"],
                           p_unary=PRIOR["p_unary"], p_var=PRIOR["p_var"], p_const=PRIOR["p_const"],
                           leaf_base=PRIOR["leaf_base"], leaf_slope=PRIOR["leaf_slope"])
        if len(expr.tokens) != target_len or len(expr.variables) < n_vars:
            continue
        consts = _sample_consts(expr.n_consts, nprng)
        integer = tuple(bool(nprng.random() < PRIOR["integer_var_frac"]) for _ in range(n_vars))
        X, Xt = _sample_X(n_vars, PRIOR["n_points"], nprng, integer)
        y, yt = expr(X, consts), expr(Xt, consts)
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(yt))):
            continue
        ay = np.abs(y)
        if ay.max() > 1e6 or ay.max() < 1e-4 or np.std(y) < 1e-3 * (np.abs(np.mean(y)) + 1e-9):
            continue
        noise = 10 ** nprng.uniform(*PRIOR["noise_log10"])
        sigma = noise * np.maximum(ay, 1e-3 * ay.max())
        return Universe(expr, consts, X, y + nprng.normal(0, 1, len(y)) * sigma, sigma, Xt, yt, noise, integer)
    return None


def generate_dataset(n: int, seed: int = 0) -> list[Universe]:
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    out = []
    while len(out) < n:
        u = sample_universe(rng, nprng)
        if u is not None:
            out.append(u)
    return out


def complexity_matched_controls(length: int, n_vars: int, k: int, seed: int = 0) -> list[Universe]:
    """Random universes whose law has exactly `length` tokens (the 'is history easy?' control)."""
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    out = []
    guard = 0
    while len(out) < k and guard < 200_000:
        guard += 1
        u = sample_universe(rng, nprng)
        if u is not None and len(u.expr.tokens) == length and len(u.expr.variables) == n_vars:
            out.append(u)
    return out
