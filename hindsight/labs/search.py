"""Law search: propose, fit, snap, select by MDL, evolve, grade on the future.

Selection only ever sees the era's data (minimum description length). The Era Lab's
extrapolation set grades the selected law, the way later instruments graded history.
`first_success` is the number of hypotheses evaluated before the MDL-selected law first
passed that test: samples-to-discovery, the metric a cheap proposer must drive down.

Republic of Letters: optional islands with different scientific temperaments explore
in parallel and trade their best laws each round:
    empiricist  prefers polynomial-like forms (few transcendental functions)
    theorist    prefers powers, exponentials and ratios
    contrarian  breeds from parents unlike the current consensus law
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .expr import Expr, Law, fit_law, mutate, random_expr

TEMPERAMENTS = {
    "empiricist": dict(p_unary=0.12),
    "theorist": dict(p_unary=0.5),
    "contrarian": dict(p_unary=0.35),
}


@dataclass
class TracePoint:
    n: int
    mdl: float
    law: str


@dataclass
class SearchResult:
    best: Law
    top: list[Law]
    trace: list[TracePoint]
    n_evaluated: int
    first_success: int | None
    final_success: bool
    wall_s: float
    origin: dict = field(default_factory=dict)


def _token_distance(a: Expr, b: Expr) -> float:
    sa, sb = set(a.tokens), set(b.tokens)
    return 1 - len(sa & sb) / max(1, len(sa | sb))


def discover(X: np.ndarray, y: np.ndarray, sigma: np.ndarray, budget: int = 400, proposer=None,
             targets: tuple[str, ...] = ("y", "1/y"), seed: int = 0, evolve_frac: float = 0.5,
             success: Callable[[Law], bool] | None = None, max_len: int = 16, temperature: float = 1.0,
             islands: tuple[str, ...] | None = None) -> SearchResult:
    t0 = time.time()
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    n_vars = X.shape[0]
    seen: set = set()
    pool: list[Law] = []
    trace: list[TracePoint] = []
    state = {"best": None, "first": None}
    origin: dict[str, str] = {}

    def consider(expr: Expr, target: str, tag: str) -> None:
        key = (expr.tokens, target)
        if key in seen or len(seen) >= budget:
            return
        seen.add(key)
        if target == "1/y" and np.any(y == 0):
            return
        law = fit_law(expr, X, y, sigma, target=target, rng=nprng)
        if not np.isfinite(law.mdl):
            return
        pool.append(law)
        origin[str(law.expr) + "|" + target] = tag
        b = state["best"]
        if b is None or law.mdl < b.mdl:
            state["best"] = law
            trace.append(TracePoint(len(seen), law.mdl, law.describe()))
            if success is not None and state["first"] is None and success(law):
                state["first"] = len(seen)

    n_prop = int(budget * (1 - evolve_frac))
    per_t = max(1, n_prop // len(targets))
    for t in targets:
        yy = y if t == "y" else 1.0 / y
        if proposer is not None:
            exprs = proposer.propose(X, yy, k=per_t, temperature=temperature, seed=seed + (t == "1/y"))
            tag = "proposer"
        else:
            exprs = [random_expr(rng, n_vars, max_len=12) for _ in range(per_t)]
            tag = "grammar"
        for e in exprs:
            consider(e, t, tag)

    temps = list(islands) if islands else [None]
    stall = 0
    while len(seen) < budget and pool and stall < 50 * budget:
        before = len(seen)
        for temp in temps:
            ranked = sorted(pool, key=lambda l: l.mdl)
            parents = ranked[:8]
            if temp == "contrarian" and state["best"] is not None:
                parents = sorted(ranked[:40], key=lambda l: -_token_distance(l.expr, state["best"].expr))[:8]
            p = rng.choice(parents)
            if temp in TEMPERAMENTS and rng.random() < 0.3:
                child = random_expr(rng, n_vars, max_len=12, **TEMPERAMENTS[temp])
            else:
                child = mutate(p.expr, rng, n_vars, max_len)
            consider(child, p.target, f"evolve:{temp or 'single'}")
        stall = stall + 1 if len(seen) == before else 0

    best = state["best"]
    top = sorted(pool, key=lambda l: l.mdl)[:10]
    return SearchResult(best=best, top=top, trace=trace, n_evaluated=len(seen), first_success=state["first"],
                        final_success=bool(success(best)) if (success and best is not None) else False,
                        wall_s=time.time() - t0, origin=origin)
