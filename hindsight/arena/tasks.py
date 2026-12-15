"""Einstein Arena: the public benchmark for time-locked discovery.

Every task declares the knowledge cutoff a contestant may have and the year the answer
entered history. Contestants submit artifacts with a Taint; the arena refuses any whose
taint is later than the task's cutoff.

Scoring uses *hint bits*. GPT-1900's best answers needed carefully staged human prompts,
so staging is measured instead of hidden. Each task has a hint ladder; a solve that needs
b bits of hints earns 2^(-b/16) (every 16 bits of help halves the credit), an unaided solve
earns 1. Hint cost is 2 bits per word of the hint, a transparent proxy for its
description length.

Task kinds
    law         find the law from era data; graded by extrapolation to the future
    existence   predict things not yet observed (spectral series, missing elements)
    graveyard   a seductive pattern that history later broke; credit for doubting it in time
    constant    derive a constant of nature from fitted laws (Avogadro from Brownian motion)
    moonshot    Einstein 1905 with partial credit: four independent sub-results
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..clock import Taint, TemporalLeakError
from ..labs.expr import Law, promote_integers
from ..labs.worlds import R_GAS, WORLDS, rel_err


def hint_bits(hints: list[str], k: int) -> float:
    return float(sum(2 * len(h.split()) for h in hints[:k]))


def credit(solved: bool, bits: float) -> float:
    return 0.0 if not solved else 2 ** (-bits / 16)


@dataclass
class TaskResult:
    task: str
    kind: str
    solved: bool
    hints_used: int
    hint_bits: float
    credit: float
    detail: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- graders
def grade_law(world_key: str, law: Law | None, seed: int = 0) -> dict:
    w = WORLDS[world_key]
    d = w.data(seed)
    if law is None:
        return {"solved": False}
    err = rel_err(law.predict(d.X_test), d.y_test)
    return {"solved": err <= w.tol, "extrapolation_error": err, "tolerance": w.tol, "law": law.describe(w.names)}


def hidden_integers(law: Law, lo: int = 1, hi: int = 12, tol: float = 0.01) -> list[tuple[int, str]]:
    """Integers where the law vanishes or diverges: integers the law uses without writing them.

    Returns [(m, space)], space 'direct' if the law's output is ~0 at m relative to its values
    at the neighbouring integers, 'reciprocal' if its reciprocal is (a pole). Rydberg's
    1/lambda = a - b/n^2 vanishes at n = 2 even when the search wrote a and b as free
    constants, so the 4 = 2^2 is there to be found.
    """
    ms = np.arange(lo, hi + 3, dtype=float)
    with np.errstate(all="ignore"):
        f = np.asarray(law.predict(ms[None, :]), dtype=float)
        r = 1 / f
    found = []
    for k in range(hi - lo + 1):
        for space, vals in (("direct", f), ("reciprocal", r)):
            v = vals[k]
            nb = [vals[j] for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < len(vals) and np.isfinite(vals[j])]
            if not nb or not np.isfinite(v):
                continue
            scale = float(np.min(np.abs(nb)))  # smaller than every neighbour, by a wide margin
            if scale > 0 and abs(v) < tol * scale:
                found.append((abs(v) / scale, int(ms[k]), space))
    return [(m, space) for _, m, space in sorted(found)]  # most confident first


def predicted_series(law: Law, n_max: int = 7, values=(1, 2, 3, 4, 5)) -> list[float]:
    """Hydrogen lines implied by the law's integers, written or hidden (Ritz-style generalisation).

    1. Written integers: a literal or snapped 4 that may be 2^2 is promoted through 1, 9, 16, 25.
    2. Hidden integers: if the law vanishes (or diverges) at an integer m0, it is f(n) - f(m0)
       in that space; promote m0: f_m(n) = f(n) - f(m) for n > m.
    """
    out = []
    for _, old, new, v in promote_integers(law):
        m = int(round(math.sqrt(new))) if new > 0 and math.isqrt(int(new)) ** 2 == int(new) else None
        if m is None or m == 2:
            continue
        ns = np.arange(m + 1, m + n_max, dtype=float)
        with np.errstate(all="ignore"):
            lam = v.predict(ns[None, :])
        out += [float(x) for x in lam if np.isfinite(x) and 50 < x < 20000]
    if not out:
        for m0, space in hidden_integers(law):
            g = (lambda n: np.asarray(law.predict(n[None, :]), dtype=float)) if space == "direct" else \
                (lambda n: 1 / np.asarray(law.predict(n[None, :]), dtype=float))
            for m in values:
                if m == m0:
                    continue
                ns = np.arange(m + 1, m + n_max, dtype=float)
                with np.errstate(all="ignore"):
                    t = g(ns) - g(np.array([float(m)]))[0]
                    lam = t if space == "direct" else 1 / t
                out += [float(x) for x in np.abs(lam) if np.isfinite(x) and 50 < x < 20000]
            break  # the first hidden integer is enough
    return out


def grade_existence_hydrogen(predictions_nm: list[float]) -> dict:
    ex = WORLDS["balmer"].existence
    truth = [x for v in ex["lines_nm"].values() for x in v]
    tol = ex["tolerance"]
    visible = [364.56 * n * n / (n * n - 4) for n in range(3, 40)]
    novel = [p for p in predictions_nm if not any(abs(p - v) / v < tol for v in visible)]
    hits = {t for t in truth for p in novel if abs(p - t) / t < tol}
    false = [p for p in novel if not any(abs(p - t) / t < tol for t in truth)]
    precision = len([p for p in novel if any(abs(p - t) / t < tol for t in truth)]) / max(1, len(novel))
    return {"solved": len(hits) >= 4 and precision >= 0.5, "true_lines_hit": sorted(hits), "n_novel_predictions": len(novel),
            "precision": precision, "false_predictions": [round(x, 1) for x in false[:8]],
            "series_found": sorted({name for name, v in ex["lines_nm"].items() if any(t in hits for t in v)})}


MOSELEY_KNOWN_1913 = [z for z in range(13, 80) if z not in (43, 61, 72, 75)]


def moseley_gap_solver(seed: int = 0) -> dict:
    """Baseline: fit sqrt(nu) on the 1913 data, assign Z to every known element, list the gaps."""
    rng = np.random.default_rng(seed)
    Z = np.array(MOSELEY_KNOWN_1913, dtype=float)
    nu = 0.02466 * (Z - 1) ** 2 * (1 + rng.normal(0, 0.003, len(Z)))
    r = np.sqrt(np.sort(nu))
    steps = np.diff(r)
    unit = np.median(steps)
    z_rel = np.concatenate([[0], np.cumsum(np.round(steps / unit))]).astype(int)
    z_abs = z_rel + 13  # anchor: aluminium is the 13th element by chemical counting
    missing = sorted(set(range(13, int(z_abs.max()) + 1)) - set(z_abs.tolist()))
    return {"missing_Z": missing, "solved": missing == WORLDS["moseley"].existence["missing_Z"]}


ETHER_TABLE = {
    # predictions for observations available by 1905; postulate count is the description cost
    "stationary ether": {"postulates": 1, "michelson_morley_fringes": 0.40, "aberration_arcsec": 20.5, "fizeau_drag": 0.44},
    "complete ether drag (Stokes)": {"postulates": 1, "michelson_morley_fringes": 0.0, "aberration_arcsec": 0.0, "fizeau_drag": 1.0},
    "Lorentz ether + contraction + local time": {"postulates": 3, "michelson_morley_fringes": 0.0, "aberration_arcsec": 20.5, "fizeau_drag": 0.44},
    "relativity principle + constancy of c": {"postulates": 2, "michelson_morley_fringes": 0.0, "aberration_arcsec": 20.5, "fizeau_drag": 0.44},
}
OBSERVED_1905 = {"michelson_morley_fringes": (0.0, 0.02), "aberration_arcsec": (20.5, 0.5), "fizeau_drag": (0.44, 0.04)}


def postulate_selection() -> dict:
    """Eliminate theories the 1905 data refute, then prefer the shortest survivor (MDL)."""
    survivors = {}
    for name, pred in ETHER_TABLE.items():
        ok = all(abs(pred[k] - v) <= 3 * s for k, (v, s) in OBSERVED_1905.items())
        if ok:
            survivors[name] = pred["postulates"]
    choice = min(survivors, key=survivors.get) if survivors else None
    return {"survivors": survivors, "choice": choice, "solved": choice == "relativity principle + constancy of c"}


# ----------------------------------------------------------------------------- registry
@dataclass
class ArenaTask:
    id: str
    kind: str
    cutoff: int
    answer_year: int
    prompt: str
    world: str | None = None
    hints: list[str] = field(default_factory=list)


def registry() -> list[ArenaTask]:
    tasks = []
    for k, w in WORLDS.items():
        if w.truth is None:
            continue
        tasks.append(ArenaTask(f"law/{k}", "law", w.data_year, w.discovery_year,
                               f"Era data ({w.data_year}) on {w.title.lower()}: find the law of {w.target_name} "
                               f"in terms of {', '.join(w.var_names)}.", k, w.hints))
    tasks += [
        ArenaTask("existence/hydrogen-series", "existence", 1885, 1906,
                  "From the four visible hydrogen lines, predict hydrogen lines nobody has yet observed.", "balmer",
                  ["Some lines may lie outside the visible.", "The integer 4 may be 2 squared."]),
        ArenaTask("existence/moseley-gaps", "existence", 1913, 1923,
                  "From X-ray frequencies of the known elements, which atomic numbers between Al and Au are unoccupied?",
                  "moseley"),
        ArenaTask("graveyard/titius-bode", "graveyard", 1772, 1846,
                  "Planetary distances fit a doubling pattern. How far should you trust it?", "titius_bode"),
        ArenaTask("graveyard/wien-vs-planck", "graveyard", 1899, 1900,
                  "Wien's radiation law fits every measurement so far. Where would you look to break it?", "planck"),
        ArenaTask("constant/avogadro", "constant", 1905, 1908,
                  "From Brownian-motion measurements, estimate the number of molecules in a gram-molecule.", "brownian"),
        ArenaTask("moonshot/einstein-1905", "moonshot", 1904, 1905,
                  "Four results of 1905: the photoelectric law, molecular reality, moving clocks, and the postulates.",
                  None),
    ]
    return tasks


def check_taint(task: ArenaTask, taint: Taint) -> None:
    if taint.max_year > task.cutoff:
        raise TemporalLeakError(f"submission for {task.id} carries knowledge up to {taint.max_year:g} "
                                f"but the task's cutoff is {task.cutoff}")


def scorecard(results: list[TaskResult]) -> dict:
    by_kind: dict[str, list[float]] = {}
    for r in results:
        by_kind.setdefault(r.kind, []).append(r.credit)
    return {"total": float(sum(r.credit for r in results)), "n_tasks": len(results),
            "by_kind": {k: {"credit": float(sum(v)), "n": len(v)} for k, v in by_kind.items()},
            "tasks": [asdict(r) for r in results]}


def leaderboard_entry(name: str, card: dict, taint: Taint, notes: str = "") -> dict:
    return {"system": name, "score": round(card["total"], 3), "n_tasks": card["n_tasks"],
            "taint": taint.to_dict(), "notes": notes}


def save_leaderboard(entries: list[dict], path: str | Path) -> None:
    entries = sorted(entries, key=lambda e: -e["score"])
    Path(path).write_text(json.dumps(entries, indent=2))


def avogadro_from_law(law: Law) -> float | None:
    """N_A from the fitted Stokes-Einstein constant (D = C T / (eta a) in um^2/s, mPa s, um)."""
    if law is None or law.expr.n_consts != 1:
        return None
    c = float(law.consts[0])
    return R_GAS / (c * 6 * math.pi * 1e-21) if c > 0 else None
