"""Lie algebras given by structure constants: equivariant brackets, the Jacobi identity, deformations.

A bracket on a basis e_0 .. e_{n-1} is an array C with [e_a, e_b] = sum_c C[a, b, c] e_c. A `Space`
fixes the basis, a subalgebra h whose brackets are held fixed (the rotations), and a few diagonal
automorphisms (parity, time reversal). From that alone this module finds every bracket compatible
with the symmetries, solves the Jacobi identity over them, and measures how many independent ways a
given algebra can be deformed: the dimension of the invariant part of H^2(g, g) relative to h.

Nothing here knows any physics. The same code runs on the Euclidean plane and on spacetime.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import sympy as sp


def eps3(i: int, j: int, k: int) -> int:
    """Levi-Civita symbol on {0, 1, 2}."""
    return (i - j) * (j - k) * (k - i) // 2


@dataclass
class Space:
    names: list[str]
    h: list[int]                                   # indices of the subalgebra that is kept fixed
    base: dict[tuple[int, int], dict[int, int]]    # its brackets with everything: (a, b) -> {c: coeff}
    signs: dict[str, list[int]] = field(default_factory=dict)        # diagonal automorphisms
    dims: dict[int, tuple[int, int]] = field(default_factory=dict)   # (length, time) exponents

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def m(self) -> list[int]:
        return [i for i in range(self.n) if i not in self.h]

    def idx(self, name: str) -> int:
        return self.names.index(name)

    def base_tensor(self) -> np.ndarray:
        C = np.zeros((self.n, self.n, self.n), dtype=object)
        C[...] = sp.Integer(0)
        for (a, b), out in self.base.items():
            for c, v in out.items():
                C[a, b, c] = sp.Integer(v)
                C[b, a, c] = -sp.Integer(v)
        return C


def kinematical_space() -> Space:
    """Time translation H, space translations P_i, boosts K_i, rotations J_i in three dimensions.

    Rotations act as rotations: [J_i, X_j] = eps_ijk X_k for X = J, P, K and [J_i, H] = 0. Parity flips
    P and K; time reversal flips H and K. The dimensions are those of the Galilean vector fields
    H = d/dt, P_i = d/dx_i, K_i = t d/dx_i.
    """
    names = ["H", "P1", "P2", "P3", "K1", "K2", "K3", "J1", "J2", "J3"]
    P, K, J = [1, 2, 3], [4, 5, 6], [7, 8, 9]
    base: dict = {}
    for X in (J, P, K):
        for i, j, k in itertools.permutations(range(3)):
            if eps3(i, j, k):
                base.setdefault((J[i], X[j]), {})[X[k]] = eps3(i, j, k)
    signs = {"parity": [1, -1, -1, -1, -1, -1, -1, 1, 1, 1],
             "time reversal": [-1, 1, 1, 1, -1, -1, -1, 1, 1, 1]}
    dims = {0: (0, -1), **{p: (-1, 0) for p in P}, **{k: (-1, 1) for k in K}, **{j: (0, 0) for j in J}}
    return Space(names, J, base, signs, dims)


def plane_space() -> Space:
    """The Euclidean plane: one rotation J and two translations, with a reflection."""
    names = ["J", "P1", "P2"]
    base = {(0, 1): {2: 1}, (0, 2): {1: -1}}
    return Space(names, [0], base, {"reflection": [-1, 1, -1]}, {0: (0, 0), 1: (-1, 0), 2: (-1, 0)})


# ------------------------------------------------------------------------------ equivariant cochains
def _allowed(space: Space, *idx_out) -> bool:
    *ins, out = idx_out
    for s in space.signs.values():
        if int(np.prod([s[i] for i in ins])) != s[out]:
            return False
    return True


def cochains(space: Space, degree: int, use_signs: bool = True) -> list[dict]:
    """Basis of the h-equivariant, automorphism-invariant maps (degree 1: m -> g, degree 2: m^m -> g).

    Found as the null space of the equivariance conditions, over the rationals. Each basis element is
    a dict {(inputs..., output): coefficient}.
    """
    m, n, C0 = space.m, space.n, space.base_tensor()
    sp_ = space if use_signs else Space(space.names, space.h, space.base, {}, space.dims)
    if degree == 1:
        keys = [(a, c) for a in m for c in range(n) if _allowed(sp_, a, c)]
    else:
        keys = [(a, b, c) for a, b in itertools.combinations(m, 2) for c in range(n) if _allowed(sp_, a, b, c)]
    col = {k: i for i, k in enumerate(keys)}

    def var(a, b, c):  # coefficient of phi(a, b) along e_c as a (sign, column) pair, or None
        if a == b:
            return None
        s = 1
        if a > b:
            a, b, s = b, a, -1
        j = col.get((a, b, c))
        return None if j is None else (s, j)

    rows = []
    for X in space.h:
        if degree == 1:
            for a in m:
                for c in range(n):
                    row = [sp.Integer(0)] * len(keys)
                    for d in range(n):           # [X, psi(a)]
                        if C0[X, d, c] != 0 and (a, d) in col:
                            row[col[(a, d)]] += C0[X, d, c]
                    for a2 in m:                 # - psi([X, a])
                        if C0[X, a, a2] != 0 and (a2, c) in col:
                            row[col[(a2, c)]] -= C0[X, a, a2]
                    if any(r != 0 for r in row):
                        rows.append(row)
        else:
            for a, b in itertools.combinations(m, 2):
                for c in range(n):
                    row = [sp.Integer(0)] * len(keys)
                    for d in range(n):           # [X, phi(a, b)]
                        if C0[X, d, c] != 0:
                            v = var(a, b, d)
                            if v:
                                row[v[1]] += v[0] * C0[X, d, c]
                    for a2 in m:                 # - phi([X, a], b) - phi(a, [X, b])
                        if C0[X, a, a2] != 0:
                            v = var(a2, b, c)
                            if v:
                                row[v[1]] -= v[0] * C0[X, a, a2]
                        if C0[X, b, a2] != 0:
                            v = var(a, a2, c)
                            if v:
                                row[v[1]] -= v[0] * C0[X, b, a2]
                    if any(r != 0 for r in row):
                        rows.append(row)
    if not keys:
        return []
    if rows:
        null = sp.Matrix(rows).nullspace()
    else:
        null = [sp.Matrix([1 if i == j else 0 for i in range(len(keys))]) for j in range(len(keys))]
    out = []
    for vec in null:
        vec = vec / max(abs(x) for x in vec if x != 0)
        out.append({keys[i]: sp.nsimplify(vec[i]) for i in range(len(keys)) if vec[i] != 0})
    return out


def describe(space: Space, phi: dict) -> str:
    """A short name for an equivariant 2-cochain, e.g. '[H,P]->K' (vector indices dropped)."""
    def stem(i):
        return space.names[i].rstrip("0123456789")
    terms = sorted({f"[{stem(a)},{stem(b)}]->{stem(c)}" for (a, b, c) in phi})
    return " + ".join(terms)


def cochain_tensor(space: Space, phi: dict, degree: int = 2) -> np.ndarray:
    n = space.n
    if degree == 1:
        T = np.zeros((n, n), dtype=object)
        T[...] = sp.Integer(0)
        for (a, c), v in phi.items():
            T[a, c] = v
        return T
    T = np.zeros((n, n, n), dtype=object)
    T[...] = sp.Integer(0)
    for (a, b, c), v in phi.items():
        T[a, b, c] += v
        T[b, a, c] -= v
    return T


# ------------------------------------------------------------------------------ Jacobi
def jacobi(C: np.ndarray) -> list:
    """All components of the Jacobi identity for the bracket C (symbolic or numeric)."""
    n = C.shape[0]
    out = []
    for a, b, c in itertools.combinations(range(n), 3):
        for d in range(n):
            e = sum(C[a, b, k] * C[k, c, d] + C[b, c, k] * C[k, a, d] + C[c, a, k] * C[k, b, d] for k in range(n))
            out.append(sp.expand(e) if isinstance(e, sp.Basic) else e)
    return out


@dataclass
class Family:
    space: Space
    params: list[sp.Symbol]
    phis: list[dict]
    labels: list[str]
    groebner: list
    free: list[sp.Symbol]
    solved: dict

    def tensor(self, values: dict | None = None) -> np.ndarray:
        """Structure constants at a point (values for the free parameters; dependent ones follow)."""
        C = self.space.base_tensor()
        for s, phi in zip(self.params, self.phis):
            C = C + s * cochain_tensor(self.space, phi)
        C = np.vectorize(lambda e: sp.sympify(e).subs(self.solved))(C)
        if values:
            C = np.vectorize(lambda e: sp.sympify(e).subs(values))(C)
        return C


def solve_family(space: Space) -> Family:
    """Every bracket allowed by the symmetries, with the Jacobi identity solved over it.

    Parameters of brackets that land in h (the rotations) are eliminated first: they are the ones the
    Jacobi identity forces once the others are chosen.
    """
    phis = cochains(space, 2)
    labels = [describe(space, p) for p in phis]
    lands_in_h = [all(c in space.h for (_, _, c) in p) for p in phis]
    order = sorted(range(len(phis)), key=lambda i: (not lands_in_h[i], i))
    phis = [phis[i] for i in order]
    labels = [labels[i] for i in order]
    params = list(sp.symbols(f"s0:{len(phis)}"))
    C = space.base_tensor()
    for s, phi in zip(params, phis):
        C = C + s * cochain_tensor(space, phi)
    eqs = sorted({e for e in jacobi(C) if e != 0}, key=sp.default_sort_key)
    G = list(sp.groebner(eqs, *params, order="lex")) if eqs else []
    lead = set()
    solved = {}
    for g in G:
        poly = sp.Poly(g, *params)
        lm = poly.monoms(order="lex")[0]
        lv = [params[i] for i, e in enumerate(lm) if e]
        if len(lv) == 1 and poly.degree(lv[0]) == 1:
            coeff = poly.coeff_monomial(lv[0])
            if coeff.is_number:
                sol = sp.solve(g, lv[0])
                solved[lv[0]] = sol[0]
        lead.update(lv)
    free = [p for p in params if p not in solved]
    return Family(space, params, phis, labels, G, free, solved)


def jacobi_residual(C) -> float:
    vals = [abs(float(e)) for e in jacobi(np.asarray(C, dtype=float))]
    return max(vals) if vals else 0.0


# ------------------------------------------------------------------------------ deformations: H^2
def _rank(A: np.ndarray, tol: float = 1e-9) -> int:
    if A.size == 0:
        return 0
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > tol * max(1.0, s[0])).sum())


def _coboundaries(space: Space, C: np.ndarray, use_signs: bool = True) -> list[np.ndarray]:
    """d psi for a basis of equivariant 1-cochains psi: the deformations that only change the basis."""
    n, m = space.n, space.m
    out = []
    for p in cochains(space, 1, use_signs):
        psi = np.asarray(cochain_tensor(space, p, 1), dtype=float)
        T = np.zeros((n, n, n))
        for a, b in itertools.combinations(m, 2):
            v = psi[a] @ C[:, b, :] + psi[b] @ C[a, :, :] - C[a, b] @ psi
            T[a, b], T[b, a] = v, -v
        out.append(T)
    return out


def h2(space: Space, C, use_signs: bool = True) -> dict:
    """Dimension of the invariant, h-relative H^2(g, g) at the algebra C.

    Z^2: equivariant 2-cochains that solve the linearised Jacobi identity (infinitesimal deformations).
    B^2: those that only change the basis (coboundaries of equivariant 1-cochains). H^2 = Z^2 / B^2
    counts the genuinely new directions in which the algebra can be bent.
    """
    C = np.asarray(C, dtype=float)
    n = space.n
    c2 = [np.asarray(cochain_tensor(space, p), dtype=float) for p in cochains(space, 2, use_signs)]
    triples = list(itertools.combinations(range(n), 3))

    def dphi(phi):  # linearised Jacobi
        out = []
        for a, b, c in triples:
            for d in range(n):
                e = 0.0
                for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                    e += phi[x, y] @ C[:, z, d] + C[x, y] @ phi[:, z, d]
                out.append(e)
        return np.array(out)

    A = np.stack([dphi(p) for p in c2], axis=1) if c2 else np.zeros((1, 0))
    z2 = len(c2) - _rank(A)
    B = _coboundaries(space, C, use_signs)
    b2 = _rank(np.stack([b.ravel() for b in B], axis=1)) if B else 0
    worst = max((float(np.abs(dphi(b)).max()) for b in B), default=0.0)
    assert worst < 1e-8, "a coboundary failed the cocycle condition: the bracket is not a Lie algebra"
    return {"C2": len(c2), "C1": len(B), "Z2": z2, "B2": b2, "H2": z2 - b2}


def directions(F: "Family", point: dict) -> list[dict]:
    """At an algebra of the family, which free parameters bend it and which only change the basis.

    Moving one free parameter moves the dependent ones too; the tangent vector is tested against the
    coboundaries. A tangent that is not a coboundary is a genuine deformation: a jump direction."""
    space = F.space
    C = np.asarray(F.tensor(point), dtype=float)
    B = np.stack([b.ravel() for b in _coboundaries(space, C)], axis=1)
    rB = _rank(B)
    out = []
    for p in F.free:
        T = np.asarray(cochain_tensor(space, F.phis[F.params.index(p)]), dtype=float)
        for q, expr in F.solved.items():
            dq = float(sp.diff(expr, p).subs(point))
            if dq:
                T = T + dq * np.asarray(cochain_tensor(space, F.phis[F.params.index(q)]), dtype=float)
        out.append({"param": p, "label": F.labels[F.params.index(p)],
                    "deforms": _rank(np.column_stack([B, T.ravel()])) > rB})
    return out


def dimension(space: Space, phi: dict) -> tuple[int, int]:
    """(length, time) exponents a structure constant must carry: dim a + dim b - dim c."""
    (a, b, c) = next(iter(phi))
    da, db, dc = space.dims[a], space.dims[b], space.dims[c]
    return (da[0] + db[0] - dc[0], da[1] + db[1] - dc[1])


def read_dimension(d: tuple[int, int]) -> str:
    L, T = d
    if d == (0, 0):
        return "a pure number"
    if L == 0 and T < 0:
        return f"1/time^{-T}"
    if T == 0 and L < 0:
        return f"1/length^{-L}"
    if L == -T and T > 0:
        return f"1/speed^{T}"
    return f"length^{L} time^{T}"
