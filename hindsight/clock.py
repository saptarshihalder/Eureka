"""Temporal primitives: windows, clocks and Temporal Taint Tracking.

The problem this module solves
------------------------------
Hindsight rewards ideas by how well they anticipate the future. If any component
that is later *tested* on a window (s, e] ever received a gradient, a reward, a
filter decision or a tokenizer merge computed from text dated after s, the test is
void: the future leaked in through the side door. That includes the reward channel
itself: RL against 1900s papers teaches a policy the 1900s, one scalar at a time.

So every artifact carries a Taint: the latest date of any information that touched
it. Taints propagate (max) through training, merging and fine-tuning. Evaluation on
(s, e] demands taint <= s and raises TemporalLeakError otherwise. A leak becomes a
type error instead of a footnote.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

NEG_INF = float("-inf")


class TemporalLeakError(RuntimeError):
    """Raised when an artifact is evaluated on a window it has already seen."""


@dataclass(frozen=True, order=True)
class Window:
    """Half-open window of years (start, end]."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError(f"empty window ({self.start},{self.end}]")

    def contains(self, year: float) -> bool:
        return self.start < year <= self.end

    @property
    def span(self) -> int:
        return self.end - self.start

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"({self.start},{self.end}]"


@dataclass
class Taint:
    """Latest date of information that influenced an artifact, plus a short lineage."""

    max_year: float = NEG_INF
    lineage: list[str] = field(default_factory=list)

    def absorb(self, year: float, why: str) -> "Taint":
        if year > self.max_year:
            self.max_year = float(year)
        entry = f"{why}<= {int(year) if year != NEG_INF else '-inf'}"
        if entry not in self.lineage:
            self.lineage.append(entry)
            self.lineage = self.lineage[-32:]
        return self

    def merge(self, other: "Taint", why: str = "merge") -> "Taint":
        out = Taint(max(self.max_year, other.max_year), list(self.lineage))
        for e in other.lineage:
            if e not in out.lineage:
                out.lineage.append(e)
        out.lineage.append(why)
        out.lineage = out.lineage[-32:]
        return out

    @staticmethod
    def union(taints: Iterable["Taint"], why: str = "union") -> "Taint":
        out = Taint()
        for t in taints:
            out = out.merge(t, why)
        return out

    def to_dict(self) -> dict:
        return {"max_year": None if self.max_year == NEG_INF else self.max_year, "lineage": self.lineage}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Taint":
        if not d:
            return cls()
        my = d.get("max_year")
        return cls(NEG_INF if my is None else float(my), list(d.get("lineage", [])))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Taint":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        y = "clean" if self.max_year == NEG_INF else f"<= {self.max_year:g}"
        return f"Taint({y})"


def assert_clean(taint: Taint, window: Window, what: str = "artifact") -> None:
    """Refuse to evaluate an artifact on a window it may have seen."""
    if taint.max_year > window.start:
        raise TemporalLeakError(
            f"{what} carries information up to {taint.max_year:g} but is being evaluated on "
            f"{window}: it may have seen the answers. Lineage: {' | '.join(taint.lineage[-6:])}"
        )


def prequential_windows(cutoff: int, horizon: int, earliest: int) -> list[Window]:
    """All reward windows that end on or before `cutoff`.

    A component that will be tested at `cutoff` may only learn *how to discover* from
    these windows: they are history the model is allowed to know.
    """
    out = []
    end = cutoff
    while end - horizon >= earliest:
        out.append(Window(end - horizon, end))
        end -= horizon
    return sorted(out)


@dataclass
class Clock:
    """An ordered list of cutoffs. Era i is the window (cutoffs[i-1], cutoffs[i]]."""

    cutoffs: list[int]
    origin: int = -10_000  # everything before the first cutoff is the base era

    def __post_init__(self) -> None:
        if sorted(self.cutoffs) != list(self.cutoffs) or len(set(self.cutoffs)) != len(self.cutoffs):
            raise ValueError("cutoffs must be strictly increasing")

    @property
    def base(self) -> int:
        return self.cutoffs[0]

    def eras(self) -> list[Window]:
        bounds = [self.origin] + list(self.cutoffs)
        return [Window(a, b) for a, b in zip(bounds[:-1], bounds[1:])]

    def era_of(self, year: float) -> Window | None:
        for w in self.eras():
            if w.contains(year):
                return w
        return None

    def next_windows(self, cutoff: int, k: int = 1) -> list[Window]:
        """The k windows that follow `cutoff` (the futures a model frozen there must face)."""
        i = self.cutoffs.index(cutoff)
        nxt = self.cutoffs[i : i + k + 1]
        return [Window(a, b) for a, b in zip(nxt[:-1], nxt[1:])]
