"""Labelled idea panels, the period-vocabulary rule, and pre-registration.

Why a vocabulary rule. Our first panel stated each discovery in the words the future came to
use ('entropy', 'atomic weights', 'hereditary characters'). A blind baseline that only counts
how much more often an idea's words appear in later books than in earlier ones, with no
model at all, then separated discoveries from fads perfectly. Any reward scored on such a
panel can win by spotting the future's vocabulary. Das, Zhang and Tramer (2024) found the
same thing in membership inference: blind baselines beat published attacks on datasets
whose members and non-members differ in date. So every idea in a confirmation panel must be
statable in its own year: each lowercase word of four or more letters must occur at least
`min_count` times in the books dated at or before the cutoff. The blind baseline is still
reported next to every reward, because shifts in the frequency of old words remain.

Pre-registration. The panel file, the judge's configuration and the hypotheses are hashed and
written to a record before any confirmatory scoring; the scoring run refuses to start if the
hashes no longer match.
"""
from __future__ import annotations

import collections
import datetime as _dt
import hashlib
import json
import re
from pathlib import Path

from ..data.document import Document

_W = re.compile(r"\b[a-z]{4,}\b")


def period_vocabulary(docs: list[Document], cutoff: int) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for d in docs:
        if d.year is not None and d.year <= cutoff:
            c.update(_W.findall(d.text.lower()))
    return c


def vocabulary_violations(text: str, vocab: collections.Counter, min_count: int = 3) -> list[str]:
    """Words of 4+ letters (case folded) that the period's books use fewer than min_count times."""
    return sorted({w for w in _W.findall(text.lower()) if vocab.get(w, 0) < min_count})


def load_panel(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preregister(panel_path: str | Path, config: dict, hypotheses: list[str], out_path: str | Path,
                analysis: dict | None = None) -> dict:
    rec = {
        "panel": str(Path(panel_path).name),
        "panel_sha256": file_sha256(panel_path),
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "hypotheses": hypotheses,
        "analysis": analysis or {},
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    rec["record_sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    Path(out_path).write_text(json.dumps(rec, indent=1))
    return rec


def verify_prereg(prereg_path: str | Path, panel_path: str | Path, config: dict) -> dict:
    rec = json.loads(Path(prereg_path).read_text())
    body = {k: v for k, v in rec.items() if k != "record_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != rec["record_sha256"]:
        raise ValueError("pre-registration record was edited after it was written")
    if file_sha256(panel_path) != rec["panel_sha256"]:
        raise ValueError("the idea panel changed after pre-registration")
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != rec["config_sha256"]:
        raise ValueError("the judge configuration changed after pre-registration")
    return rec
