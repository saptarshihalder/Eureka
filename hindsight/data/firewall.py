"""The Archaeology Stack: date every text the way an archaeologist dates a dig.

A time-locked model is only as clean as its worst-dated document. Catalogue dates
are wrong surprisingly often (PG-19 files Huxley's 1863 'Man's Place in Nature'
under 1625), reprints carry modern prefaces, translations carry the translator's
century, and digitisers stamp URLs and licences on every page. Each layer below
attacks one failure, and they combine under one rule:

    ASYMMETRIC DATING: never date a text earlier than the latest evidence allows.

Dating too late only costs data. Dating too early leaks the future.

Layers
  1. strip_boilerplate     digitiser/editor furniture (licences, URLs, transcriber notes)
  2. terminus_post_quem    a text cannot predate the latest year it mentions (incl. Roman
                           numerals on title pages), ignoring durations and future tense
  3. life_window           authors write after birth; translations are as young as the
                           translator
  4. CarbonDater           stylometric year regression (spelling, function words,
                           typography); out-of-fold predictions flag texts and chunks that
                           sound decades younger than their date
  5. AnachronismLexicon    robust first-attestation year of every word, learned from the
                           dated corpus itself, plus a seed list of modern markers
"""
from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass, field

import numpy as np

from .document import Document

# ----------------------------------------------------------------------------------------
# 1. Boilerplate
# ----------------------------------------------------------------------------------------
_BOILER = re.compile(
    r"(project gutenberg|gutenberg\.org|gutenberg-tm|\bpgdp\b|distributed proof|proofreading team|"
    r"^\s*produced by|transcriber|\be-?text\b|\be-?book\b|digiti[sz]ed by|internet archive|hathitrust|"
    r"google|https?://|www\.|[\w.-]+@[\w-]+\.(?:com|org|net|edu)|\bisbn\b|html version|\bascii\b|"
    r"utf-?8|unicode|copyright\s*(?:©|\(c\))?\s*(?:19[3-9]\d|20\d\d)|end of (?:the )?project|"
    r"please read this|this file was|title page image|page scans?)",
    re.IGNORECASE | re.MULTILINE,
)
_EDITORIAL = re.compile(
    r"(have been (?:converted|corrected|retained|moved|silently|standardi[sz]ed|preserved)|has been (?:retained|"
    r"corrected|preserved|standardi[sz]ed)|original spelling|typographical errors|spelling (?:has|have) been|"
    r"inconsistenc|sidenotes|^\s*terminology:|this (?:edition|text) (?:has|uses)|errata|printer'?s errors)",
    re.IGNORECASE | re.MULTILINE,
)
_END_PG = re.compile(r"^.*end of (?:the |this )?project gutenberg.*$", re.IGNORECASE | re.MULTILINE)
_ITALIC = re.compile(r"_([^_\n]{1,120})_")
_ILLUS = re.compile(r"\[Illustration:?\s*", re.IGNORECASE)


def strip_boilerplate(text: str) -> tuple[str, list[str]]:
    """Remove digitisation furniture. Returns (clean_text, removed_snippets)."""
    removed: list[str] = []
    m = _END_PG.search(text)
    if m:
        removed.append(text[m.start() : m.start() + 120].strip())
        text = text[: m.start()]
    paras = re.split(r"\n\s*\n", text)
    kept = []
    pos = 0
    for p in paras:
        pos += len(p) + 2
        if pos < 6000 and len(p) < 2500 and _EDITORIAL.search(p):  # modern editor's note up front
            removed.append(p.strip()[:160])
            continue
        if not _BOILER.search(p):
            kept.append(p)
            continue
        if len(p) < 1500:  # short paragraph: drop whole (notes, licence blurbs)
            removed.append(p.strip()[:160])
            continue
        lines = p.split("\n")  # long paragraph: drop only offending lines
        good = []
        for ln in lines:
            if _BOILER.search(ln):
                removed.append(ln.strip()[:160])
            else:
                good.append(ln)
        kept.append("\n".join(good))
    text = "\n\n".join(kept)
    text = _ILLUS.sub("", text)
    text = _ITALIC.sub(r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, removed


# ----------------------------------------------------------------------------------------
# 2. Terminus post quem
# ----------------------------------------------------------------------------------------
_YEAR = re.compile(r"(?<![\d.,/£$#§-])(1[4-9]\d\d|20[0-2]\d)(?![\d,])")
_UNIT_AFTER = re.compile(
    r"^\s*(?:feet|foot|ft\b|miles?|yards?|inches|inch|lbs?\b|pounds?|grains?|tons?|men\b|persons|souls|acres|"
    r"metres?|meters?|toises|fathoms|degrees|parts|times|years?|leagues|ounces?|dollars|francs|livres|guineas|"
    r"copies|pages|species|specimens|stars|cubic|square|gram|kilo|milli|centi|volumes|cases|households|"
    r"horses|cattle|sheep|ships|guns|lines|verses|ft\.)",
    re.IGNORECASE,
)
_UNIT_BEFORE = re.compile(r"(?:\bp\.|\bpp\.|page|vol\.|no\.|fig\.|art\.|sect\.|chap\.|plate|number|£|\$)\s*$", re.I)
_FUTURE_BEFORE = re.compile(r"\b(?:will|shall|would|until|till|predict|foretell|hence(?:forth)?|by the year)\b[^.]{0,30}$", re.I)
_ROMAN = re.compile(r"\bM{1,2}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})\b")
_ROMAN_VAL = {"M": 1000, "D": 500, "C": 100, "L": 50, "X": 10, "V": 5, "I": 1}


def roman_to_int(s: str) -> int:
    total, prev = 0, 0
    for ch in reversed(s):
        v = _ROMAN_VAL[ch]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


@dataclass
class YearMention:
    year: int
    pos: int
    context: str


def year_mentions(text: str, lo: int = 1400, hi: int = 2030) -> list[YearMention]:
    out = []
    for m in _YEAR.finditer(text):
        y = int(m.group(1))
        if not (lo <= y <= hi):
            continue
        after = text[m.end() : m.end() + 24]
        before = text[max(0, m.start() - 48) : m.start()]
        if _UNIT_AFTER.match(after) or _UNIT_BEFORE.search(before) or _FUTURE_BEFORE.search(before):
            continue
        ls, le = text.rfind("\n", 0, m.start()) + 1, text.find("\n", m.end())
        line = text[ls : le if le != -1 else len(text)]
        if len(re.findall(r"\d+", line)) >= 4 or "/" in line[max(0, m.start() - ls - 12) : m.start() - ls]:
            continue  # a table, not a date
        out.append(YearMention(y, m.start(), text[max(0, m.start() - 40) : m.end() + 20].replace("\n", " ")))
    return out


def terminus_post_quem(text: str, front_chars: int = 4000) -> tuple[int | None, dict]:
    """Latest year the text demonstrably knows about.

    Front matter (title page, preface) counts on one mention, including Roman numerals.
    The body needs two independent mentions of the year, so one stray number does not
    re-date a book.
    """
    front = text[:front_chars]
    front_years = [m.year for m in year_mentions(front)]
    for r in _ROMAN.findall(front):
        v = roman_to_int(r)
        if 1400 <= v <= 2030:
            front_years.append(v)
    mentions = year_mentions(text)
    counts = collections.Counter(m.year for m in mentions)
    body_years = [y for y, c in counts.items() if c >= 2]
    tpq_front = max(front_years) if front_years else None
    tpq_body = max(body_years) if body_years else None
    cands = [y for y in (tpq_front, tpq_body) if y is not None]
    tpq = max(cands) if cands else None
    ev = {"tpq_front": tpq_front, "tpq_body": tpq_body}
    if tpq is not None:
        ex = [m.context for m in mentions if m.year == tpq][:2]
        ev["tpq_context"] = ex
    return tpq, ev


# ----------------------------------------------------------------------------------------
# 3. Life windows
# ----------------------------------------------------------------------------------------
def life_window(doc: Document) -> tuple[int | None, int | None, list[str]]:
    """Earliest and latest plausible years for the *text as we hold it*."""
    flags = []
    lows, highs = [], []
    for p in doc.authors:
        if p.birth:
            lows.append(p.birth + 12)
        if p.death:
            highs.append(p.death)
    for p in doc.translators:
        flags.append(f"has_{p.role}")
        if p.birth:
            lows.append(p.birth + 15)  # the words are the translator's
        if p.death:
            highs.append(p.death)
    lo = max(lows) if lows else None
    hi = max(highs) if highs else None
    return lo, hi, flags


# ----------------------------------------------------------------------------------------
# 4. Carbon dating (stylometric year regression)
# ----------------------------------------------------------------------------------------
class CarbonDater:
    """Predicts a text's year from its style. Trained on the corpus's own trusted dates."""

    def __init__(self, chunk_chars: int = 3000, chunks_per_doc: int = 24, seed: int = 0):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.chunk_chars = chunk_chars
        self.chunks_per_doc = chunks_per_doc
        self.rng = np.random.default_rng(seed)
        self.char_vec = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2**19,
                                          alternate_sign=False, norm="l2", lowercase=False)
        self.word_vec = HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2**19,
                                          alternate_sign=False, norm="l2", lowercase=True,
                                          token_pattern=r"(?u)\b\w+\b")
        self.model = None
        self.cv_mae: float | None = None

    def _chunks(self, text: str, n: int | None = None) -> list[str]:
        n = n or self.chunks_per_doc
        L = self.chunk_chars
        if len(text) <= L:
            return [text]
        starts = self.rng.integers(0, len(text) - L, size=n)
        return [text[s : s + L] for s in sorted(starts)]

    def _feats(self, chunks: list[str]):
        from scipy.sparse import hstack

        return hstack([self.char_vec.transform(chunks), self.word_vec.transform(chunks)]).tocsr()

    def fit(self, docs: list[Document], folds: int = 4) -> np.ndarray:
        """Fit on docs with resolved years; returns out-of-fold per-doc predictions."""
        from sklearn.linear_model import Ridge

        X_chunks, y, groups = [], [], []
        for i, d in enumerate(docs):
            for c in self._chunks(d.text):
                X_chunks.append(c)
                y.append(d.year)
                groups.append(i)
        X = self._feats(X_chunks)
        y = np.asarray(y, dtype=np.float64)
        groups = np.asarray(groups)
        oof_chunk = np.zeros_like(y)
        fold_of = np.arange(len(docs)) % folds
        self.rng.shuffle(fold_of)
        for f in range(folds):
            test = fold_of[groups] == f
            m = Ridge(alpha=1.0, solver="sparse_cg", max_iter=300)
            m.fit(X[~test], y[~test] - y[~test].mean())
            oof_chunk[test] = m.predict(X[test]) + y[~test].mean()
        self.model = Ridge(alpha=1.0, solver="sparse_cg", max_iter=300)
        self.mean_ = y.mean()
        self.model.fit(X, y - self.mean_)
        oof_doc = np.array([np.median(oof_chunk[groups == i]) for i in range(len(docs))])
        years = np.array([d.year for d in docs], dtype=np.float64)
        self.cv_mae = float(np.mean(np.abs(oof_doc - years)))
        self.oof_chunk_mae = float(np.mean(np.abs(oof_chunk - y)))
        # Ridge shrinks toward the corpus mean, so old books always "sound later".
        # Calibrate: expected prediction for a book of year Y is a + b*Y; judge residuals.
        self.b_, self.a_ = np.polyfit(years, oof_doc, 1)
        resid = oof_doc - (self.a_ + self.b_ * years)
        self.resid_sd_ = float(np.std(resid) + 1e-9)
        self.oof_chunks_ = [(oof_chunk[groups == i], [c for c, g in zip(X_chunks, groups) if g == i])
                            for i in range(len(docs))]
        return oof_doc

    def lateness_z(self, pred: float, year: float) -> float:
        """How many SDs later than books of its year this text sounds."""
        return float((pred - (self.a_ + self.b_ * year)) / self.resid_sd_)

    def predict_chunks(self, text: str, n: int | None = None) -> tuple[list[str], np.ndarray]:
        chunks = self._chunks(text, n)
        return chunks, self.model.predict(self._feats(chunks)) + self.mean_

    def predict(self, text: str) -> float:
        return float(np.median(self.predict_chunks(text)[1]))


# ----------------------------------------------------------------------------------------
# 5. Anachronism lexicon
# ----------------------------------------------------------------------------------------
# Seed markers: approximate first common use. A hit is evidence, not a verdict.
MODERN_MARKERS = {
    "electron": 1891, "electrons": 1891, "radioactivity": 1898, "radio-activity": 1898,
    "radioactive": 1898, "x-rays": 1896, "röntgen": 1896, "isotope": 1913, "isotopes": 1913,
    "proton": 1920, "neutron": 1920, "photon": 1926, "genetics": 1905, "gene": 1909,
    "hormone": 1905, "vitamin": 1912, "vitamine": 1912, "airplane": 1907, "automobile": 1895,
    "einstein": 1905, "relativity theory": 1906, "theory of relativity": 1906, "world war": 1914,
    "atomic bomb": 1914, "penicillin": 1929, "television": 1907, "radar": 1940, "laser": 1960,
    "transistor": 1948, "computer program": 1946, "software": 1958, "internet": 1974,
    "e-mail": 1979, "website": 1993, "digitized": 1950, "microfilm": 1930,
}

_WORD = re.compile(r"[a-zà-öø-ÿ][a-zà-öø-ÿ'-]{3,}")


_FOREIGN_SPAN = re.compile(r"\[(?:Greek|Hebrew|Arabic|Latin)[^\]]*\]", re.IGNORECASE)


class AnachronismLexicon:
    """Robust first-attestation years learned from the dated corpus itself.

    A word counts as 'new' at year FA only if (a) a second independent book used it by
    FA, so one misdated book cannot move it, and (b) it was then *adopted*: it appears
    in a real fraction of later books. Archaic spellings that only survive in a few
    scholarly reprints fail (b); 'electron' passes it.
    """

    def __init__(self, min_docs: int = 5, slack: int = 20, adoption: float = 0.04, min_strong: int = 2):
        self.min_docs = min_docs
        self.slack = slack
        self.adoption = adoption
        self.min_strong = min_strong
        self.first: dict[str, int] = {}

    @staticmethod
    def _words(text: str) -> list[str]:
        return _WORD.findall(_FOREIGN_SPAN.sub(" ", text).lower())

    def fit(self, docs: list[Document]) -> "AnachronismLexicon":
        years: dict[str, list[int]] = collections.defaultdict(list)
        for d in docs:
            for w in set(self._words(d.text)):
                years[w].append(d.year)
        all_years = np.sort(np.array([d.year for d in docs]))
        for w, ys in years.items():
            if len(ys) < self.min_docs:
                continue
            ys.sort()
            fa = ys[1]
            n_after = len(all_years) - np.searchsorted(all_years, fa)
            if n_after and (len(ys) - 1) / n_after >= self.adoption:
                self.first[w] = fa
        return self

    def hits(self, doc: Document, year: int | None = None) -> list[tuple[str, int, int]]:
        """Words used at least twice whose robust first attestation is > year + slack."""
        year = year if year is not None else doc.year
        low = _FOREIGN_SPAN.sub(" ", doc.text).lower()
        counts = collections.Counter(_WORD.findall(low))
        out = []
        for w, c in counts.items():
            fa = self.first.get(w)
            if fa is not None and c >= self.min_strong and fa > year + self.slack:
                out.append((w, fa, c))
        for marker, fa in MODERN_MARKERS.items():
            if fa > year + 5:
                n = len(re.findall(r"\b" + re.escape(marker) + r"\b", low))
                if n >= 2:
                    out.append((f"*{marker}", fa, n))
        return sorted(out, key=lambda t: -t[1])


# ----------------------------------------------------------------------------------------
# Consensus
# ----------------------------------------------------------------------------------------
@dataclass
class FirewallReport:
    n_in: int = 0
    accepted: int = 0
    redated: int = 0
    quarantined: int = 0
    boilerplate_snippets: int = 0
    examples_redated: list[dict] = field(default_factory=list)
    examples_quarantined: list[dict] = field(default_factory=list)
    examples_boilerplate: list[str] = field(default_factory=list)
    carbon_cv_mae: float | None = None
    carbon_chunk_mae: float | None = None
    carbon_flags: list[dict] = field(default_factory=list)
    chunk_flags: list[dict] = field(default_factory=list)
    anachronism_flags: list[dict] = field(default_factory=list)


def resolve_dates(docs: list[Document], report: FirewallReport, max_postmortem: int = 30) -> None:
    """Layers 1-3. Mutates docs: text cleaned, year/decision/flags set."""
    for d in docs:
        d.text, removed = strip_boilerplate(d.text)
        report.boilerplate_snippets += len(removed)
        if removed and len(report.examples_boilerplate) < 12:
            report.examples_boilerplate.append(f"{d.doc_id}: {removed[0][:100]}")
        tpq, ev = terminus_post_quem(d.text)
        lo, hi, lflags = life_window(d)
        d.flags.extend(lflags)
        d.evidence.update(ev)
        d.evidence.update({"life_lo": lo, "life_hi": hi})
        claimed = d.claimed_year
        bounds = [y for y in (claimed, lo, tpq) if y is not None]
        year = max(bounds) if bounds else None
        if lo is not None and claimed is not None and claimed < lo:
            d.flags.append("claimed_before_people_alive")
        if tpq is not None and claimed is not None and tpq > claimed + 2:
            d.flags.append("tpq_after_claimed")
        d.year = year
        if year is None:
            d.decision = "quarantine"
            d.flags.append("undatable")
        elif hi is not None and year > hi + max_postmortem and "has_translator" not in d.flags and "has_editor" not in d.flags:
            d.decision = "quarantine"
            d.flags.append("text_postdates_people")
        elif claimed is not None and year > claimed + 2:
            d.decision = "redate"
        else:
            d.decision = "accept"


def run_firewall(
    docs: list[Document],
    carbon: bool = True,
    carbon_z: float = 2.0,
    anachronism_threshold: int = 6,
) -> tuple[list[Document], FirewallReport]:
    report = FirewallReport(n_in=len(docs))
    resolve_dates(docs, report)

    live = [d for d in docs if d.decision != "quarantine"]
    dater = None
    if carbon and len(live) >= 40:
        dater = CarbonDater()
        oof = dater.fit(live)
        report.carbon_cv_mae = dater.cv_mae
        report.carbon_chunk_mae = dater.oof_chunk_mae
        for i, (d, pred) in enumerate(zip(live, oof)):
            z = dater.lateness_z(pred, d.year)
            d.evidence["carbon_year"] = round(float(pred), 1)
            d.evidence["carbon_lateness_z"] = round(z, 2)
            if z > carbon_z:
                d.flags.append("carbon_sounds_later")
                report.carbon_flags.append({"doc": d.doc_id, "title": d.title[:70], "year": d.year,
                                            "carbon": round(float(pred)), "z": round(z, 1)})
            # chunk-level: passages that sound far younger than the rest of the book
            preds, chunks = dater.oof_chunks_[i]
            if len(preds) >= 4:
                zc = (preds - np.median(preds)) / dater.resid_sd_
                j = int(np.argmax(zc))
                if zc[j] > 2 * carbon_z:
                    report.chunk_flags.append({"doc": d.doc_id, "title": d.title[:50], "year": d.year,
                                               "chunk_sounds_like": round(float(preds[j])),
                                               "snippet": chunks[j][:110].replace("\n", " ")})

    lex = AnachronismLexicon().fit(live)
    for d in live:
        hits = lex.hits(d)
        d.evidence["anachronisms"] = hits[:12]
        strong = [h for h in hits if not h[0].startswith("*")]
        seeded = [h for h in hits if h[0].startswith("*")]
        if len(strong) >= anachronism_threshold or len(seeded) >= 2:
            d.flags.append("anachronistic_vocabulary")
            report.anachronism_flags.append({"doc": d.doc_id, "title": d.title[:70], "year": d.year,
                                             "words": [f"{w}({fa})" for w, fa, _ in hits[:8]]})
        # Two independent late signals, or one overwhelming one => quarantine (asymmetric rule).
        if d.evidence.get("carbon_lateness_z", 0) > 4.0:
            d.decision = "quarantine"
            d.flags.append("carbon_overwhelming")
        if "carbon_sounds_later" in d.flags and "anachronistic_vocabulary" in d.flags:
            d.decision = "quarantine"
            d.flags.append("double_late_signal")

    for d in docs:
        if d.decision == "accept":
            report.accepted += 1
        elif d.decision == "redate":
            report.redated += 1
            if len(report.examples_redated) < 25:
                report.examples_redated.append({
                    "doc": d.doc_id, "title": d.title[:80], "claimed": d.claimed_year, "resolved": d.year,
                    "why": [f for f in d.flags if f in ("claimed_before_people_alive", "tpq_after_claimed")],
                    "tpq_context": (d.evidence.get("tpq_context") or [""])[0][:90],
                })
        else:
            report.quarantined += 1
            if len(report.examples_quarantined) < 25:
                report.examples_quarantined.append({"doc": d.doc_id, "title": d.title[:80],
                                                    "claimed": d.claimed_year, "year": d.year, "flags": d.flags})
    return docs, report


def report_markdown(r: FirewallReport) -> str:
    lines = [
        f"- documents in: **{r.n_in}**; accepted **{r.accepted}**, re-dated **{r.redated}**, quarantined **{r.quarantined}**",
        f"- boilerplate snippets removed: **{r.boilerplate_snippets}**",
    ]
    if r.carbon_cv_mae is not None:
        lines.append(f"- carbon dater, out-of-fold mean abs error: **{r.carbon_cv_mae:.1f} years per book**, "
                     f"{r.carbon_chunk_mae:.1f} per 3k-char chunk")
    if r.examples_redated:
        lines.append("\n| book | catalogue | resolved | evidence |\n|---|---|---|---|")
        for e in r.examples_redated[:15]:
            ctx = e["tpq_context"].replace("|", "/")
            lines.append(f"| {e['title'][:55]} | {e['claimed']} | {e['resolved']} | {', '.join(e['why'])}: \"{ctx[:60]}\" |")
    if r.examples_quarantined:
        lines.append("\nQuarantined:")
        for e in r.examples_quarantined[:10]:
            lines.append(f"- {e['title'][:60]} (catalogue {e['claimed']}, evidence {e['year']}): {', '.join(e['flags'][-3:])}")
    if r.carbon_flags:
        lines.append("\nCarbon dater (calibrated) says these sound later than books of their year:")
        for e in r.carbon_flags[:8]:
            lines.append(f"- {e['title']} (dated {e['year']}, sounds like {e['carbon']}, z={e['z']})")
    if r.chunk_flags:
        lines.append("\nPassages that sound much younger than the rest of their book (candidate modern insertions):")
        for e in sorted(r.chunk_flags, key=lambda e: e['chunk_sounds_like'] - e['year'], reverse=True)[:6]:
            lines.append(f"- {e['title']} ({e['year']}) passage sounds like {e['chunk_sounds_like']}: \"{e['snippet'][:90]}\"")
    if r.anachronism_flags:
        lines.append("\nAnachronistic vocabulary:")
        for e in r.anachronism_flags[:8]:
            lines.append(f"- {e['title']} ({e['year']}): {', '.join(e['words'][:6])}")
    if r.examples_boilerplate:
        lines.append("\nBoilerplate examples: " + "; ".join(f"`{s[:60]}`" for s in r.examples_boilerplate[:4]))
    return "\n".join(lines)
