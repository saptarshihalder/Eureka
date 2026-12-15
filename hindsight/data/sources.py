"""Corpus sources.

Two things live here:

1. SOURCE_CATALOG: the production data plan, with licence posture per source. The
   key fix over the original plan is the *Federal Bridge*: US federal works (patents,
   NACA/NASA, NBS/NIST, USGS, OSTI) are public domain whatever their date, so the
   clock can run continuously from 1790 to 2026 instead of stopping at 1929 and
   restarting at 1991. The second is the *Polyglot Past*: before 1930, much of the
   physics was written in German and French, so an English-only time capsule is
   reading the wrong half of the library.

2. A working PG-19 adapter used by the demo: DeepMind's PG-19 (Project Gutenberg
   books published before 1919, with a publication-year field) joined with the
   Gutenberg catalogue (subjects, LoC class, author/translator life dates).
   PG-19's dates are noisy, which is useful: the firewall has real errors to catch.
"""
from __future__ import annotations

import csv
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .document import Document, Person

# --------------------------------------------------------------------------------------
# Production source plan (licences are summarised; verify each before a commercial run)
# --------------------------------------------------------------------------------------
SOURCE_CATALOG = [
    # name, span, languages, licence posture, role
    ("Institutional Books 1.0 (Harvard)", "1500s-1920s", "multi", "non-commercial terms", "research track only"),
    ("PG-19 / Project Gutenberg", "pre-1919", "en", "public domain (US)", "demo + product"),
    ("British Library 19th-c. books", "1500-1900", "en/multi", "public domain", "product"),
    ("Chronicling America / AmericanStories", "1770s-1960s", "en", "public domain (US)", "dated newspapers: the clock's metronome"),
    ("Biodiversity Heritage Library", "1500s-1920s", "multi", "mostly public domain", "natural history"),
    ("Gallica / Deutsches Textarchiv / Wikisource", "pre-1930", "fr/de/la", "public domain", "Polyglot Past"),
    ("USPTO full-text patents", "1790-2026", "en", "US government work (generally free of copyright)", "Federal Bridge"),
    ("NACA / NASA technical reports", "1915-2026", "en", "US government work", "Federal Bridge"),
    ("NBS / NIST, USGS, OSTI reports", "1900s-2026", "en", "US government work", "Federal Bridge"),
    ("arXiv (CC-licensed subset)", "1991-2026", "en", "per-paper licence", "modern track"),
    ("PubMed Central open-access subset", "2000s-2026", "en", "per-article CC licence", "modern track"),
]

# --------------------------------------------------------------------------------------
# PG-19 adapter
# --------------------------------------------------------------------------------------
PG19_META_URL = "https://storage.googleapis.com/deepmind-gutenberg/metadata.csv"
PG19_TEXT_URL = "https://storage.googleapis.com/deepmind-gutenberg/{split}/{id}.txt"
PG_CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"

SCIENCE_LOCC = ("QA", "QB", "QC", "QD", "QE", "QH")  # maths, astronomy, physics, chemistry, geology, natural history
GENERAL_LOCC = ("P", "D", "E", "F", "B", "G", "H", "J")  # literature, history, philosophy, geography, society


def fetch(url: str, dest: Path, retries: int = 4, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hindsight-corpus/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return dest
        except Exception as e:  # pragma: no cover - network
            err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {err}")


_LIFE = re.compile(r"(\d{3,4})\??\s*-\s*(\d{3,4})?\??")
_ROLE = re.compile(r"\[([^\]]+)\]")


def parse_people(field: str) -> list[Person]:
    """Parse the Gutenberg catalogue 'Authors' field.

    'Galilei, Galileo, 1564-1642; Carlos, Edward Stafford, 1842-1914 [Translator]'
    """
    people = []
    for part in (field or "").split(";"):
        part = part.strip()
        if not part:
            continue
        role_m = _ROLE.search(part)
        role = role_m.group(1).strip().lower() if role_m else "author"
        if role not in ("author", "translator", "editor"):
            role = "contributor" if role != "author" else role
        core = _ROLE.sub("", part).strip()
        birth = death = None
        if "BCE" not in core:
            m = _LIFE.search(core)
            if m:
                birth = int(m.group(1))
                death = int(m.group(2)) if m.group(2) else None
        name = _LIFE.sub("", core).strip(" ,")
        people.append(Person(name=name, birth=birth, death=death, role=role))
    return people


@dataclass
class PG19Entry:
    book_id: int
    title: str
    claimed_year: int
    locc: str
    subjects: str
    language: str
    people: list[Person]


def load_pg19_index(cache_dir: str | Path) -> list[PG19Entry]:
    cache_dir = Path(cache_dir)
    meta_path = fetch(PG19_META_URL, cache_dir / "pg19_metadata.csv")
    cat_path = fetch(PG_CATALOG_URL, cache_dir / "pg_catalog.csv")
    catalog: dict[int, dict] = {}
    with cat_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                catalog[int(row["Text#"])] = row
            except (KeyError, ValueError):
                continue
    entries = []
    with meta_path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 4:
                continue
            try:
                bid, year = int(row[0]), int(row[2])
            except ValueError:
                continue
            c = catalog.get(bid)
            if c is None:
                continue
            entries.append(
                PG19Entry(
                    book_id=bid,
                    title=(c.get("Title") or row[1]).replace("\n", " ").strip(),
                    claimed_year=year,
                    locc=c.get("LoCC") or "",
                    subjects=c.get("Subjects") or "",
                    language=c.get("Language") or "",
                    people=parse_people(c.get("Authors") or ""),
                )
            )
    return entries


def _has_locc(entry: PG19Entry, prefixes: tuple[str, ...]) -> bool:
    codes = [c.strip() for c in entry.locc.split(";")]
    return any(code.startswith(prefixes) for code in codes if code)


def select_pg19(
    entries: list[PG19Entry],
    plan: list[tuple[int, int, tuple[str, ...] | None, int]],
    seed: int = 0,
    language: str = "en",
) -> list[PG19Entry]:
    """plan: [(min_year, max_year, locc_prefixes or None, max_books_per_decade)]"""
    rng = random.Random(seed)
    chosen: dict[int, PG19Entry] = {}
    for lo, hi, prefixes, per_decade in plan:
        pool = [
            e for e in entries
            if lo <= e.claimed_year <= hi and e.language == language and e.book_id not in chosen
            and (prefixes is None or _has_locc(e, prefixes))
            and not (prefixes is GENERAL_LOCC and _has_locc(e, SCIENCE_LOCC))
        ]
        by_decade: dict[int, list[PG19Entry]] = {}
        for e in pool:
            by_decade.setdefault(e.claimed_year // 10 * 10, []).append(e)
        for dec in sorted(by_decade):
            items = sorted(by_decade[dec], key=lambda e: e.book_id)
            rng.shuffle(items)
            for e in items[:per_decade]:
                chosen[e.book_id] = e
    return sorted(chosen.values(), key=lambda e: (e.claimed_year, e.book_id))


def download_pg19(entries: list[PG19Entry], cache_dir: str | Path, workers: int = 8) -> list[Document]:
    cache_dir = Path(cache_dir) / "pg19_texts"

    def one(e: PG19Entry) -> Document | None:
        dest = cache_dir / f"{e.book_id}.txt"
        for split in ("train", "validation", "test"):
            try:
                fetch(PG19_TEXT_URL.format(split=split, id=e.book_id), dest, retries=2)
                break
            except RuntimeError:
                continue
        if not dest.exists():
            return None
        text = dest.read_text(encoding="utf-8", errors="replace")
        return Document(
            doc_id=f"pg{e.book_id}",
            text=text,
            claimed_year=e.claimed_year,
            title=e.title,
            people=e.people,
            lang=e.language,
            source="pg19",
            license="public-domain-us",
            subjects=f"{e.locc} | {e.subjects}",
        )

    with ThreadPoolExecutor(workers) as ex:
        docs = list(ex.map(one, entries))
    return [d for d in docs if d is not None]
