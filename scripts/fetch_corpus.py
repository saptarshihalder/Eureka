"""Download the demo corpus: dated public-domain books from PG-19.

    python scripts/fetch_corpus.py --out data/raw/pg19_demo.jsonl

Science books (LoC classes QA-QH) for every decade up to 1918, plus general
English prose before 1830 so the base-era core can learn the language.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hindsight.data.document import save_jsonl  # noqa: E402
from hindsight.data.sources import (  # noqa: E402
    GENERAL_LOCC, SCIENCE_LOCC, download_pg19, load_pg19_index, select_pg19,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="data/raw/pg19_demo.jsonl")
    ap.add_argument("--science-per-decade", type=int, default=30)
    ap.add_argument("--general-per-decade", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    index = load_pg19_index(args.cache)
    plan = [
        (1500, 1849, SCIENCE_LOCC, 1000),                    # every science book before 1850
        (1850, 1918, SCIENCE_LOCC, args.science_per_decade),
        (1650, 1829, GENERAL_LOCC, args.general_per_decade),  # base-era language
    ]
    chosen = select_pg19(index, plan, seed=0)
    print(f"selected {len(chosen)} books; downloading...", flush=True)
    docs = download_pg19(chosen, args.cache, workers=args.workers)
    save_jsonl(docs, args.out)
    by_dec = collections.Counter(d.claimed_year // 10 * 10 for d in docs)
    mb = sum(len(d.text) for d in docs) / 1e6
    print(f"saved {len(docs)} docs, {mb:.1f} MB of text -> {args.out}")
    print(" ".join(f"{k}:{v}" for k, v in sorted(by_dec.items())))


if __name__ == "__main__":
    main()
