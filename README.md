# Hindsight

**A time-locked language model, trained on the past and graded by the future.**

Freeze a model's knowledge at 1850. Ask it for ideas. Score each idea by how much it helps
a frozen copy of the 1850 model read the books written in the decades that followed.
Fashion, vagueness, leaks and word lists are controlled for. Repeat for every cutoff, using
a clock that runs from 1850 to today. If a model can make an Einstein-style leap, this is
where it will show, and where it can be measured.

This repository runs the whole machine end to end on a CPU, at toy scale, on 465 real books
from Project Gutenberg (via PG-19):

```
fetch PG-19 -> Archaeology Stack firewall -> period tokenizer -> rolling clock
(frozen core + 5 Time Cartridges + provenance ledger) -> Delta Maps -> Foresight judges
-> prequential RL with taint checks -> Era Labs + Microverse-trained law proposer
-> Einstein Arena -> Sealed Oracle
```

- [`BLUEPRINT.md`](BLUEPRINT.md): the strengthened plan. Every v1 weakness and its fix, the
  architectures, the 0.4B run, gates, and an honest account of what the demo did and didn't
  show.
- [`runs/demo/REPORT.md`](runs/demo/REPORT.md): every number from the latest demo run.
- [`configs/hindsight-0.4b.json`](configs/hindsight-0.4b.json): the production config and
  compute budget (about 6.5e19 FLOPs, about 45 H100-hours).

## Quickstart

The trained models are included: the frozen core and the five era cartridges are in
`runs/clock/` (with the period tokenizer and token shards), and the law proposer is in
`runs/proposer/`. The books themselves are too big for GitHub, so fetch and date them
first:

```bash
pip install -r requirements.txt
python scripts/fetch_corpus.py --out data/raw/pg19_demo.jsonl          # ~190 MB of PG-19 books
python scripts/run_firewall.py data/raw/pg19_demo.jsonl data/clean/pg19_demo_dated.jsonl
python scripts/run_demo.py                                             # ~22 min on 4 CPU cores
python scripts/compare_panels.py                                       # reward stability against the first run
python scripts/build_page.py                                           # one-page explainer: runs/demo/hindsight.html
pytest -q tests
```

To retrain from scratch instead (this overwrites the checkpoints):

```bash
python scripts/train_clock.py                                          # ~25 min on 4 CPU cores
python scripts/train_proposer.py                                       # ~35 min
```

The report's learning-rate ablation compares against cartridges trained before the memory
fix. Those aren't in the repo; `run_demo.py` skips that comparison when `runs/clock_lowlr/`
is missing, and the numbers from our run are in `runs/demo/REPORT.md`.

## Ideas you can steal

- **Temporal Taint as a type**: every artifact carries the last year it saw. Rewards
  propagate taint, so testing on a year you trained on raises `TemporalLeakError`.
- **Chronoformer**: one frozen core plus one hot-swappable Time Cartridge (product-key
  memory) per cutoff. Moving between eras is a file swap.
- **Provenance Ledger**: every memory slot knows the years and documents that wrote it. That
  gives temporal audits and surgical unlearning.
- **Word-Salad control**: an idea earns only what its word order adds over shuffles of its
  own words. In our first run, a list of trending words ranked 1st of 15 ideas on the raw
  reward; with the control it ranked 13th. In the final run it is 10th raw and last with the
  control.
- **Council of Future Selves**: a fad lifts the next decade and fades; a discovery keeps
  paying.
- **Erase-X**: delete a discovery's footprint from the future and check that its score
  falls.
- **Microverse Gym**: the law proposer has never seen a human law. It was trained on
  120,000 invented universes under a pre-registered, hashed prior.
- **Hidden integers**: a law fitted to Balmer's four visible lines, 1/λ = a - b/n², vanishes
  at n = 2. Promote that integer, as Ritz did in 1908, and it predicts 24 unseen lines in the
  Lyman, Paschen, Brackett and Pfund series, 54% of them real. Balmer's own wavelength form
  predicts nothing real.
- **Memory values learn 10x faster**: a product-key slot sees a sliver of each batch, so at
  the core's learning rate a cartridge barely learns. At 10x, each era saves 2.4 to 4.3
  times as many bits on its own books.
- **Recitation-trace unlearning**: reset the memory slots a model reads while reciting a
  secret. 32 of 2,304 slots bring a planted secret back to chance; 32 random slots do nothing.
- **EraLab gate**: the model can design the experiment that kills Wien's law, but the lab
  won't run it until 1900.

## Caveats

The demo models have 2.4M parameters. They show that the plumbing works and that each
control does its job on the cases tested. They do not show that a small model can make
scientific leaps; that is what the 0.4B run and its gates are for. Era Labs data are
simulated from known laws with era-accurate ranges and noise, and are labelled as such.

Some things did not work. The reward's ranking of the same 15 ideas changed between two runs
(rank correlation 0.60 raw, 0.64 with the Word-Salad control). Erase-X raised Darwin's score
instead of lowering it. The implant probe scores a vague sentence highest. RL produced no
ideas. The Microverse proposer finds laws sooner than grammar search but not more often
(23 of 39 runs each). Section 9 of the blueprint has the numbers and what each one changes
for the 0.4B run.
