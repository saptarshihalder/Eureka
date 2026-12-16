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
-> Prospective Influence + pre-registered confirmation -> prequential RL with taint checks
-> Era Labs (structured search, paradigm repair, hybrid search, Microverse proposer) -> Swanson engine
-> replay audit -> Einstein Arena -> Sealed Oracle
```

Beside the language model sits a symbolic **jump engine**. From 16 measurements and
principles dated 1899 or earlier, it derives the kinematics of special relativity and the
equivalence principle as a search over symmetry algebras, registers what they predict, and
is scored against what was measured later. It passes where those two ideas suffice and
fails, as registered, where general relativity needed curved space.

- [`BLUEPRINT.md`](BLUEPRINT.md): the strengthened plan. Every v1 weakness and its fix, the
  architectures, the 0.4B run, gates, and an honest account of what the demo did and didn't
  show.
- [`runs/demo/REPORT.md`](runs/demo/REPORT.md): every number from the latest demo run.
- [`reports/jump_1899.json`](reports/jump_1899.json): the jump test, scored against its
  pre-registration ([`configs/prereg_jump.json`](configs/prereg_jump.json)).
- [`configs/hindsight-0.4b.json`](configs/hindsight-0.4b.json): the production config and
  compute budget (about 6.5e19 FLOPs, about 45 H100-hours).

## Quickstart

The trained models are included: the frozen core and the five era cartridges are in
`runs/clock/` (with the period tokenizer and token shards), and the law proposer is in
`runs/proposer/`. The books themselves are too big for GitHub, so fetch and date them
first:

```bash
pip install -e .                 # or: pip install -r requirements.txt
python scripts/fetch_corpus.py --out data/raw/pg19_demo.jsonl          # ~190 MB of PG-19 books
python scripts/run_firewall.py data/raw/pg19_demo.jsonl data/clean/pg19_demo_dated.jsonl
python scripts/confirm_hybrid.py run        # optional, ~25 min: pre-registered test of the hybrid law search
python scripts/stance_panel.py run          # optional, ~30 min: pre-registered stance-contrast test of the judges
python scripts/segment_replay.py            # optional, ~6 min: replay noise floor across thread counts, and leaks
python scripts/jump_test.py score           # ~10 s, no books needed: rerun the jump engine on 1899 data and score it
python scripts/run_demo.py                                             # ~27 min on 4 CPU cores
python scripts/compare_panels.py                                       # reward stability against the first run
python scripts/build_page.py                                           # one-page explainer: runs/demo/hindsight.html
pytest -q tests
```

The `hindsight` command wraps the parts you would use on their own:

```bash
hindsight judge "Fermentation is caused by minute living organisms." --cutoff 1850
hindsight links --year 1850 --top 25      # concept pairs most likely to meet by 1870
hindsight lab                             # list the Era Lab worlds
hindsight lab planck --year 1900          # rediscover a law from the era's data
hindsight confirm                         # rerun the pre-registered test of the judge
hindsight jump                            # rerun the jump engine and score its registered predictions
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
- **Prospective Influence**: judge an idea by what *learning* it would do to the future
  books' loss: the alignment of its gradient with theirs, after projecting out everything
  knowable at the cutoff. The future books are stored as gradient sketches, so an idea costs
  one gradient, and the per-book terms say which future books it would help.
- **The vocabulary rule**: test ideas must be written in words the period used. On our first
  panel, a word count with no model at all separated discoveries from fads perfectly,
  because modern phrasing gave the answers away. On the rewritten panel, the same count
  scores 0.58.
- **Pre-registration with hashes**: the panel, the judge's settings and the hypotheses are
  hashed and pushed before scoring, and the scoring script refuses to run if anything changed.
- **Paradigm repair**: when a law fails a new measurement, edit it the way physicists did.
  From its own Wien-like 1899 law, the search reaches Planck's law in three hypotheses
  (exp(-u) becomes 1/(exp(u) - 1)).
- **Hybrid search, with a prior check**: a strong law search can be strong because it knows
  the answers. Ours solved every historical law and half of the random laws of the same
  length. So it keeps its simple families only while they fit the era's own data within the
  noise, and hands the rest of its budget to a general search when they don't. Random-law
  solves go from 24 to 33 of 48; history stays at 39 of 39. Pre-registered on 96 fresh random
  laws: 74 solved against 56 (p = 4e-6). History is still easier (33 of 33, p = 7e-4), so the
  search still knows some answers in advance.
- **Swanson engine**: from the concept graph of the books up to 1850, predict which concept
  pairs will first meet by 1870. AUC 0.81 over 639,118 pairs, with weights frozen on the
  1830-1850 slice.
- **Replay audit with a routing witness**: a time lock you can check. Each training run
  records its recipe, the hashes of its dated data and of its weights, a hashed checkpoint
  every few steps, and every memory-slot choice. A rerun is bit-exact on CPU, so a cartridge
  whose training differed in one 128-token sequence out of 245,760 fails the audit, and the
  segment that holds it is found. Across thread counts a plain replay is noisy, because a
  memory near-tie can flip, and a leak at the end of a segment lands only 2.5 times the honest
  floor. Replaying with the recorded slot choices, each checked by the auditor, lowers the
  floor 3,400-fold, and every one-sequence leak lands at least 8,000 times above it. The
  loss-based statistical tests miss leaks of thousands of tokens.
- **Jump engine**: search for new axioms in symmetry algebras, not sentences. From rotations,
  parity, time reversal and the Jacobi identity, it finds every algebra of time and space
  translations, boosts and rotations, and counts how each can bend (its second cohomology).
  Galilei's bends two ways. The engine bends it only when one experiment needs the new
  constant at 5σ and a second agrees within 2σ: the drag of light by moving water (1886)
  puts κc² at 1.033 ± 0.036, and the 1887 null result agrees. A second rule enlarges a
  symmetry whose only condition has been tested: frames in free fall are equivalent if
  inertial and gravitational mass agree for all bodies, as Eötvös found to 5×10⁻⁸ (1890).
  Registered before scoring: muons circulating at CERN live 29.8 ± 0.5 times longer
  (measured 29.3), E = mc² holds to 1.033 ± 0.036 (1.0000001), and light falling 22.5 m
  shifts by 2.45×10⁻¹⁵ (2.56 ± 0.25). The bending of light comes out at half the measured
  value and Mercury is unexplained, both registered as expected failures.

## Caveats

The demo models have 2.4M parameters. They show that the plumbing works and that each
control does its job on the cases tested. They do not show that a small model can make
scientific leaps; that is what the 0.4B run and its gates are for. Era Labs data are
simulated from known laws with era-accurate ranges and noise, and are labelled as such.

The jump engine is a symbolic program, not the language model, and says nothing about what
language models can do. It does not, and nothing could, derive every discovery up to 2026
from 1899 data: most of them needed observations no one had made, such as superconductivity
(1911), the expanding universe (1929), fission (1938) and the cosmic microwave background
(1965). Its search space and rules were written in 2026 by someone who knew relativity, and
the later measurements were known when it was registered, so the registration fixes its
predictions but cannot make the test blind. Lorentz's ether theory fits the same 1899 data.
It misses half the bending of light and all of Mercury, because nothing in it curves space,
and it only bounds the cosmological constant, 16 orders of magnitude above the measured
value. Section 7 of the blueprint has the details.

The judge failed its pre-registered test. On 70 period-worded items, neither Prospective
Influence (AUC 0.41) nor the in-context reward (0.44) put discoveries above fads, vague
statements and trend lists, and fads scored well above discoveries: the books after 1850
talk about the hollow earth a lot. Only the per-book attribution passed (17 of 23 discoveries, p = 0.017).
The fix this points to, a stance contrast that scores each idea against its own negation so
that the topic cancels, failed its own pre-registered test too (AUC 0.51 good against bad,
0.58 discoveries against fads; neither significant). The inversion is gone, but nothing
significant replaced it. That test is weaker than the first, because its negations were
written after the first results were known. Section 4 of the blueprint has both tables.

Other things did not work either. The reward's ranking of the same 15 ideas changed between two runs
(rank correlation 0.60 raw, 0.64 with the Word-Salad control). Erase-X raised Darwin's score
instead of lowering it. The implant probe scores a vague sentence highest. RL produced no
ideas. The Microverse proposer finds laws sooner than grammar search but not more often
(23 of 39 runs each). The structured search solves 39 of 39, but it fails its own prior
check: it solves 33 of 33 historical runs and only 24 of 48 random laws of the same length, because its
families are the shapes physicists already knew. The hybrid search raises the random-law
score to 33 of 48 and narrows the gap without closing it. Section 9 of the blueprint has
the numbers and what each one changes for the 0.4B run.
