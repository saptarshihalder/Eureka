# Hindsight: blueprint v2

A small language model that has read only the past and is graded by the future.
Freeze a model's knowledge at 1850. Let it propose ideas. Score every idea by how much it
helps a frozen copy of that model read the books of the decades that followed. Then
stop guessing whether a model can make a leap. Measure it, era after era, against what
history actually did.

v1 of the plan had the right question and six ways to fool itself. This version closes
each one with a mechanism. Most of them are already code in this repository and have
run end to end on CPU. Section 9 says plainly what the CPU run showed and what it can't.

Status markers: **built** = implemented and exercised by `scripts/run_demo.py` or
`tests/`; **designed** = specified here, not yet built.

---

## 1. What v1 got wrong, and the fix for each

| # | v1 weakness | Why it matters | v2 fix | Status |
|---|---|---|---|---|
| 1 | "Helps predict the next decade" rewards fashion | The 1890s were full of ether papers; a fad lifts the next window | **Council of Future Selves**: score on several later windows; a fad lifts one and fades. **Graveyard tasks** (Titius-Bode, Wien, Vulcan) | built |
| 2 | The reward can be gamed by word lists | In our first run, a list of the future's trending words ranked 1st of 15 ideas | **Word-Salad control**: an idea earns only what its *word order* adds over shuffles of its own words | built, measured |
| 3 | Leaks through reprints, editors' notes, wrong catalogue dates | One 1950s introduction teaches a "1690" book about the future | **Archaeology Stack**: asymmetric dating (never earlier than the evidence), terminus post quem, life windows, stylometric carbon dating, anachronism lexicon, cross-era MinHash dedup | built, measured |
| 4 | Leaks through the reward channel | RL against a judge that reads 1870 text quietly teaches 1870 | **Temporal Taint** on every artifact; taint propagates by max through rewards; testing on a seen year raises `TemporalLeakError` | built |
| 5 | A modern tokenizer leaks the future | " electron" is one token only because the future made it common | **Period tokenizer**, trained on base-era text only | built |
| 6 | Copyright wall at 1929 breaks the clock | The clock jumps from 1929 to 1991 | **Federal Bridge**: US federal works (patents, NACA/NASA, NBS/NIST, USGS, OSTI) are public domain at any date. **Polyglot Past**: German, French, Latin sources. The US wall also moves one year each January (works published in 1930 became public domain in 2026) | designed (catalogued in `data/sources.py`) |
| 7 | One frozen model per cutoff is expensive and incomparable | 30 cutoffs = 30 pretraining runs | **Chronoformer**: one frozen core, one small Time Cartridge per cutoff. Changing era is a file swap | built |
| 8 | "Einstein test" is one anecdote | A single success or failure proves nothing | **Einstein Arena**: graded tasks with hint-bit credit; **Amnesia Cartridges** make every past discovery a test case | Arena built; Amnesia designed |
| 9 | Text alone can't confirm a law | Theories need experiments | **Era Labs**: 14 worlds with era-accurate data; labs refuse measurements the year's instruments couldn't make; a crucial-experiment designer | built |
| 10 | A law head trained on human science has read the answers | Any proposer trained on textbooks knows Planck's law | **Microverse Gym**: the law proposer is trained only on 120,000 invented universes, under a prior hashed before any evaluation | built |

---

## 2. Chronoformer: one core, many clocks (built)

```
tokens --> [ frozen core: attention + SwiGLU, trained on text <= 1850 ]
                     |                       ^
                     | query (core)          | value sum
                     v                       |
          [ Time Cartridge: product-key memory, keys + values ]   <- swap per cutoff
                     |
          [ Reasoner: LoRA shared across cartridges ]             <- trained with prequential RL
```

- **Core**: RMSNorm, RoPE, grouped-query attention, SwiGLU. It is trained once on the base
  era and then frozen.
- **Time Cartridge**: a product-key memory (Lample et al., 2019). Each token reads the top-k
  of n² slots, using two half-keys. The query projection belongs to the core; the keys and
  values are the cartridge. Era *t* trains only its cartridge, starting from era *t-1*'s,
  with replay of earlier eras ("Sleep"). Because the core is frozen, **everything learned
  after the base era lives in the cartridge**, so a cartridge's taint is exactly the latest
  year it read.
- **Reasoner**: LoRA adapters shared by every cartridge, trained by prequential GRPO
  (section 4). Its taint is the latest year any of its judges read.
- **Memory values learn at 10x the core's learning rate.** A slot sees only a sliver of each
  batch. On a planted secret at the base learning rate, the carrier text's loss went from
  4.96 to only 4.09, and the secret stayed at chance exposure (2.0 bits). At 10x the loss
  reached 0.84 and the secret reached maximum exposure (9.0 bits of 9.0). Retraining the eras
  with this fix made each era save 2.4 to 4.3 times as many bits on its own held-out books, at
  a cost of at most 0.023 bits per token on 1850 books.

Demo size: core 2.4M parameters, cartridge 0.45M. The 0.4B configuration is in
`configs/hindsight-0.4b.json` and section 8.

### Provenance Ledger (built)

Each memory slot keeps a histogram of the years of the text that wrote it, plus its top
writer documents. Uses:

- **Temporal audit**: a cartridge is clean only if no slot was ever written by text dated
  after its cutoff. All five demo cartridges pass at their own cutoffs. Each of the four later
  cartridges correctly fails at the previous cutoff, because it did read those years (11-20%
  of its slot mass).
- **Surgical unlearning by recitation trace.** To forget a document, run the model on that
  document and reset the slots it *reads* while predicting the document's distinctive
  tokens. The ledger then confirms that the document did write to those slots.

  We tested this in the demo: implant a 5-digit secret, then remove it. Ledger shares alone
  turned out to be incomplete. The slots a secret is read from also serve other text, so
  the secret rarely owns 30% of a slot's lifetime writes. The recitation trace works better
  (results in section 9).
- **Glass Brain** (designed): every slot has a date. When the Reasoner proposes an idea,
  the slots it reads say which decades and which books the idea came from. That gives a
  provenance trace for creativity: which shoulders it stood on.

---

## 3. The Archaeology Stack: a firewall against the future (built)

Rules, in the order applied:

1. **Strip** digitiser boilerplate and modern editorial front matter (the first 6,000
   characters, where introductions live).
2. **Terminus post quem**: the latest year the text mentions. The year must not be followed
   by a unit, must not be preceded by "in the year" or a future marker, and must not sit in
   a table. Roman numerals are included. A year in the body counts only if it appears twice.
3. **Life windows**: a text can't predate its author's adulthood. A translator or editor
   alive long after the author indicates a later edition.
4. **Asymmetric resolution**: date = max(catalogue year, life-window floor, terminus post
   quem). Never move a date earlier.
5. **Carbon dating**: a hashing char+word n-gram ridge regressor, cross-fitted. Because ridge
   regresses to the mean, its error is calibrated as a lateness z-score.
6. **Anachronism lexicon**: words first robustly attested after the claimed date, with an
   adoption-rate filter. Archaic spellings don't count as new words, and Greek or Latin
   spans are ignored.
7. **Quarantine** on two independent late signals, or carbon z > 4.
8. **Cross-era MinHash dedup**: keep the earliest copy; flag copies more than 30 years apart.

Demo, on 465 real PG-19 books:
- **Re-dated later:** 119 books, including a "1625" Huxley (really 1863) and a "1651" Proctor
  (really 1896).
- **Quarantined:** 55 books. Most are 1950s-1980s facsimile reprints whose introductions
  know the modern world. One is a "1678" Declaration of Independence whose e-text knows 2005.
- **Accepted** as catalogued: 291.
- **Carbon dating** error: about 37 years per book.

---

## 4. The reward: Foresight Alpha v2 (built)

For an idea *x* proposed by the model frozen at *t*:

```
gain_k(x)  = bits/token that prefixing x saves M_t on held-out books of window k (t_k-1, t_k],
             weighted per token by the Delta Map (what era k taught the model)
lift_k(x)  = gain_k(x) - mean gain_k(random past passages of the same length)
struct_k(x)= [gain_k(x) - mean gain_k(shuffles of x's own words)] - the same for the nulls
alpha(x)   = struct_1(x) - max(0, struct_past(x))           # placebo past: (t-30, t]
hindsight  = sum_k gamma^k struct_k(x)                     # credit for ideas ahead of their time
verdict    = durable | fades (fad-like) | ahead of its time | restates the past | no signal
```

Each control closes one way to cheat:

| Control | Closes |
|---|---|
| Null passages | Generic priming: any scientific-sounding prefix helps a little |
| Placebo past | Restating what was already known: it helps read the past too |
| Delta weighting | Paying for bits the future didn't change |
| Council (several windows) | Fashion: fads lift one window, then fade |
| **Word-Salad** | Word lists: a bag of the future's trending words. Added after our own first run put the trend follower 1st of 15 |
| Implant probe | Small models that can't use a prefix: the idea is written into a cloned cartridge by gradient steps instead |
| **Erase-X** | Measuring the wrong thing. Delete every future book that mentions X and re-grade: X's score should fall, a control's should not |
| Trend-follower baseline | A required gate: a reward that can't beat "list the rising words" isn't measuring ideas |
| MDL bits | Vagueness: description length of the idea under the past model |

**Prequential protocol.** RL rewards may only come from windows that end at or before the
evaluation cutoff. The Reasoner absorbs each judge's taint, so an evaluation on a rewarded
window is refused by type, not by policy. The demo trains with judges at 1850 and 1870.
Evaluation on (1890, 1910] is allowed. Evaluation on (1870, 1890] raises
`TemporalLeakError` and prints the lineage.

---

## 5. Era Labs and the Microverse Gym (built)

**Era Labs**: 14 worlds, each with era-accurate data ranges and noise, an extrapolation test
on measurements the era couldn't yet make, and a graveyard of laws that history broke:
Boyle, Kepler III (real planets), Ohm, Titius-Bode (a trap), Stefan, Balmer, Wien, Planck
(Wien and Rayleigh-Jeans in the graveyard), radioactive decay, the photoelectric effect,
Brownian motion (to Avogadro), the light clock (a thought lab), Moseley, Hubble (1929 scale
biased 7x).

- **The EraLab gate**: a model may request new measurements, but the lab refuses anything
  outside the year's instruments.
- **Crucial-experiment designer**: finds the feasible measurement where two rival laws
  disagree most. For Wien against Planck with 1899 data, it asks for the far infrared (36-50
  µm). The 1899 lab refuses; the 1900 lab answers (Rubens and Kurlbaum), and Wien's law is off
  by 75% there, Planck's by 1%.
- **MDL with precision-aware constants**: a constant costs log2(1 + |θ|/σ) + 1 bits, with σ
  taken from the fit's Jacobian. That cost is what lets Kepler's fitted exponent snap to
  exactly 3/2.
- **Integer promotion, the existence engine**: if a law contains an integer, written or
  hidden, try others. Written: Rydberg's form 1/λ = R(1/4 - 1/n²) contains 4 = 2². Hidden: a
  law with fitted constants, 1/λ = a - b/n², vanishes at n = 2 however its constants come
  out. Promote that integer, as Ritz did in 1908, and four visible lines predict the Lyman,
  Paschen, Brackett and Pfund series (found 1906-1924). Balmer's own wavelength form,
  λ = 364.6 n²/(n² - 4), is a dead end: promoting its 4 predicts no real line. The form a law
  is written in decides what it can predict. The same move finds Moseley's gaps at Z = 43,
  61, 72 and 75.

**Microverse Gym**: a set encoder plus a grammar-constrained decoder, trained on 120,000
random universes. Each universe is a random law of length 2 to 13, with random constants,
noise and variable ranges. It has never seen a human law. The prior is pre-registered: its
SHA-256 signature (`4d0c13e5ae89f3a8`) is stored with every checkpoint.

**Complexity-matched controls**: random laws of the same length as each historical law, at
the same budget. If history were solved far more often than chance at equal length, the
search would be suspected of being built to find answers we already know.

---

## 6. Products

| Product | What it is | Status |
|---|---|---|
| **Einstein Arena** | Public leaderboard with 18 tasks (13 laws, 2 existence, 1 graveyard, 1 constant, 1 moonshot). Credit = 2^(-hint bits/16). Every submission declares a taint, and the task refuses submissions tainted past its cutoff | built |
| **Sealed Oracle** | Predictions for 2027-2030 committed as a salted SHA-256 Merkle root. Only the root is published; each leaf is revealed with its proof when it resolves, then scored by Brier and log loss | built (backtested in the demo) |
| **Foresight** | A research radar: today's preprints scored by the 2026 cartridge's Council, against what the 2016 cartridge would have scored | designed |
| **Ask 1900** | Chat with a cartridge: a period-locked interlocutor for historians and teachers | designed (the demo model is far too small to talk) |

---

## 7. New machines (designed)

1. **Amnesia Cartridges (counterfactual pasts).** Retrain a cartridge with one discovery
   erased from its own past, using the same firewall tooling that strips modern
   introductions. Then ask whether the Reasoner rediscovers it from what remains. Every
   discovery in the corpus becomes its own Einstein test: hundreds per era instead of one.
   The ledger audits the erasure: no slot may carry mass from an erased document.
2. **Kuhn Engine (anomaly harvester).** Mine each era's text and tables for measurements
   that disagree with the era's own best law (the residuals it ignored). Label each anomaly
   by whether a later era resolved it, and train a head that ranks anomalies by future
   importance. This is the skill v1 was missing: knowing *which* puzzle to work on.
3. **Republic of Letters.** Proposers with fixed temperaments (empiricist, theorist,
   contrarian) on separate islands, with migration. Credit for an idea is split by the
   Shapley value of each island's contribution. Islands already exist in
   `labs/search.py`; the credit split is designed.
4. **Sleep.** Consolidate adjacent cartridges. The ledger says which slots no recent era
   reads; free them, then replay to merge. This keeps cartridge size constant over 200 years.
5. **Glass Brain.** Dated slots plus recitation traces give each proposed idea a provenance
   map (section 2).

---

## 8. The 0.4B run

`configs/hindsight-0.4b.json` has the exact numbers. Summary:

**Model.** A core with d = 1024, 32 layers, 16 heads (4 KV), SwiGLU 2816 and a 32k period
tokenizer: about 0.39B parameters. Two product-key memory layers with 256² slots each, so
about 135M cartridge parameters, sparse: each token reads 32 slots per layer.

**Data.**
- **Base core:** text up to 1850 in English, German, French and Latin: books from
  HathiTrust/IA public-domain scans, the British Library and Gallica, plus newspapers. About
  16B tokens, about 2 epochs.
- **Cartridges:** every 5 years from 1855 to 1930 (16). Then the Federal Bridge every
  decade from 1940 to 1990 (6). Then the modern track every 5 years from 1995 to 2025 (7):
  arXiv and PubMed Central CC-licensed papers, plus federal works. About 0.5B tokens each.

**Compute** (6ND for the core; about 4ND for cartridges, which need activation gradients but
no core weight gradients):

| Phase | FLOPs |
|---|---|
| Core: 6 × 0.39e9 × 16e9 | 3.7e19 |
| 29 cartridges: 4 × 0.39e9 × 14.5e9 | 2.3e19 |
| Judges, RL, labs, audits | about 0.5e19 |
| **Total** | **about 6.5e19** |

At 40% MFU on H100 (about 400 TFLOP/s effective) that is about 45 GPU-hours. v1's budget
(about 7e19 FLOPs, about 50 H100-hours, $300-600 with reruns) still holds.

**Gates.** Each phase must pass before the next:

| Gate | Pass condition |
|---|---|
| G0: firewall | A hand-audited sample of 200 accepted books has fewer than 1% leaks; secret-sharer exposure rises with repeats; no cartridge beats chance on contingency canaries after its cutoff, while it does beat chance before |
| G1: reward | Over 200 historical ideas per base year, discoveries beat fads and the trend follower on the structural reward at p < 0.01; the ranking's split-half stability is at least 0.9; and Erase-X lowers X's score for most discoveries whose score is significant (z ≥ 3) |
| G2: labs | The proposer beats grammar search on samples-to-discovery, and history is not easier than complexity-matched random laws |
| G3: oracle | Sealed 2027 predictions beat a base-rate forecaster on Brier score |

---

## 9. What the CPU demo showed

Every number here comes from one run of `scripts/run_demo.py`: 22 minutes on 4 CPU cores,
with every figure in `runs/demo/REPORT.md`. These are 2.4M-parameter models trained on
190 MB of books. They test the machinery. They say nothing about what a 0.4B model would do.

### Worked as designed

| Mechanism | Result |
|---|---|
| Archaeology Stack | 465 books: 119 re-dated later, 55 quarantined, 291 accepted. Carbon-dating error about 37 years |
| Rolling clock and ledger | Every cartridge's audit is clean at its own cutoff and fails at the previous one |
| Delta Maps | With no word list, the top words each era taught: 1850-70 *magnetic, polar, oceans, hemisphere, species*; 1870-90 *bacteria, carboniferous, organisms, permian*; 1890-1910 *darwin, huxley, wallace, lamarck*; 1910-18 *cells, lymph, enzymes, glands* |
| Temporal Taint | After GRPO against judges at 1850 and 1870, the reasoner's taint is 1890. Evaluating it on (1890, 1910] is allowed. On (1870, 1890] it raises `TemporalLeakError` and prints the lineage |
| Word-Salad control | The trend follower, a list of words that rose later, ranks last of 15 with the control and 10th without it. Permutation p, discoveries against fads, vague statements and the trend follower: 0.04 with the control, 0.13 without |
| Recitation-trace unlearning | See the table below |
| Existence engine | The proposer's hydrogen law predicts 24 unseen lines, 54% of them real, in all four later series. Balmer's own form predicts 12, none real. Moseley's gaps come out at Z = 43, 61, 72 and 75 |
| Graveyard | Titius-Bode, fitted to the planets known in 1772, predicts Uranus (1.3% off) and Ceres (1.4%), then misses Neptune by 34%, as history did. With 1899 data, MDL already prefers Planck (108 bits against Wien's 151). The far-infrared test is refused in 1899 and run in 1900, where Wien's law is 75% off |
| Sealed Oracle | 11 predictions committed to a Merkle root, revealed with proofs and scored (Brier 0.20). A tampered record is rejected |
| Complexity-matched controls | History is not easier than random laws of the same length. Grammar search solves 70% of historical runs and 63% of random ones; the proposer solves 70% and 83% |

Memorise, then forget. A 5-digit secret is planted in a copy of the 1870 cartridge, raising
its exposure from 1.3 to 5.4 bits (9.0 is the maximum: first of 500 candidates). Then it is
removed:

| Reset | Slots (of 2,304) | Exposure after (bits) | Held-out bits/token |
|---|---|---|---|
| nothing | 0 | 5.4 | 6.206 |
| **slots read while reciting the secret** | **32** | **1.3** | **6.190** |
| recited and written by the carrier (ledger share ≥ 5%) | 20 | 1.9 | 6.202 |
| ledger only (carrier wrote ≥ 30% of the slot) | 162 | 2.2 | 6.186 |
| random slots, same count | 32 | 5.4 | 6.205 |

### Did not work, or not yet

1. **The reward's ranking is unstable.** Between the first run (older cartridges, 32
   held-out chunks per window) and the final run (48 chunks), the rank correlation of the 15
   ideas is 0.60 on the raw reward and 0.64 with the Word-Salad control. Nearly every Council
   verdict is "no signal". The trend follower moved from 1st to 10th on the raw reward; with
   the control it was near the bottom both times (13th, then 15th).
2. **Erase-X failed.** Deleting every future book that mentions natural selection *raised*
   Darwin's structural score, from +0.005 to +0.013. His score was within noise to begin
   with (z ≤ 0.6), so there was nothing for erasure to remove. Erase-X can only confirm a
   signal that exists.
3. **The implant probe rewards vagueness.** Of the five ideas written into memory, "Nature
   holds many secrets which future inquiry will reveal to the patient observer" scored
   highest. Writing any sentence into memory helps a little.
4. **RL produced no ideas.** The mean reward stayed negative for all 8 steps (-0.085 to -0.036
   bits per token), and the best samples are not sentences. The loop and its taint rules
   work; a 2.4M-parameter model has nothing to say.
5. **The leak probes have little power at this size.** Contingency canaries score near zero
   even on facts the model read before its cutoff, so "no leak" means little. Secret-sharer
   exposure rises above chance only for the canary repeated 256 times (2.9 bits of 9.0).
6. **The proposer is faster, not better.** Grammar search and the Microverse proposer each
   solve 23 of 39 lab runs. On the six worlds both always solve, the proposer needs fewer
   tries in all six (medians 3 to 76, against 15 to 79). Neither finds Planck's law or
   Brownian motion. On Hubble, the proposer found the extrapolating law early on two seeds,
   then MDL preferred a different law.

### What building it taught us

Each of these is now a fix in the code:

1. **A list of trending words beat every discovery on the raw reward** in our first run.
   Fix: the Word-Salad control.
2. **Memory values barely learned** at the core's learning rate. Fix: values train at 10x
   (section 2).
3. **Ledger shares alone missed the secret.** In the slots the model reads while reciting
   it, the secret's carrier text wrote a median of 11% of the mass. A 30% ownership rule
   therefore reset 162 other slots and left 2.2 bits. Fix: the recitation trace.
4. **Function words topped the Delta Maps** ("have", "been", "that"). Fix: excess bits plus
   a rule that a word must lose four times an average token's surprise.
5. **A lab search hung for good.** One hypothesis overflowed JᵀJ, and LAPACK's SVD looped
   forever on it. Fix: a guard in `fit_constants`.
6. **Written-integer promotion missed fitted laws.** Fix: hidden integers (section 5).
7. **Hand-written narration contradicted the data.** It said MDL picks Wien in 1899; it
   picks Planck. Fix: every verdict in the report and on the page is computed from the run.

### What this changes for the 0.4B run

- Build the 200-idea panel per base year before training anything. It is the cheapest part,
  and G1 needs it.
- Report every reward with its split-half stability, and don't trust a ranking whose
  stability is below 0.9.
- Use the implant probe as a diagnostic, never as a reward.
- Run Erase-X only on ideas whose score is significant (z ≥ 3).

---

## 10. Repository map

| Path | What |
|---|---|
| `hindsight/clock.py` | Windows, Taint, `TemporalLeakError`, prequential windows |
| `hindsight/data/` | Document model, PG-19 adapter and source catalogue, Archaeology Stack, period tokenizer, token shards and dedup, canaries |
| `hindsight/model/chronoformer.py` | Core, Time Cartridge, Reasoner LoRA, Provenance Ledger |
| `hindsight/train/` | Rolling clock (`pretrain.py`), prequential GRPO (`rl.py`) |
| `hindsight/reward/` | Delta Maps, Foresight Alpha v2 with Council, Word-Salad, Implant, Erase-X |
| `hindsight/audit/` | Contingency canaries, exposure, memorise-then-forget |
| `hindsight/labs/` | Law DSL and MDL, 14 era worlds, Microverse, neural proposer, search |
| `hindsight/arena/`, `hindsight/oracle/` | Einstein Arena, Sealed Oracle |
| `scripts/` | `fetch_corpus.py`, `run_firewall.py`, `train_clock.py`, `train_proposer.py`, `run_demo.py`, `compare_panels.py` (reward stability between runs), `build_page.py` (the one-page explainer) |
| `runs/` | `clock/` and `proposer/` (trained models), `demo/` (report, results, page), `first_run/` (the first reward panel), `clock_lowlr/` (cartridges before the memory-value fix, used by the ablation), `logs/`, `debug/` |
