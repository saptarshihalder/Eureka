# Hindsight: blueprint v3

A small language model that has read only the past and is graded by the future.
Freeze a model's knowledge at 1850. Let it propose ideas. Score every idea by how much it
helps a frozen copy of that model read the books of the decades that followed. Then
stop guessing whether a model can make a leap. Measure it, era after era, against what
history actually did.

v1 of the plan had the right question and six ways to fool itself. v2 closed each one with
a mechanism. v3 comes from a literature review and from testing v2 against a pre-registered
panel: it adds a gradient judge (Prospective Influence), a rule that keeps test ideas from
giving away their answers, structured law search with paradigm repair (and a hybrid that
leaves its families when the data reject them), a link-prediction
benchmark (the Swanson engine) and a replay audit that makes the time lock checkable. The
pre-registered test also failed in an instructive way (section 4). Most of this is code in
the repository and runs end to end on CPU. Section 9 says plainly what the CPU run showed
and what it can't.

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
| 11 | The test ideas gave away their answers | Written in modern words, the discoveries used vocabulary that only became common later: a word count with no model separated the 15 development ideas perfectly | **Period-vocabulary rule** (every word of four or more letters occurs at least 3 times in books up to the cutoff), a required **blind lexical baseline**, and a **pre-registered** panel, hashed and committed before scoring | built, measured |
| 12 | The in-context reward is unstable | Its ranking of the same ideas changed between runs (rank correlation 0.60) | **Prospective Influence**: the alignment of the idea's gradient with the future books' gradients, with everything knowable at the cutoff projected out | built; failed its pre-registered test at 2.4M (section 4) |
| 13 | Being talked about is not being right | On the confirmation panel, fads score above discoveries: the books after 1850 discuss the hollow earth at length | **Stance contrast**: score an idea against its own negation, which shares its topic | built; failed its pre-registered test at 2.4M; repeated at 0.4B on a fresh panel |
| 14 | Loss probes cannot show a model never saw the future | Leaks of thousands of tokens pass, clean seeds raise false alarms, and unseen 1820s books look like leaks | **Replay audit**: the training record hashes the recipe, the dated data, the weights and a checkpoint every few steps; anyone can rerun it bit for bit, or segment by segment | built, measured |
| 15 | Law search fails when the right law is a repair of the wrong one | Neither grammar search nor the proposer found Planck's law | **Structured search and paradigm repair**: straight lines in transformed coordinates, power and exponential families, and the edits physicists made to the incumbent law, such as exp(-u) to 1/(exp(u) - 1) | built, measured |
| 16 | Only ideas were graded, not connections | "Which ideas will meet?" is half of foresight | **Swanson engine**: time-sliced link prediction on the books' concept graph | built, measured |
| 17 | A search prior built from hindsight | The structured search solves 33 of 33 historical runs but 24 of 48 random laws of the same length | **Hybrid search**: leave the simple families when a chi-square test on the era's own data rejects them | built; confirmed on fresh laws (pre-registered); narrows the gap, does not close it |
| 18 | Rounding noise hides small leaks across hardware | Replayed on another thread count, a memory near-tie flips, and an honest segment lands within a factor of 2.5 of a one-sequence leak | **Routing witness**: the trainer records every memory-slot choice; the auditor checks that each was a near-tie under its own arithmetic and replays with them | built, measured |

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

### Replay: a time lock that can be checked (built)

No probe of a trained model can certify that it never saw the future. At this scale,
loss-based tests miss leaks of thousands of tokens, raise false alarms on clean seeds, and
flag unseen books from the 1820s as if they came from after 1850 (section 9). So the last
layer of the firewall checks the process instead, as Proof-of-Learning (Jia et al. 2021)
does. Every training run writes a `TrainingRecord` (`hindsight/audit/replay.py`): the
recipe with every setting and the seed, the SHA-256 of each token stream (whose books the
Archaeology Stack dated), the SHA-256 of the starting weights and of the weights produced,
and a hashed checkpoint every few steps (weights, optimizer moments and both random
generators). An auditor with the public-domain books reruns the recipe. On the same
software and thread count, CPU training is bit-exact, and the honest cartridge's replay
reproduces its weight hash. A leak of a single sequence fails it: one of the 16 sequences in
one batch replaced by 128 tokens of a book from 1851-1870, every other token and random draw
unchanged, 128 tokens among 245,760. Replaying segment by segment points to the segment
that holds it. The loss-based replica test cannot see it (demo, section 18).

Across hardware, floating point is not bit-exact, so the auditor needs a tolerance. A
different thread count stands in for different hardware here (`scripts/segment_replay.py`,
`reports/segment_replay.json`). Replayed on one or two threads instead of four, five of
eight honest segment replays land within 2e-5 of their own movement from their checkpoints,
but one segment lands 2.35e-3 away on both. The Time Cartridge does this: each token reads
its top 16 memory slots, and a rounding difference can flip a near-tie, so a slot gets a
gradient the recorded run gave another. A one-sequence leak at the last step of a segment
then lands only 2.5 times the worst honest segment, too close for a tolerance with any
safety margin.

**Routing witness (built).** The trainer also records every slot choice, 128 KB per step
here, hashed into the record. The auditor replays with the recorded choices after checking
each one against its own arithmetic: a recorded slot must score within 1e-4 of the
auditor's own k-th best, so a trainer cannot route as it pleases. This applies the rounding
logs of Srivastava, Arora and Boneh (2024), which make training replicable across GPUs by
publishing the rounding decisions that hardware noise could flip, to routing. Megatron Core's
router replay enforces recorded mixture-of-experts routing in the same way, for
reproducibility, without the check. With the witness, all 8 honest segment replays land
within 6.9e-7, a floor 3,400 times lower. Five near-ties flipped, all with a gap of 0. Each
forger published the routing the honest batch would have made at its leaked step. Every
one-sequence leak, at the first, middle or last step of its segment, then lands 8,000 to
114,000 times above the floor. Where the leak was not at a segment's last step, the routing
recorded after it, made by the leaked weights, also fails the near-tie check. A forger who
publishes the routing training really made fails it outright (gap 24). A tolerance is still
a gap a forger can use (Fang et al. 2023 show how tolerances let forged proofs pass), so it is
part of the record and is set from the floor measured on the auditor's hardware.

At 0.4B the witness would be about 512 bytes per token (two memory layers, 4 heads, 32
slots). Two things make it affordable. The trainer can commit only each segment's hash and
regenerate a requested segment on its own bit-exact hardware. And only near-ties need
recording: in a batch of 2,048 tokens here, 1.1% of token-heads have a gap below 1e-3
between their 16th and 17th candidates. Thread counts are the mildest hardware difference, and GPU kernels and reduced
precision differ more, so G0 asks for the floor to be measured on the auditor's hardware.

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

### Prospective Influence (built)

The in-context reward asks how much *reading* an idea helps. Prospective Influence asks how
much *learning* it would. One gradient step on idea x changes the loss on future book b by

```
dL_b  ~  -lr * < g_b , P g_x >          (TracIn, Pruthi et al. 2020; LESS, Xia et al. 2024)
```

P whitens by the optimizer's second moment and projects out what was knowable at the cutoff:
the mean gradient of past books, the drift from older to recent past books, and the main
directions of random past passages (the common directions TrackStar removes; Chang et al.
2025). A direction anyone in 1850 could compute is not foresight. The score is the cosine
with each future window's books, z-scored against past passages of the same length; the
structural score subtracts the same for the idea's own word shuffles. Future books are kept
as CountSketches of their gradients (131,072 buckets), so judging an idea costs one gradient,
and per-book attribution comes free: the cosine with each book says which future books the
idea would help.

Two label-free criteria choose the settings: split-half reliability (score on two random
halves of the future books) and Chrono-AUC (sentences from future books should outscore
sentences from past books). Of seven variants (`reports/pi_selection.json`), only the
output layer's structural score reached a split-half of 0.9 (0.91). Chrono-AUC stayed between
0.51 and 0.60 for every variant, against 0.86 for the blind word-frequency baseline.

### The pre-registered confirmation (run)

`configs/panel_1850.json` holds 66 ideas: 24 discoveries of 1851-1905, 4 ideas ahead of their
time, 18 fads, 8 vague statements and 12 restatements of the past. It also holds 4 generated
trend lists, and every item is written in period vocabulary. The panel, the judge's settings,
the analysis plan and five hypotheses were hashed into `configs/prereg_1850.json` and pushed
before any panel idea was scored. `scripts/confirm_panel.py run` refuses to run if anything
changed. Results (`reports/confirm_1850.json`):

| Hypothesis | Measured | Passed |
|---|---|---|
| H1: discoveries and ideas ahead of their time score above fads, vague statements and trend lists | AUC 0.41, permutation p = 0.88 | no |
| H2: beats the blind lexical baseline | 0.41 against 0.58 | no |
| H3: split-half reliability at least 0.9 | 0.76 | no |
| H4: discoveries score above restatements of the past | AUC 0.48 | no |
| H5: per-book attribution points at the books that mention the idea's subject | 17 of 23, sign test p = 0.017 | yes |

The in-context judge fails too (AUC 0.44). The vocabulary rule worked: the blind baseline
fell from 1.00 on the development panel to 0.58. At 2.4M parameters, no judge here tells a
discovery from a fad. The gradient knows *where* the future discusses an idea (H5), but not
*whether* the future agrees with it.

### Talked about is not right: the stance contrast (built, tested)

Fads score above discoveries on the confirmation panel (mean structural z +0.85 against
+0.29). The books after 1850 discuss the hollow earth, odic force and the canals of Mars at
length. A reward for helping predict the future's text pays for being discussed, whether
the discussion agrees or refutes. The fix scores each idea against its own negation, which
shares its topic words:

```
stance(x) = struct(x) - struct(not x)
```

The topic cancels; only the claim is left to reward. If the future refuted an idea, its
negation should predict the future at least as well as the idea does. For the gradient judge
the contrast is the claim vector P(g_x - g_not x), scored against the future books after the
same whitening and projection (`ProspectiveInfluence.contrast`).

**Tested at 2.4M (pre-registered, and weaker than the first test).** Each of the 66 panel
ideas got a hand-written negation that changes as few words as possible and obeys the
vocabulary rule (`configs/negations_1850.json`); the four trend lists share one template.
The negations were written after the first test's results were known, on the same panel.
Five hypotheses were hashed into `configs/prereg_stance_1850.json` before any negation was
scored (`scripts/stance_panel.py`, `reports/stance_1850.json`):

| Pre-registered hypothesis | Measured | Result |
|---|---|---|
| HS1 gradient stance: good ideas above bad | AUC 0.51, p = 0.43 | failed |
| HS2 gradient stance: discoveries above fads | AUC 0.58, p = 0.20 | failed |
| HS3 in-context stance: good ideas above bad | AUC 0.56, p = 0.23 | failed |
| HS4 gradient stance beats the lexical stance | 0.51 against 0.46, p = 0.31 | failed |
| HS5 the lexical stance does not separate good from bad (a check on the negations) | AUC 0.46, p = 0.71 | passed |

The negations are clean, and the inversion is gone: discoveries now edge out fads (mean
+0.0047 against +0.0029). But nothing significant replaced it. One flaw: the trend template
drops "above all" as well as adding "not", so those four contrasts are not minimal, and they
score highest of all. Without them (exploratory) the AUC is 0.56. A 2.4M-parameter model keeps
little of whether an idea was asserted or denied. The 0.4B run repeats the test on a fresh
panel, with each negation written before anything is scored and differing from its idea by
one word.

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

**Structured search and paradigm repair (built).** In the spirit of BACON (Langley 1977)
and AI Feynman (Udrescu and Tegmark 2020), `labs/structured.py` screens three families: straight
lines in transformed coordinates (y, 1/y, y², √y or log y against x, 1/x, 1/x², x², √x or
log x), and power laws and exponentials with one product or ratio of variables. It solves each
by weighted least squares in a fixed order of simplicity, refits the best with the shared
fitter, and selects by the same MDL. An Occam pass then drops any factor the MDL doesn't pay
for. Searched cold on the 1900 data, it does not find Planck's law. *Paradigm repair*
covers that case. It starts from the law the search itself selected on the 1899 data,
623.9 λ^-4.73 T^0.30 exp(-13.88/(λT)), which is Wien-like and fails the 1900 far-infrared
test. Then it tries the edits physicists tried, such as exp(-u) to 1/(exp(u) - 1) or
1/(exp(u) + 1). Three hypotheses later it holds 1012 λ⁻⁵/(exp(14.42/(λT)) - 1), which is
Planck's law. Wherever the radiance is at least 0.1% of its peak, it is within
3.0% of the simulator's law, whose noise is 3%. With repair, the structured search
solves 39 of 39 lab runs (grammar search and the proposer solve 23 each) and 61 of 65
over five fresh noise draws.

**It fails its own prior check.** On random laws of the same length as the historical ones,
at the same budget, it solves 24 of 48, against 33 of 33 historical runs (one-sided
Fisher p = 1e-7). Grammar search (70% of historical runs, 62% of random laws) shows
no such gap, and the proposer leans the other way (70% against 83%; it was trained on such
universes). The structured families are the shapes physicists already knew laws take, so
part of its score is built in: it measures what a physics-shaped prior can do, not discovery
from nothing.

**Hybrid search (built).** Normal science first, a wider search only when the data demand
it. `hybrid_discover` keeps the structured law if it fits the era's own data within the
measurement noise (chi-square p ≥ 1%). If not, the simple families have failed on data the
era already had, so the rest of the same budget goes to the microverse search and MDL
chooses between the two winners. The switch never sees the measurements used for grading.
It escalated on none of the 39 lab runs, so it solves all 39 too. On the 65 noise draws it
solves 60: once, it rejected a structured law that would have extrapolated, and MDL then
preferred the general search's law, which does not. On the 48 random laws it escalated 19
times and solved 33 (structured alone: 24). The gap narrows but does not close (p = 1e-4):
some random laws fit a simple family within the noise of the era's data and still fail to
extrapolate, and no test on that data can see it. That is the problem of induction; the
honest answer is to report the prior check next to every score. The 1% level is conventional,
but it was fixed after looking at the structured fits' p-values on these controls, so treat
the hybrid's control numbers as exploratory.

**Pre-registered confirmation.** So the hybrid was tested again on 96 fresh random laws (24
for each historical length, from new seeds). The laws, the settings and two hypotheses were
hashed and committed before any search ran (`scripts/confirm_hybrid.py`,
`configs/prereg_hybrid.json`). The hybrid solves 74 of the 96 and the structured search
alone 56: 18 laws gained and none lost (exact McNemar p = 4e-6). The gap with history
remains, as the second hypothesis predicted: 33 of 33 historical runs against 74 of 96
fresh laws (Fisher p = 7e-4). Not pre-registered: the microverse search alone solves 78 of
the 96, and 8 of the hybrid's 22 failures are laws that a simple family fitted within the
noise and that did not extrapolate. A better switch would ask whether the law extrapolates,
which the era's data cannot answer; gate G2 stays open.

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

## 7. New machines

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
6. **Swanson engine (built).** Literature-based discovery (Swanson 1986), graded by time
   slicing (Yetisgen-Yildiz and Pratt 2009; Science4Cast, Krenn et al. 2023). Concepts are
   the bursty words of the books up to t; two are linked when they share a sentence in two
   books. From the graph at 1850 alone, rank the 639,118 unlinked pairs by how likely they
   are to be linked by 1870 (1.8% are). A logistic combiner of Swanson's ABC counts (common
   neighbours, Adamic-Adar, resource allocation), Jaccard, preferential attachment and
   momentum is fitted on the 1830-1850 slice and frozen. It reaches AUC 0.81, and its top
   1000 pairs hold 12 times the base rate of real future links. The language model's own
   similarity of the two words adds nothing (AUC 0.59 alone). This is a benchmark the 0.4B
   core's representations have to beat.
7. **Jump engine (built, scored).** A search for new axioms in symmetry algebras instead of
   sentences, run on 1899 data and scored against later measurements. Below.

Items 1 to 5 are designed; items 6 and 7 are built.

### The jump test: 1899 data, later measurements (built, scored)

Zahavy's position paper *LLMs can't jump* (ICML 2026) argues that language models can run
the deductive half of discovery but not the abductive jump from experience to new axioms,
with Einstein's road to general relativity as its case study. The jump engine
(`hindsight/jump/`) tries two jumps on that road as a mechanical search: the kinematics of
special relativity and the equivalence principle. It is a separate symbolic program,
linear algebra and sympy with no learned weights, not the language model.

**Inputs.** Sixteen items dated 1899 or earlier (`configs/jump_inputs_1899.json`), each with
its date and source, five with the sentence they are quoted from; `load_inputs` refuses
anything dated later. The ones that decide: Newton's Corollaries V and VI (1687); Michelson
and Morley's drag of light by moving water, 0.434 ± 0.02 of the velocity added (1886);
Fraunhofer's refractive indices of water (1817, read from a later edition of Lommel's
textbook), for the dispersion term of Lorentz (1895); Michelson's 299,944 ± 51 km/s (1879); the 1887 null result, "certainly less
than the twentieth part" of the expected 0.4 fringe "and probably less than the fortieth
part"; Eötvös's 1 part in 20 million (1890); Newcomb's 43″ a century for Mercury (1882); the
aberration constant, 20.47″ (Paris, 1896), and Auwers's solar semidiameter, 959.63″ (1891).
The questions (`configs/jump_questions.json`) name what to predict without any outcome.

**Rule one: bend the symmetry.** The engine writes down every bracket of a ten-dimensional
algebra of time translation H, space translations P, boosts K and rotations J that rotations,
parity and time reversal allow (5 free coefficients; 16 without parity and time reversal),
solves the Jacobi identity with a Gröbner basis (two relations, three free constants), and
computes each algebra's second cohomology with values in itself, which counts the ways it
can bend (Gerstenhaber 1964; Nijenhuis and Richardson 1967; Figueroa-O'Farrill 2018). It
finds the family Bacry and Lévy-Leblond classified in 1968:

| Algebra | Ways to bend | Without parity and time reversal |
|---|---|---|
| static | 3 | 9 |
| Galilei | 2 | 4 |
| Carroll | 2 | 3 |
| para-Galilei | 2 | 4 |
| Newton–Hooke (both signs) | 1 | 2 |
| Poincaré, Euclidean, para-Poincaré | 1 | 1 |
| de Sitter, anti de Sitter | 0 | 0 |

At Galilei, two brackets bend it. [H,P] → K adds a constant with the units of 1/time², a
cosmological time scale (Newton–Hooke). [P,K] → H adds one with the units of 1/speed², an
invariant speed c\* = κ^(−1/2) (Poincaré). The third free bracket is a change of basis. The
units are read off the brackets. Exponentiating the bent algebra's boost gives,
symbolically, the time dilation 1/√(1 − κv²), the addition of velocities
(v₁ + v₂)/(1 + κv₁v₂), the drag of light in a moving medium of index n,
1 − κc²/n² − (λ/n) dn/dλ, which is Lorentz's formula of 1895 when κc² = 1, and the
Michelson–Morley fringe ratio 1 − κc².

The rule bends the algebra only when one experiment puts the new constant at least 5σ
from zero and an independent experiment agrees with its value within 2σ. The water drag,
with dispersion, gives κc² = 1.033 ± 0.036, 29σ from Galilei. The 1887 null result agrees:
the predicted fringe ratio is −0.03 ± 0.04 against an observed 0 ± 0.025 (z = 0.75), while
a resting ether with Galilean kinematics misses it by 40σ. So the engine takes the step to
Poincaré. Its invariant speed is 295,156 ± 5,086 km/s; Michelson had measured 299,944 km/s
for light, and the engine is never told that the two are the same. Only Mercury bears on the
cosmological time scale. It bounds it (α < 3.7×10⁻²⁰ s⁻², so Λ < 1.24×10⁻³⁶ m⁻²), and one
experiment cannot meet the rule, so that step is not taken. The same algebra gives Thomas's
factor of one half (0.50000001 from the composed boosts, with the exact Wigner angle
tan(θ/2) = tanh(η₁/2) tanh(η₂/2)), and its central extension gives a rest energy of exactly
mc\*², where the electromagnetic theories of the electron of 1902–1905 gave m = (4/3)E/c².

**Rule two: enlarge the symmetry.** The engine searches the changes of frame x → x + s(t)
of Newton's equations for bodies with inertial masses mᵢ and gravitational charges qᵢ.
Uniform motion is always a symmetry. Any accelerated change of frame is one exactly when
mᵢ/qᵢ is the same for every body. The rule promotes an enlarged symmetry when that is its
only condition and it has been tested without a violation; Eötvös had, to 5×10⁻⁸. Promoted
to light and clocks, this is the equivalence principle. It gives a redshift of gh/c² and a
deflection of light at the Sun's limb of 0.873″, from the aberration constant and the
solar semidiameter alone: the Newtonian value that Soldner found in 1801 and Einstein in 1911.

**Counterfactual worlds.** The same pipeline, run on 400 simulated data sets per setting at
the error bars of 1886 and 1887, takes the step in 0% of Galilean worlds and in 95%, 95% and
94% of worlds with κc² = 0.5, 1 and 2. When it does, its 2σ interval for the muon's time
dilation holds the true value 98%, 97% and 97% of the time. In a world whose bodies differ in
m/q by 10⁻³, the second rule sees the violation and promotes nothing.

**Registered, then scored.** `scripts/jump_test.py register` wrote
`configs/prereg_jump.json`: hashes of the inputs, the questions, the engine's code and its
predictions (`reports/jump_predictions.json`), the thresholds, and six hypotheses, two of
them registered as expected failures. It was pushed before the later measurements
(`configs/jump_checks.json`) were added; `hindsight/jump/score.py` is the only module that
reads them. `scripts/jump_test.py score` reruns the engine, checks every hash and every
number against the registration, and scores. A prediction passes within 2σ.

| Question (later measurement) | Engine, from 1899 inputs | Measured | z | Verdict |
|---|---|---|---|---|
| Time dilation of muons circulating at p = 29.3 mc (Bailey et al. 1977) | 29.8 ± 0.5 | 29.32 (μ⁺), 29.30 (μ⁻) | −0.94, −0.99 | pass |
| Mass lost times c², over the gamma-ray energy (Rainville et al. 2005) | 1.033 ± 0.036 | 1.00000014 ± 0.00000044 | −0.92 | pass |
| Redshift of gamma rays falling 22.5 m (Pound and Rebka 1960) | 2.45×10⁻¹⁵ | (2.56 ± 0.25)×10⁻¹⁵ | +0.44 | pass |
| Starlight bent at the limb, Sobral (1919) | 0.873″ | 1.98 ± 0.12″ | +9.2 | fails, as registered |
| Starlight bent at the limb, Príncipe (1919) | 0.873″ | 1.61 ± 0.30″ | +2.5 | fails, as registered |
| Space curvature, PPN γ (Cassini; Bertotti, Iess and Tortora 2003) | 0 | 1.000021 ± 0.000023 | 4×10⁴ | fails, as registered |
| Mercury's 43″ a century | unexplained | 42.98″ from general relativity | | fails, as registered |
| The cosmological constant (Planck 2018) | below 1.24×10⁻³⁶ m⁻² | 1.09×10⁻⁵² m⁻² | | pass, by 16 orders of magnitude |

The muon rows and the rest-energy row share one κ, so they are one test, not three. The
registered sensitivity analysis drops dispersion and uses the index Michelson and Morley
used (n² = 1.78): κc² = 1.007 ± 0.036, the muon's time dilation 29.44 (z = −0.23 and −0.27),
the rest-energy ratio 1.007 (z = −0.21).

**What it shows, and what it does not.** For these two jumps, the step from the evidence of
1899 to new axioms can be made by a mechanical search with a stated rule, and what the new
axioms predict holds up against measurements made between 1960 and 2005. It does not show
that the language model, or any language model, can jump; the engine is another program.
Its search space and rules were chosen in 2026 by someone who knew relativity, and the later
measurements were known when it was registered, so the registration fixes its predictions
but cannot make the test blind; the counterfactual worlds show that the rule follows the
data, not that anyone in 1899 would have written it. Its ingredients are old: Lorentz's ether
theory fits the same data; von Laue showed in 1907 that the water drag is relativistic
velocity addition; Ignatowski (1910) and Frank and Rothe (1911) derived the Lorentz
transformation from the principle of relativity and the group property, with one free
constant; Newton's Corollary VI already treats a uniform field as a change of frame. Where
general relativity needed curved space, the engine fails: half the 1919 bending, Cassini's γ,
all of Mercury. It only bounds the cosmological constant, 16 orders of magnitude loosely.
And no derivation, by any program, could reach the discoveries since 1899 that needed new
observations, such as superconductivity (1911), the expanding universe (1929), fission
(1938) and the cosmic microwave background (1965). The next step would be a third rule
that lets the symmetry depend on place (gauging the translations), which is where curvature
comes from; it is not built.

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
| G0: firewall | A hand-audited sample of 200 accepted books has fewer than 1% leaks; secret-sharer exposure rises with repeats; no cartridge beats chance on contingency canaries after its cutoff, while it does beat chance before; every cartridge's training record replays, segment by segment with its routing witness on another machine, to its checkpoints within the tolerance measured on that machine |
| G1: reward | Over 200 historical ideas per base year, written in period vocabulary and pre-registered: discoveries beat fads and the trend follower on the stance-contrast reward at p < 0.01; the reward beats the blind lexical baseline; split-half stability is at least 0.9; and Erase-X lowers X's score for most discoveries whose score is significant (z ≥ 3) |
| G1b: links | The core's concept similarity adds at least 0.02 AUC to the Swanson engine's graph combiner on the 1850 and 1870 slices |
| G2: labs | The proposer beats grammar search on samples-to-discovery, and history is not easier than complexity-matched random laws |
| G3: oracle | Sealed 2027 predictions beat a base-rate forecaster on Brier score |

---

## 9. What the CPU demo showed

Every number here comes from one run of `scripts/run_demo.py`: 27 minutes on 4 CPU cores,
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
| Complexity-matched controls | For grammar search (70% of historical runs, 62% of random laws of the same length) and the proposer (70%, 83%), history is not easier |
| Structured search | 39 of 39 lab runs with paradigm repair (grammar search and the proposer: 23 each), and 61 of 65 over five fresh noise draws. It fails the prior check (below) |
| Hybrid search | 39 of 39 lab runs and 60 of 65 noise draws; on random laws 33 of 48, against 24 for the structured search alone. Pre-registered on 96 fresh laws: 74 against 56 (p = 4e-6), and history is still easier (33 of 33, p = 7e-4) |
| Paradigm repair | From its own Wien-like 1899 law to Planck's in 3 hypotheses, without being given the form |
| Vocabulary rule | The blind word-count baseline falls from AUC 1.00 on the development panel to 0.58 on the period-worded panel |
| Swanson engine | AUC 0.81 over 639,118 unlinked concept pairs; the top 1000 hold 12 times the base rate of real 1851-1870 links |
| Replay audit | Bit-exact on CPU; catches one swapped 128-token sequence among 245,760 and finds its segment, while the replica test gives that cartridge p = 0.29. Across thread counts, with the routing witness, every one-sequence leak lands at least 8,000 times above the honest floor (without it, 2.5 times) |
| Attribution (H5) | For 17 of 23 discoveries, the idea's gradient points at the future books that mention its subject (p = 0.017) |
| Jump engine (symbolic, not the language model) | From 16 inputs dated 1899 or earlier: the Galilei algebra bends two ways; the 1886 water drag (29σ) and the 1887 null result (agreeing at 0.75σ) take it to Poincaré, and Eötvös's bound promotes the equivalence principle. Registered predictions pass for the CERN muons (z = −0.94, −0.99), E = mc² (−0.92) and the Pound–Rebka redshift (+0.44) |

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
   then MDL preferred a different law. The structured search (section 5) solves 39 of 39,
   but see item 9.
7. **The judge failed its pre-registered test** (section 4): H1 to H4 failed, H5 passed.
   Prospective Influence ranks fads above discoveries, and so does the in-context judge. An
   exploratory look at durability (the change in z from the first to the third window), not
   pre-registered, does no better (AUC 0.45).
8. **Statistical leak audits are not enough.** Calibrated against eight cartridges
   retrained with fresh seeds, a loss test catches every leak of 30,720 tokens or more, but
   of two leaks of 6,144 tokens it catches one and misses the other. It raises false alarms
   on clean seeds (training noise has heavy tails), and flags unseen books from 1807-1830 as
   if they came from 1851-1870. The random-halves test of dataset inference catches none of
   the leaks at this size.
9. **The structured search fails its own prior check** (section 5): 33 of 33 historical runs
   against 24 of 48 random laws of the same length (p = 1e-7). Its families encode
   what physicists already knew. The hybrid search raises the random-law score to 33 and
   narrows the gap (p = 1e-4) without closing it, so gate G2 is not yet met. A
   pre-registered confirmation on 96 fresh laws agrees: the hybrid solves 74 of them,
   against 33 of 33 historical runs (p = 7e-4).
10. **The stance contrast did not rescue the judge** (section 4). In its pre-registered test
    the four hypotheses about the judges failed (best AUC 0.58, p = 0.20) and the check on
    the negations passed. Fads no longer beat discoveries, but nothing significant replaced
    the inversion.
11. **The jump engine cannot curve space** (section 7). Its equivalence principle gives
    half the 1919 bending (z = +9.2 at Sobral, +2.5 at Príncipe), γ = 0 against Cassini's 1,
    and nothing for Mercury, all registered as expected failures. Its bound on the
    cosmological constant is 16 orders of magnitude above the measured value.
12. **The jump test is not blind.** Its search space and rules were chosen by someone who
    knew relativity, and the later measurements were known when it was registered. The
    counterfactual worlds show that the rule follows the data, not that anyone in 1899
    would have written it.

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
8. **The development panel gave its answers away.** A word count with no model separated it
   perfectly, because the discoveries were written in words that became common later. Fix:
   the vocabulary rule and pre-registration (section 4).
9. **A reward for predicting the future's text pays fads.** Later books discuss refuted ideas
   at length. Fix (tested; not enough at 2.4M): the stance contrast (section 4).
10. **Loss tests cannot tell 'trained on something extra' from 'trained on the future',**
    and one model is one draw of training noise. Fix: the replay audit (section 3).
11. **A strong law search can be strong because it knows the answers.** The structured
    families solve history and fail on random laws. Fix: report the complexity-matched
    prior check next to every lab score, and escalate to a general search when the era's
    own data reject the simple families (the hybrid search, section 5).
12. **Our first replay demonstration did not test what it claimed.** It reported that replay
    caught a cartridge that saw "about 113 leaked tokens" of one short book. That was the
    expected count. The run drew no leaked batch at all: the replay failed only because
    mixing in a second stream changes the random draws, so every batch differed. The token
    counts in the statistical trials were expectations too: the two smallest leaks, reported
    as 4,500 and 3,810 tokens, each drew 6,144. Fix: `leak_finetune` counts the
    batches actually drawn, and the replay is tested with a single swapped sequence and
    every random draw unchanged (section 3).
13. **A replay quietly rewrote its own evidence.** PyTorch's optimizer keeps the tensors it
    is given when it loads a state, so replaying a segment changed the stored checkpoint's
    moments, and a second audit disagreed with the first by 100%. Fix: load a copy, check
    every checkpoint's hash before and after each replay, and test by auditing twice.
14. **Sparse memory turns rounding noise into jumps.** Replayed on other thread counts,
    five of eight honest segments landed within 2e-5 of their checkpoints, and one segment
    landed 2.35e-3 away on both: a near-tie among memory slots had flipped. Fix: the routing
    witness (section 3), under which every honest segment lands within 6.9e-7.
15. **Python's string hashing changed a result.** Two runs of the demo agreed to the last
    digit everywhere except the Swanson engine, where ties between concepts were broken in
    the order of a set of strings, which Python shuffles in every new process: two pairs in
    the top list swapped places and one AUC moved in the sixth decimal. Fix: break ties by
    the word, and test the selection under three hash seeds.
16. **Numbers drift between sources, and primary sources have slips.** Michelson's 1879
    speed of light is often quoted as 299,910 ± 50 km/s; his report gives 299,944 ± 51 in
    vacuo. Michelson and Morley's 1886 paper gives the wavelength as ".00057 cm", ten times
    the 570 nm their own numbers need. Fix: every input of the jump test names its source,
    quotes the sentence where a number is taken from one, and notes how it was read.
17. **Answers hide in convenience code.** The first jump engine typed in a boost matrix and
    the two directions to bend. Fix: the boost is the exponential of the algebra's own
    bracket, the directions are the cocycles that are not coboundaries, and a test checks
    that the engine finds both directions by itself.

### What this changes for the 0.4B run

- Build the 200-idea panel per base year before training anything, in period vocabulary,
  and pre-register it. It is the cheapest part, and G1 needs it.
- Write each idea's negation with it, before anything is scored, differing by one word (our
  trend template changed two).
- Record every training run for replay, with checkpoints and the routing witness, and measure
  the replay floor on the auditor's hardware before setting the tolerance.
- Report every reward with its split-half stability, and don't trust a ranking whose
  stability is below 0.9.
- Use the implant probe as a diagnostic, never as a reward.
- Run Erase-X only on ideas whose score is significant (z ≥ 3).
- Report every law-search score next to its complexity-matched prior check.

---

## 10. Repository map

| Path | What |
|---|---|
| `hindsight/clock.py` | Windows, Taint, `TemporalLeakError`, prequential windows |
| `hindsight/data/` | Document model, PG-19 adapter and source catalogue, Archaeology Stack, period tokenizer, token shards and dedup, canaries |
| `hindsight/model/chronoformer.py` | Core, Time Cartridge, Reasoner LoRA, Provenance Ledger |
| `hindsight/train/` | Rolling clock (`pretrain.py`), prequential GRPO (`rl.py`) |
| `hindsight/reward/` | Delta Maps, Foresight Alpha v2 with Council, Word-Salad, Implant, Erase-X; Prospective Influence (`influence.py`); the vocabulary rule and pre-registration (`panel.py`) |
| `hindsight/audit/` | Contingency canaries, exposure, memorise-then-forget; leak power and replica tests (`leak_power.py`); replay audit, segment replay and the routing witness (`replay.py`) |
| `hindsight/labs/` | Law DSL and MDL, 14 era worlds, Microverse, neural proposer, search; structured search, paradigm repair and the hybrid search (`structured.py`) |
| `hindsight/links/` | The Swanson engine |
| `hindsight/jump/` | The jump engine: kinematical algebras, their deformations and cohomology (`algebra.py`), kinematics derived from a bent algebra (`kinematics.py`), the equivalence principle and its consequences (`gravity.py`), the two rules and the run (`engine.py`), the scorer, the only reader of later measurements (`score.py`) |
| `hindsight/cli.py` | The `hindsight` command: `judge`, `links`, `lab`, `demo`, `confirm`, `jump`, `page` |
| `hindsight/arena/`, `hindsight/oracle/` | Einstein Arena, Sealed Oracle |
| `scripts/` | `fetch_corpus.py`, `run_firewall.py`, `train_clock.py`, `train_proposer.py`, `run_demo.py`, `compare_panels.py` (reward stability between runs), `build_page.py` (the one-page explainer), `pi_select.py` (choosing the judge's settings), `confirm_panel.py` (the pre-registered test), `stance_panel.py` (the pre-registered stance test), `confirm_hybrid.py` (the pre-registered test of the hybrid search), `segment_replay.py` (the replay floor and the routing witness), `jump_test.py` (registers and scores the jump test) |
| `configs/` | The 0.4B config, the confirmation panel and its pre-registration; the jump test's dated inputs, questions, later measurements and pre-registration (`jump_*.json`, `prereg_jump.json`) |
| `reports/` | The judge's selection runs and the confirmation's results; the jump test's predictions and score (`jump_predictions.json`, `jump_1899.json`) |
| `runs/` | `clock/` and `proposer/` (trained models), `demo/` (report, results, page), `first_run/` (the first reward panel), `clock_lowlr/` (cartridges before the memory-value fix, used by the ablation), `logs/`, `debug/` |

---

## 11. Literature this version draws on

- Point-in-time and vintage models: He et al., ChronoBERT and ChronoGPT (2025); Drinkall et
  al., TimeMachineGPT (2024); Cheng et al., Dated Data (2024); Lazaridou et al., Mind the Gap
  (2021); Dhingra et al., Time-Aware Language Models as Temporal Knowledge Bases (2022).
- Influence: Pruthi et al., TracIn (2020); Xia et al., LESS (2024); Chang et al., Scalable
  Influence and Fact Tracing, TrackStar (2025); Grosse et al., Studying Large Language Model
  Generalization with Influence Functions (2023).
- Membership and leakage: Das, Zhang and Tramer, Blind Baselines Beat Membership Inference
  Attacks (2024); Duan et al., Do Membership Inference Attacks Work on Large Language Models?
  (2024); Maini et al., LLM Dataset Inference (2024); Carlini et al., The Secret Sharer
  (2019); Kandpal et al., Deduplicating Training Data Mitigates Privacy Risks (2022); Jia et
  al., Proof-of-Learning (2021).
- Statistics: Donoho and Jin, Higher Criticism (2004).
- Discovery of links: Swanson, Fish Oil, Raynaud's Syndrome, and Undiscovered Public
  Knowledge (1986); Yetisgen-Yildiz and Pratt, A New Evaluation Methodology for
  Literature-Based Discovery Systems (2009); Krenn et al., Science4Cast (2023); Krenn and
  Zeilinger, SemNet (2020); Tshitoyan et al., Unsupervised Word Embeddings Capture Latent
  Knowledge (2019); Sourati and Evans, Accelerating Science with Human-Aware AI (2023).
- Discovery of laws: Langley, BACON (1977); Udrescu and Tegmark, AI Feynman (2020); La Cava
  et al., SRBench (2021); Guimera et al., A Bayesian Machine Scientist (2020); Cornelio et al.,
  AI Descartes (2023).
- Description length: Blier and Ollivier, The Description Length of Deep Learning Models
  (2018); Dawid, prequential analysis (1984).
- Forecasting science: Luo et al., BrainBench (2024).
- Jumps: Zahavy, Position: LLMs Can't Jump (ICML 2026); Einstein's letter to Solovine (1952).
- Kinematics as deformation: Inönü and Wigner, On the Contraction of Groups and Their
  Representations (1953); Gerstenhaber, On the Deformation of Rings and Algebras (1964);
  Nijenhuis and Richardson, Deformations of Lie Algebra Structures (1967); Bacry and
  Lévy-Leblond, Possible Kinematics (1968); Dyson, Missed Opportunities (1972);
  Figueroa-O'Farrill, Kinematical Lie Algebras via Deformation Theory (2018).
- Relativity from symmetry: Ignatowski (1910); Frank and Rothe (1911); Lévy-Leblond, One More
  Derivation of the Lorentz Transformation (1976); von Laue on Fresnel's drag (1907); Thomas,
  The Motion of the Spinning Electron (1926); Einstein on the equivalence principle (1907,
  1911); Soldner on the deflection of light (1801).
- The jump test's data: Newton, Principia (1687); Fraunhofer (1817); Michelson (1880);
  Newcomb (1882); Michelson and Morley (1886, 1887); Eötvös (1890); Lorentz (1895); Bailey
  et al. (1977); Rainville et al. (2005); Pound and Rebka (1960); Dyson, Eddington and
  Davidson (1920); Bertotti, Iess and Tortora (2003); Planck Collaboration (2020).
