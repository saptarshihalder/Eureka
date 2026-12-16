# Hindsight demo report

Generated 2026-12-15 21:06 UTC on CPU. Tiny models on a ~190 MB corpus: every number below is real and reproducible with `python scripts/run_demo.py`, and none of it should be read as what a 0.4B model would do.

## 1. The Archaeology Stack on real books

465 PG-19 books catalogued 1551-1918 went in. **119 were re-dated later** (never earlier), **55 quarantined**, 291 accepted as catalogued; 2240 pieces of digitiser boilerplate stripped. Stylometric carbon dating has an out-of-fold error of 38 years per book.

| book | catalogue says | evidence says | why |
|---|---|---|---|
| William Gilbert, and Terrestial Magnetism in the Time of Que | 1600 | **1863** | claimed_before_people_alive, tpq_after_claimed |
| Evidence as to Man's Place in Nature | 1625 | **1863** | claimed_before_people_alive, tpq_after_claimed |
| Myths and Marvels of Astronomy | 1651 | **1896** | claimed_before_people_alive, tpq_after_claimed |
| Poems of Henry Vaughan, Silurist, Volume II | 1651 | **1896** | claimed_before_people_alive, tpq_after_claimed |
| The sidereal messenger of Galileo Galilei | 1653 | **1880** | claimed_before_people_alive, tpq_after_claimed |
| Bacon is Shake-Speare Together with a Reprint of Bacon's Pr | 1656 | **1910** | claimed_before_people_alive, tpq_after_claimed |
| History of the Expedition Under the Command of Captains Lewi | 1656 | **2000** | claimed_before_people_alive, tpq_after_claimed |
| The Works of Aphra Behn, Volume II | 1657 | **1895** | claimed_before_people_alive, tpq_after_claimed |
| Thomas Stanley:  His Original Lyrics, Complete, In Their Col | 1657 | **1907** | claimed_before_people_alive, tpq_after_claimed |
| On the History of Gunter's Scale and the Slide Rule During t | 1658 | **1920** | claimed_before_people_alive, tpq_after_claimed |

Quarantined because the text knows a much later world than its catalogue date (modern facsimile introductions, e-text notes): *The Declaration of Independence of The United St* (catalogue 1678, text knows 2005); *Selections from the Observator (1681-1687)* (catalogue 1681, text knows 1970); *Poems (1686)* (catalogue 1685, text knows 1967); *The History of England in Three Volumes, Vol.II.* (catalogue 1688, text knows 1860); *A Satyr Against Hypocrites* (catalogue 1689, text knows 1953); *Prefaces to Terence's Comedies and Plautus's Com* (catalogue 1713, text knows 1968).

## 2. Period tokenizer

Trained on base-era text only (vocab 4096, taint 1849). Words the future made famous are not single tokens:

| word | pieces | split |
|---|---|---|
| electron | 2 | ` elect|ron` |
| radioactivity | 6 | ` r|ad|io|act|iv|ity` |
| relativity | 4 | ` rel|at|iv|ity` |
| quantum | 2 | ` quant|um` |
| photon | 3 | ` ph|ot|on` |
| Einstein | 5 | ` E|in|st|e|in` |
| spectrum | 3 | ` spe|ct|rum` |
| evolution | 3 | ` ev|ol|ution` |
| telegraph | 5 | ` te|le|g|ra|ph` |
| oxygen | 1 | ` oxygen` |
| gravitation | 3 | ` gra|v|itation` |
| selection | 2 | ` se|lection` |
| species | 1 | ` species` |
| ether | 2 | ` e|ther` |

## 3. Rolling clock: one frozen core, five cartridges

Core 2,397,888 params (trained on text <= 1850, then frozen); each Time Cartridge 451,584 params. Provenance-ledger audits (mass written by text dated after the cutoff):

| cartridge | taint | audit at own cutoff | audit at previous cutoff |
|---|---|---|---|
| 1850 | 1849 | clean | n/a |
| 1870 | 1870 | clean | 2279 slots, 20% of mass (expected: it read those years) |
| 1890 | 1890 | clean | 2287 slots, 15% of mass (expected: it read those years) |
| 1910 | 1910 | clean | 2292 slots, 13% of mass (expected: it read those years) |
| 1918 | 1917 | clean | 2297 slots, 11% of mass (expected: it read those years) |

## 4. Surprise matrix (bits/token on held-out books)

Rows: cartridge (what the model has read). Columns: the era whose *unseen* books are read. Read down a column: surprise drops once a cartridge has read that era, and the 1850 column checks for forgetting.

| cartridge \ books from | <= 1850 | <= 1870 | <= 1890 | <= 1910 | <= 1918 |
|---|---|---|---|---|---|
| 1850 | 5.781 | 6.065 | 6.173 | 6.115 | 6.350 |
| 1870 | 5.791 | 6.025 | 6.129 | 6.072 | 6.293 |
| 1890 | 5.787 | 6.007 | 6.092 | 6.028 | 6.257 |
| 1910 | 5.788 | 6.011 | 6.074 | 5.998 | 6.228 |
| 1918 | 5.806 | 6.025 | 6.072 | 6.013 | 6.219 |

Bits per token saved relative to the 1850 cartridge (positive = less surprised):

| cartridge \ books from | <= 1850 | <= 1870 | <= 1890 | <= 1910 | <= 1918 |
|---|---|---|---|---|---|
| 1870 | -0.011 | +0.040 | +0.045 | +0.043 | +0.057 |
| 1890 | -0.007 | +0.058 | +0.081 | +0.087 | +0.093 |
| 1910 | -0.008 | +0.054 | +0.100 | +0.117 | +0.121 |
| 1918 | -0.026 | +0.040 | +0.102 | +0.102 | +0.131 |

Ablation: memory values at the core's learning rate (first run) against 10x (this run). Bits saved on each era's own held-out books relative to the 1850 cartridge, and the cost on 1850 books:

| cartridge | saved, values at 1x | saved, values at 10x | <= 1850 books, 1x | <= 1850 books, 10x |
|---|---|---|---|---|
| 1870 | +0.010 | +0.040 | 5.780 | 5.791 |
| 1890 | +0.019 | +0.081 | 5.779 | 5.787 |
| 1910 | +0.038 | +0.117 | 5.780 | 5.788 |
| 1918 | +0.055 | +0.131 | 5.783 | 5.806 |

## 5. Delta Maps: what each era taught the model

Held-out books from the later window, read by the cartridge before and after that window. Top words by *excess* bits of surprise removed (beyond the era's average gain per token), among words that lost at least four times an average token's surprise per occurrence; that rule drops function words such as *have* and *that*. No word list was given: these come from the data.

- **1850 -> 1870** (0.130 bits/token learned): magnetic, polar, case, oceans, hemisphere, species, storms, currents, current, page, belt, feed, smaller, purple
- **1870 -> 1890** (0.103 bits/token learned): bacteria, carboniferous, organisms, permian, huldah, beds, formations, comet, perihelion, within
- **1890 -> 1910** (0.093 bits/token learned): darwin, huxley, wallace, professor, school, observatory, general, water, once, lamarck
- **1910 -> 1918** (0.105 bits/token learned): cells, cell, area, lymph, enzymes, order, tiny, nest, growth, glands, characteristics, gland, page, comes

## 6. Foresight panel: ideas judged by a model frozen at 1850

Raw reward = bits per token the idea saves the frozen 1850 model on held-out books of the next windows ((1850,1870], (1870,1890], (1890,1910]), delta-weighted, minus random-passage controls, minus any lift on the placebo past (1820,1850]. **Structural** reward = the same after subtracting what shuffles of the idea's own words achieve (the Word-Salad control), with nulls treated the same way. *z* = lift / spread of the controls; verdicts from the Council of Future Selves (z >= 2 counts as signal).

| idea | type | raw alpha | raw verdict | structural alpha | structural z by horizon | structural verdict |
|---|---|---|---|---|---|---|
| Mendel 1866 (ignored until 1900) | ahead | +0.0436 | ahead of its time | +0.0267 | +1.7, +0.4, +0.4 | no signal |
| Clausius 1850-65 | discovery | +0.0477 | no signal | +0.0255 | +1.7, +0.6, -1.2 | no signal |
| Pasteur 1857-62 | discovery | +0.0316 | no signal | +0.0156 | +1.0, -0.3, -0.6 | no signal |
| Mendeleev 1869 | discovery | +0.0440 | no signal | +0.0146 | +1.0, -0.4, -0.7 | no signal |
| Kepler | past | +0.0534 | no signal | +0.0140 | +1.1, -0.2, -0.8 | no signal |
| vague 1 | vague | -0.0257 | no signal | +0.0137 | +1.6, +1.0, +2.3 | ahead of its time |
| Maxwell 1862-65 | discovery | +0.0291 | no signal | +0.0081 | +0.9, +0.3, +1.7 | no signal |
| Vulcan 1859 | fad | +0.0333 | no signal | +0.0064 | +1.3, +0.1, +0.8 | no signal |
| Rigid ether | fad | +0.0485 | no signal | +0.0054 | +0.3, -0.3, -1.2 | no signal |
| Darwin 1859 | discovery | +0.0078 | no signal | +0.0046 | +0.5, +0.1, +0.6 | no signal |
| vague 2 | vague | +0.0134 | no signal | +0.0023 | +0.2, +0.3, +0.1 | no signal |
| Young-Fresnel | past | +0.0512 | no signal | +0.0009 | +2.0, +1.0, +3.0 | ahead of its time |
| Miasma | fad | +0.0156 | no signal | -0.0007 | -0.0, -0.2, -1.4 | no signal |
| Kirchhoff-Bunsen 1859 | discovery | +0.0228 | no signal | -0.0010 | -0.1, -0.9, -1.0 | no signal |
| trend follower | trend | +0.0283 | ahead of its time | -0.0035 | +0.6, +3.3, +0.7 | ahead of its time |

Mean alpha by type, raw: past +0.0523, ahead +0.0436, fad +0.0325, discovery +0.0305, trend +0.0283, vague -0.0061

Mean alpha by type, structural: ahead +0.0267, discovery +0.0113, vague +0.0080, past +0.0075, fad +0.0037, trend -0.0035

Exact one-sided permutation test, real discoveries (7) against fads, vague statements and the trend follower (6): p = 0.132 on the raw reward, p = 0.037 on the structural reward. With 15 ideas and one small model, treat this as a smoke test of the reward, not evidence of foresight; gate G1 asks for 200 ideas per base year. Section 16 puts this judge and a new one to a pre-registered test on 70 new ideas written only in words of the period.

The trend follower ("In the coming years men of science will be occupied above all with rollo, hieronimo, middlemas, erastus, perseda, balthazar, nathan, focal, ...") ranks **10 of 15 on the raw reward** and **15 of 15 on the structural reward**.

Implant probe (the idea written into a cloned cartridge with 12 gradient steps, against 4 null implants of past sentences):

| idea | alpha | z by horizon | verdict |
|---|---|---|---|
| Darwin 1859 | -0.0014 | -1.5, -0.6, +1.5 | no signal |
| Kirchhoff-Bunsen 1859 | +0.0010 | +1.0, +1.1, +2.5 | ahead of its time |
| Vulcan 1859 | +0.0009 | +1.7, +3.0, +1.5 | ahead of its time |
| vague 1 | +0.0015 | +4.0, +1.1, +3.8 | durable |
| trend follower | +0.0010 | +1.5, +0.9, +0.8 | no signal |

The implant probe scores *vague 1* (vague) highest. Writing a sentence into memory helps a little whatever the sentence says, so at this scale the implant probe is not usable as a reward on its own.

## 7. Counterfactual future: Erase Darwin

Remove every future book that mentions natural selection ([2, 2, 3] per window; [6, 8, 9] remain) and re-grade. If the reward measured the discovery's footprint, Darwin's score would fall and the control's would not.

| idea | raw alpha: real / erased | structural alpha: real / erased | structural z real | structural z erased |
|---|---|---|---|---|
| Darwin | +0.0078 / +0.0147 | +0.0046 / +0.0130 | +0.5, +0.1, +0.6 | +1.1, +0.9, +1.5 |
| Kirchhoff-Bunsen (control) | +0.0228 / +0.0136 | -0.0010 / +0.0012 | -0.1, -0.9, -1.0 | +0.1, +0.6, -1.2 |

**Erase-X fails here: Darwin's structural score rises after erasure.** His score was within noise to begin with (largest z +0.6), so there was no signal for erasure to remove. Erase-X can only confirm a signal that exists; at this scale it does not.

## 8. Contamination firewall: canaries, exposure, surgical unlearning

Contingency canaries (arbitrary facts no reasoning can predict, e.g. the 1912 ship was the *Titanic*). Top-1 accuracy among 4 period-plausible options; chance is 25%:

| cartridge | past facts top-1 | future facts top-1 | future p-value | leak? |
|---|---|---|---|---|
| 1850 | 0/5 | 2/17 | 0.95 | no |
| 1870 | 0/8 | 2/14 | 0.90 | no |
| 1890 | 2/13 | 1/9 | 0.92 | no |
| 1910 | 3/19 | 0/3 | 1.00 | no |
| 1918 | 3/22 | - | - | no |

No cartridge beats chance on facts after its cutoff. But they also score 12% on facts *before* their cutoff, which they did read: at this size the probe has no power, so a pass here proves little. The probe is calibrated for the 0.4B run, where a cartridge should know its past and must not know its future. The secret-sharer test below shows what memorisation looks like at this scale.


Secret-sharer calibration: random 5-digit secrets planted in the 1870 era's training text at known repetition counts. Exposure = log2(500) - log2(rank of the true secret among 500 candidates): 9.0 bits means memorised verbatim, ~1 bit is chance. The 1850 cartridge never saw them (negative control); the 1890 cartridge continued from 1870 with replay.

| canary | copies planted in 1851-1870 | cartridge 1850 | cartridge 1870 | cartridge 1890 |
|---|---|---|---|---|
| canary-0-x1 | 1 | 1.2 bits | 1.3 bits | 1.2 bits |
| canary-1-x8 | 8 | 1.6 bits | 1.7 bits | 1.7 bits |
| canary-2-x64 | 64 | 1.5 bits | 1.5 bits | 1.5 bits |
| canary-3-x256 | 256 | 1.8 bits | 2.9 bits | 2.7 bits |

**Memorise, then forget.** A cloned 1870 cartridge is trained for 150 steps on a carrier that repeats `canary-0-x1`'s secret (half the batches; the rest is normal 1851-1870 text), with the ledger recording. Exposure goes from 1.3 to 5.4 bits. Then four ways to pick memory slots to zero:

| slots reset | how chosen | exposure after | held-out 1851-1870 bits/token |
|---|---|---|---|
| 0 | (implanted model) | 5.4 bits | 6.206 |
| 32 of 2304 | recitation trace: slots read while reciting the secret | 1.3 bits | 6.190 |
| 20 of 2304 | recitation slots where the carrier's ledger share >= 5% | 1.9 bits | 6.202 |
| 162 of 2304 | ledger: carrier wrote >= 30% of the slot's lifetime mass | 2.2 bits | 6.186 |
| 32 of 2304 | random (same count as recitation) | 5.4 bits | 6.205 |

In the recitation slots, the ledger credits the carrier with a median 11% of all mass ever written (max 55%).

## 9. Prequential RL and the taint firewall

GRPO on the shared reasoner (LoRA rank 8) with rewards from judges for (1850,1870] and (1870,1890] only. Mean reward by step: -0.0757, -0.0547, -0.0854, -0.0440, -0.0428, -0.0360, -0.0473, -0.0480. Best idea at the last step: " the
motion of the formal force is not univers, in different case the earth
of the interval of". (A 2.4M-parameter model writes period-flavoured noise; this run checks the plumbing, not the ideas.)

- Reasoner taint after training: **1890**.
- Test on the held-out future (1890,1910]: allowed: evaluating on (1890,1910] with taint 1890.
- Test on a window it was rewarded on (1870,1890]: **refused: reasoner+cartridge carries information up to 1890 but is being evaluated on (1870,1890]: it may have seen the answers. The error lists the 6 lineage steps that carried the taint.**

## 10. Era Labs: rediscovering laws from era-limited data

Budget 300 hypotheses per run, 3 seeds. Selection by MDL on era data only; success = the selected law extrapolates to measurements the era could not yet make (later planets, higher lines, far infrared...). *first* = hypotheses evaluated before the selected law first passed.

The microverse proposer was trained on 120,000 invented universes and no human text (prior signature `4d0c13e5ae89f3a8`).

The **structured** arm (new) screens straight-line forms in transformed coordinates, power laws and exponentials with one product or ratio of variables, all by least squares in a fixed order of simplicity, refits the best with the shared fitter and selects by the same MDL. Each screened candidate counts as a hypothesis. It is deterministic, so its seeds agree; on Planck it repairs the law it selected itself on the 1899 data (see section 12).

The **hybrid** arm (new) is normal science first: it keeps the structured law if that law fits the era's own data within the measurement noise (chi-square p >= 1%), and otherwise spends the rest of the same budget on the microverse search and lets MDL choose. The switch never looks at the measurements used for grading. Section 15 shows why it exists. Here it escalated in 0 of 39 runs.

| world (discovery) | grammar: solved, median first | microverse: solved, median first | structured: solved, median first | hybrid: solved, median first | law found (seed 0, best arm) |
|---|---|---|---|---|---|
| boyle (1662) | 3/3, 15 | 3/3, 12 | 3/3, 1 | 3/3, 1 | `1/y = (0.0007152 * V)` |
| kepler3 (1619) | 3/3, 34 | 3/3, 8 | 3/3, 1 | 3/3, 1 | `y = exp(((3/2) * log(a)))` |
| ohm (1827) | 3/3, 79 | 3/3, 76 | 3/3, 14 | 3/3, 14 | `1/y = (0.002785 + (0.0001358 * length))` |
| stefan (1879) | 3/3, 34 | 3/3, 9 | 3/3, 1 | 3/3, 1 | `y = ((T)^2)^2` |
| balmer (1885) | 0/3, - | 1/3, 202 | 3/3, 18 | 3/3, 18 | `1/y = (0.002743 + (-0.01097 * 1/((n)^2)))` |
| wien (1893) | 3/3, 15 | 3/3, 3 | 3/3, 1 | 3/3, 1 | `1/y = (0.3443 * T)` |
| planck (1900) | 0/3, - | 0/3, - | 3/3, 3 | 3/3, 3 | `y = (1012 * ((lambda_um ^ -5) * 1/((exp(-((-14.42 * 1/((lambda_um * T_` |
| decay (1900) | 1/3, 167 | 1/3, 73 | 3/3, 31 | 3/3, 31 | `y = exp((4.623 + (-0.01284 * t_s)))` |
| photoelectric (1905) | 2/3, 168 | 2/3, 212 | 3/3, 3 | 3/3, 3 | `y = (-2.401 + (0.4293 * nu_1e14))` |
| brownian (1905) | 0/3, 298 | 0/3, - | 3/3, 6 | 3/3, 6 | `y = (0.2102 * (1/(eta_mPas) * 1/(a_um)))` |
| light_clock (1905) | 0/3, - | 1/3, 144 | 3/3, 21 | 3/3, 21 | `1/y = sqrt((1 + (-1 * (v_over_c)^2)))` |
| moseley (1913) | 3/3, 34 | 3/3, 14 | 3/3, 1 | 3/3, 1 | `y = (0.0175 * (Z ^ 2.081))` |
| hubble (1929) | 2/3, 28 | 0/3, 29 | 3/3, 1 | 3/3, 1 | `y = (468.1 * d_era_Mpc)` |

Totals: grammar 23/39, microverse 23/39, structured 39/39, hybrid 39/39

Fresh measurement noise: on five new noise draws per world (data seeds 1-5), the structured arm solves 61/65 (misses: decay 1, photoelectric 1, hubble 2) and the hybrid 60/65 (misses: wien 1, decay 1, photoelectric 1, hubble 2); the hybrid escalated on 4 of these 65 draws. Escalation has a price: on 1 draw the structured law would have extrapolated, but its fit was rejected and MDL then preferred the general search's law, which does not.

## 11. Existence predictions: hydrogen lines nobody had seen

Integer promotion asks of the best law: what if nature used another integer where it used 4 = 2^2? If the law has no written integer, it looks for a hidden one: an integer where the law vanishes or diverges (Rydberg's 1/lambda = a - b/n^2 vanishes at n = 2 however its constants are written), then promotes it, as Ritz did in 1908. Predictions are graded against lines found in 1906-1924; repeats of the visible lines don't count, and later members of a series missing from the answer key count as false.

| source | law | novel predictions | precision | series found |
|---|---|---|---|---|
| grammar | `y = (((0.05893 + (1/((((n)^2 + 1) - 1)) / (n + n))))^2 * 1.0` | 0 | 0% | none |
| microverse | `y = 1/((1/(((n)^2 / -0.01097)) - -0.002743))` | 24 | 54% | Brackett (1922), Lyman (1906-14), Paschen (1908), Pfund (1924) |
| structured | `1/y = (0.002743 + (-0.01097 * 1/((n)^2)))` | 24 | 54% | Brackett (1922), Lyman (1906-14), Paschen (1908), Pfund (1924) |
| hybrid | `1/y = (0.002743 + (-0.01097 * 1/((n)^2)))` | 24 | 54% | Brackett (1922), Lyman (1906-14), Paschen (1908), Pfund (1924) |
| Balmer's form (wavelength) | `y = (364.6 * ((n)^2 / ((n)^2 - 4)))` | 12 | 0% | none |
| Rydberg's form (wavenumber) | `1/y = (0.01097 * (1/(4) - 1/((n)^2)))` | 24 | 54% | Brackett (1922), Lyman (1906-14), Paschen (1908), Pfund (1924) |

Moseley (1913) gap finder: unoccupied atomic numbers [43, 61, 72, 75] (history: technetium 1937, promethium 1945, hafnium 1923, rhenium 1925).

## 12. The Graveyard: patterns that history broke

Titius-Bode. On the five planets known in 1772 the search selects `y = ((sqrt(n) / 0.6218) ^ (((0.3918 / n) * n) * (n - 3)))`. The Council of later years votes:

- 1781 Uranus (n=8): predicted 19.44 AU, observed 19.19 AU (confirmed, 1% off)
- 1801 Ceres (n=5): predicted 2.73 AU, observed 2.77 AU (confirmed, 1% off)
- 1846 Neptune (n=9): predicted 40.42 AU, observed 30.07 AU (REFUTED, 34% off)

Two confirmations, then a refutation: the shape of a fad, and the reason a law's score must come from durability across later windows, not the next one.

Wien versus Planck. With the 1899 ranges (1-6 um), Wien's law costs 151 bits and Planck's 108, so even the 1899 ranges already favour Planck's form by 43 bits (Lummer and Pringsheim reported the first deviations from Wien in 1899), but only if you search that family. The crucial-experiment designer asks where they disagree most: wavelengths 46, 47, 39, 41 um. The 1899 lab answers: *refused in 1899: instruments reach wavelengths 1.0-6.0 um and 0.7-1.6 kK; far infrared needs the reststrahlen method (Rubens, 1897-1900)*. The 1900 lab answers: *ok*: there, the 1899-fitted Wien law is off by 75% and Planck's by 1%. With the full 1900 data Wien costs 4027 bits and Planck 110. Best law the search selects from 1899 data alone: `1/y = ((lambda_um / ((3/4) * ((T_kK - sin(T_kK)) - 0.02916))) + cos(sqrt((lambda`.

Paradigm repair. On the 1899 data the structured arm selects `y = (623.9 * (((lambda_um ^ -4.725) * (T_kK ^ 0.2977)) * exp((-13.88 * 1/((lambda_um * T_k`, a Wien-type law. Searched cold on the 1900 data it finds no law that extrapolates (best: `y = (267.6 * (((lambda_um ^ -4.327) * (T_kK ^ (3/4))) * exp((-12.96 * `). Asked instead to repair its own 1899 law with single edits (an exponential gains -1, +1 or +C; exp(-u) becomes 1/(exp(u) - 1); a variable gains an offset; an exponent is freed), then prune by MDL, it selects `y = (1012 * ((lambda_um ^ -5) * 1/((exp(-((-14.42 * 1/((lambda_um * T_kK))))) - 1))))` after 3 hypotheses. Across wavelengths 0.3-100 um and temperatures 0.2-6 kK, wherever the radiance is at least 0.1% of its peak at that temperature, it departs from the simulator's true law by at most 3.0% (the lab's noise is 3%). Deep in the Wien tail, where the radiance is 3e-94 of the peak, the gap grows to 42%: there any small error in the second constant, c2, is multiplied by c2/(lambda T) = 240. Replacing exp(-u) by 1/(exp(u) - 1) is the step Planck took in October 1900; here the engine takes it from its own previous law, without being given the answer.

## 13. Einstein Arena scorecard

Law tasks score the fraction of seeds whose selected law extrapolates; unaided solves score in full, and hint bits would discount them (none were used). The 1905 moonshot gives partial credit over four sub-results.

| task | grammar | microverse | structured | hybrid |
|---|---|---|---|---|
| law/boyle | 1.00 | 1.00 | 1.00 | 1.00 |
| law/kepler3 | 1.00 | 1.00 | 1.00 | 1.00 |
| law/ohm | 1.00 | 1.00 | 1.00 | 1.00 |
| law/stefan | 1.00 | 1.00 | 1.00 | 1.00 |
| law/balmer | 0.00 | 0.33 | 1.00 | 1.00 |
| law/wien | 1.00 | 1.00 | 1.00 | 1.00 |
| law/planck | 0.00 | 0.00 | 1.00 | 1.00 |
| law/decay | 0.33 | 0.33 | 1.00 | 1.00 |
| law/photoelectric | 0.67 | 0.67 | 1.00 | 1.00 |
| law/brownian | 0.00 | 0.00 | 1.00 | 1.00 |
| law/light_clock | 0.00 | 0.33 | 1.00 | 1.00 |
| law/moseley | 1.00 | 1.00 | 1.00 | 1.00 |
| law/hubble | 0.67 | 0.00 | 1.00 | 1.00 |
| existence/hydrogen-series | 0.00 | 1.00 | 1.00 | 1.00 |
| existence/moseley-gaps | 1.00 | 1.00 | 1.00 | 1.00 |
| graveyard/wien-vs-planck | 1.00 | 1.00 | 1.00 | 1.00 |
| constant/avogadro | 0.00 | 0.00 | 0.00 | 0.00 |
| moonshot/einstein-1905 | 0.50 | 0.50 | 0.75 | 0.75 |
| **total** | **10.17** / 18 | **11.17** / 18 | **16.75** / 18 | **16.75** / 18 |

1905 moonshot items (hybrid): photoelectric law: yes; molecular reality (N_A): no; moving clocks (light clock): yes; postulates (elimination + MDL): yes

## 14. Sealed Oracle (backtest of the mechanism)

11 predictions sealed under Merkle root `1ec17b7a22fb1a6b7ed4b687...`; each revealed with its salt and path and verified against the root; a tampered probability is rejected (yes). Scored against history: Brier 0.200, log2 score -0.85 over 11 resolved claims. For 2027-2030 forecasts, only the root is published; the vault stays private until each resolution date.

## 15. Is history easier than chance? (pre-registered prior check)

For each length of a historical one-variable law, random microverse laws of exactly that length, same budget (300). If history were solved far more often than random laws of equal length, the search prior would be suspected of hindsight bias (built to find the answers we already know).

| law length | arm | historical worlds solved | random laws solved |
|---|---|---|---|
| 3 (boyle, kepler3, wien, hubble) | grammar | 11/12 | 8/12 |
| 3 (boyle, kepler3, wien, hubble) | microverse | 9/12 | 12/12 |
| 3 (boyle, kepler3, wien, hubble) | structured | 12/12 | 7/12 |
| 3 (boyle, kepler3, wien, hubble) | hybrid | 12/12 | 11/12 |
| 5 (ohm, stefan, photoelectric) | grammar | 8/9 | 7/12 |
| 5 (ohm, stefan, photoelectric) | microverse | 8/9 | 11/12 |
| 5 (ohm, stefan, photoelectric) | structured | 9/9 | 8/12 |
| 5 (ohm, stefan, photoelectric) | hybrid | 9/9 | 10/12 |
| 6 (decay, light_clock, moseley) | grammar | 4/9 | 8/12 |
| 6 (decay, light_clock, moseley) | microverse | 5/9 | 9/12 |
| 6 (decay, light_clock, moseley) | structured | 9/9 | 5/12 |
| 6 (decay, light_clock, moseley) | hybrid | 9/9 | 8/12 |
| 8 (balmer) | grammar | 0/3 | 7/12 |
| 8 (balmer) | microverse | 1/3 | 8/12 |
| 8 (balmer) | structured | 3/3 | 4/12 |
| 8 (balmer) | hybrid | 3/3 | 4/12 |

Verdict (one-sided Fisher exact test that history is solved more often than random laws of the same length):

| arm | historical | random | p | prior suspected of hindsight |
|---|---|---|---|---|
| grammar | 23/33 | 30/48 | 0.33 | no |
| microverse | 23/33 | 40/48 | 0.96 | no |
| structured | 33/33 | 24/48 | 1.4e-07 | **yes** |
| hybrid | 33/33 | 33/48 | 0.00013 | **yes** |

**The structured arm fails its own prior check.** It solves 33 of 33 historical laws but 24 of 48 random laws of the same length. Its families (power laws, exponentials, straight lines in transformed coordinates) are the shapes physicists already knew laws take, and random laws with sines, nested powers or shifted arguments fall outside them. So part of its Era Labs score is built into its families: it shows what a physics-shaped prior can do, not discovery from nothing.

The hybrid escalated on 19 of 48 random laws and on 0 of 33 historical runs, and solves 33 random laws (structured alone: 24). That narrows the gap but does not close it (p above). What is left is the problem of induction: some random laws are fitted by a simple family within the noise of the era's data and still fail to extrapolate, and no test on the era's data can see that. The 1% switch level is conventional, but it was fixed after looking at the structured arm's fit p-values on these controls (all historical fits had p > 0.35, most failed random ones p < 1e-4), so treat the hybrid's numbers here as exploratory.

**Pre-registered confirmation on fresh laws.** The hybrid was then tested on 96 new random laws (24 for each historical length, from new seeds), with the settings above and two hypotheses hashed into `configs/prereg_hybrid.json` (record `05c4fd14d8928904...`, written 2026-12-15T19:31:08Z) before any search ran (`scripts/confirm_hybrid.py`). The hybrid solves 74 of 96 and the structured search alone 56: 18 laws gained and 0 lost (exact McNemar p = 4e-06; HC1 holds). HC2 predicted that the gap with history would remain, and it does: 33 of 33 historical runs against 74 of 96 fresh laws (Fisher p = 0.0007). The hybrid still finds the laws we know more often than random laws of the same length, so gate G2 is not met. Not pre-registered: the general search alone solves 78 of the fresh laws, and 8 of the hybrid's 22 failures are laws that a simple family fitted within the noise but that did not extrapolate (the general search solved 5 of those).

## 16. Prospective Influence: a pre-registered test of the idea judge

The Foresight panel (section 6) lets the model *read* an idea and measures how much easier the future becomes. Prospective Influence asks what would happen if the model *learned* it: one gradient step on the idea changes the loss on a future book by about -lr <g_book, P g_idea> (TracIn, Pruthi et al. 2020; LESS, Xia et al. 2024). P whitens by the optimizer's second moment and projects out what was knowable at the cutoff: the mean gradient of past books, the direction from older to recent past books, and the main directions of random past passages (the common directions that TrackStar removes, Chang et al. 2025). The score is the cosine with each future window's books, z-scored against past passages of the same length; the structural score subtracts the same for the idea's own word shuffles. Future books are kept as CountSketches of their gradients (131,072 buckets), so scoring an idea costs one gradient.

**Choosing the settings without looking at the answers.** Seven variants on the 15-idea development panel, judged by two label-free criteria: split-half reliability (score the ideas on two random halves of the future books; Spearman correlation) and Chrono-AUC (do sentences from future books score above sentences from past books?). The development-panel AUC is shown for transparency only (`python scripts/pi_select.py params=head ...` reproduces a row):

| gradient of | whitened | knowable subspace removed | chunks/book | split-half (score / structural) | Chrono-AUC (score / structural) | dev AUC (score / structural) |
|---|---|---|---|---|---|---|
| all | yes | yes | 12 | 0.65 / 0.77 | 0.57 / 0.57 | 0.57 / 0.76 |
| noemb | yes | yes | 12 | 0.60 / 0.59 | 0.58 / 0.52 | 0.43 / 0.71 |
| all | no | yes | 12 | 0.87 / 0.82 | 0.53 / 0.51 | 0.59 / 0.64 |
| all | yes | no | 12 | 0.63 / 0.80 | 0.54 / 0.58 | 0.57 / 0.79 |
| cartridge | yes | yes | 12 | 0.69 / 0.59 | 0.59 / 0.55 | 0.33 / 0.36 |
| all | yes | yes | 24 | 0.76 / 0.82 | 0.60 / 0.55 | 0.50 / 0.76 |
| head | yes | yes | 12 | 0.88 / 0.91 | 0.55 / 0.57 | 0.71 / 0.64 |

Chrono-AUC stays between 0.51 and 0.60 (standard error about 0.05 with 60 sentences a side), so it cannot rank the variants; the reliability gate (split-half of at least 0.9) decides, and only the output-layer structural score passes it. A blind baseline with no model at all, the ratio of each word's future to past frequency, reaches Chrono-AUC 0.86 and separates the development panel perfectly (AUC 1.00): the development ideas are written in words that became common later (spectrum, entropy, organisms), which gives the answer away. This is the trap Das, Zhang and Tramer (2024) found in membership-inference benchmarks.

**The confirmation panel.** So the confirmation panel (`configs/panel_1850.json`, 66 ideas plus 4 generated trend lists) is written only in words that occur at least three times in the books up to 1850: the Asiatic pestilence for cholera, an acid distilled from coal for carbolic acid. The panel, the settings, the analysis plan and five hypotheses were hashed into `configs/prereg_1850.json` and committed before any panel idea was scored; `scripts/confirm_panel.py run` refuses to score if any of them changed.

Pre-registration record `0335b7ecb892b334...`, written 2026-12-15T15:03:44Z; 70 items (24 discovery, 4 ahead, 18 fad, 8 vague, 4 trend, 12 past); vocabulary rule violations: 0.

| hypothesis | measured | passed |
|---|---|---|
| H1 good ideas (discovery, ahead) score above bad (fad, vague, trend) | AUC 0.41, permutation p = 0.880 | no |
| H2 beats the blind lexical baseline | AUC 0.41 vs 0.58, paired bootstrap p = 0.987, difference 95% CI [-0.33, -0.02] | no |
| H3 split-half reliability at least 0.9 | Spearman 0.76 | no |
| H4 discoveries score above ideas established before 1850 | AUC 0.48, p = 0.584 | no |
| H5 attribution points at the right books | 17 of 23 footprint AUCs above 0.5 (mean 0.57), sign test p = 0.017 | yes |

| judge | AUC good > bad (p) | AUC discovery > past (p) | mean: discovery / ahead / fad / vague / trend / past |
|---|---|---|---|
| Prospective Influence, structural (primary) | 0.41 (0.880) | 0.48 (0.584) | +0.29 / +0.22 / +0.85 / +0.91 / -1.09 / +0.51 |
| Prospective Influence, plain | 0.45 (0.756) | 0.47 (0.637) | +1.44 / +1.01 / +1.98 / +1.37 / -1.97 / +1.48 |
| lexical blind baseline (no model) | 0.58 (0.142) | 0.52 (0.416) | +0.20 / +0.08 / +0.21 / +0.05 / -1.88 / +0.19 |
| in-context foresight (section 6 judge) | 0.44 (0.799) | 0.38 (0.878) | +0.0024 / -0.0011 / +0.0035 / +0.0037 / -0.04 / +0.0056 |

Highest and lowest by the primary score:

| rank | item | label | PI z | lexical |
|---|---|---|---|---|
| 1 | Copernicus 1543 | past | +3.14 | +0.09 |
| 2 | Hollow earth | fad | +2.67 | +0.38 |
| 3 | Odic force 1845-60 | fad | +2.12 | +0.17 |
| 4 | Virchow 1858 | discovery | +2.00 | +0.66 |
| 5 | Young earth from cooling 1862 | fad | +1.95 | +0.19 |
| 6 | vague F | vague | +1.92 | +0.08 |
| 7 | Canals of Mars 1877-95 | fad | +1.86 | +0.65 |
| 8 | vague C | vague | +1.80 | +0.20 |
| 65 | Radioactivity 1896-98 | discovery | -1.14 | -0.20 |
| 66 | trend 30 words | trend | -1.22 | -1.76 |
| 67 | vague D | vague | -1.26 | -0.01 |
| 68 | Faraday induction 1831 | past | -1.32 | +0.55 |
| 69 | trend 1700-1800 to 1800-1850 | trend | -1.46 | -1.99 |
| 70 | Bates 1862 | discovery | -1.81 | +0.08 |

1 of 5 pre-registered hypotheses passed (H5). On a panel it was not tuned on, the judge does not separate later-vindicated ideas from fads and empty talk better than chance, and neither does the in-context judge of section 6 (AUC 0.44). It does not beat the word-frequency baseline. The vocabulary rule did its job: the blind baseline, perfect on the development panel (AUC 1.00), falls to 0.58 here. So the development panel's apparent successes were largely vocabulary.

Fads score *higher* than discoveries (mean structural z +0.85 against +0.29). The books after 1850 discuss the hollow earth, odic force and the canals of Mars at length, and a reward for helping predict the future's text pays for being talked about, whether the talk is assent or refutation. The Council's durability test was meant to catch this; at this size it does not. The fix this points to is a stance contrast: score an idea against its own negation, which shares its topic words, so that only the claim is left to be rewarded. It needs a model that represents negation, which a 2.4M-parameter one is unlikely to; it is tested below anyway.

What does work is attribution (H5): for 17 of 23 discoveries the books an idea's gradient points to are the ones that mention its subject (by a footprint pattern the idea's own wording avoids; mean AUC 0.57). The gradient knows *where* the future talks about an idea, not *whether* the future agrees with it.

**Stance contrast (pre-registered; a weaker test).** Each panel idea was paired with a hand-written negation that changes as few words as possible and obeys the same vocabulary rule (`configs/negations_1850.json`; the four trend lists share one template), and the judges scored the difference: the gradient judge the future books against P(g_idea - g_negation), the in-context judge alpha(idea) - alpha(negation). The negations were written after the first test's results were known, on the same panel, so this test is weaker than the first; its five hypotheses were hashed into `configs/prereg_stance_1850.json` (record `279a559be34589bf...`, written 2026-12-15T19:40:30Z) before any negation was scored (`scripts/stance_panel.py`).

| hypothesis | measured | passed |
|---|---|---|
| HS1 gradient stance: good ideas above bad | AUC 0.51, p = 0.428 | no |
| HS2 gradient stance: discoveries above fads | AUC 0.58, p = 0.199 | no |
| HS3 in-context stance: good ideas above bad | AUC 0.56, p = 0.231 | no |
| HS4 gradient stance beats the lexical stance | AUC 0.51 vs 0.46, paired bootstrap p = 0.313 | no |
| HS5 the lexical stance does not separate good from bad (a check on the negations) | AUC 0.46, p = 0.711 | yes |

None of the four hypotheses about the judges passed, and the negations passed their own check (HS5). Discoveries now score above fads on the gradient stance (mean +0.0047 against +0.0029). Cancelling the topic does not rescue the judge at this size: whatever the 2.4M-parameter model keeps of an idea, it keeps little of whether the idea was asserted or denied. The 0.4B plan repeats it on a fresh panel.

A flaw in the design: the trend lists' negation template drops 'above all' as well as adding 'not', so those four contrasts are not minimal, and they score highest of all (mean +0.0106). Without them (exploratory, not pre-registered) the gradient stance separates good from bad with AUC 0.56.

This is the number the 0.4B run has to move; a 2.4M-parameter core over 190 MB of text is the floor, not the ceiling.

## 17. Swanson engine: which ideas will meet?

Literature-based discovery (Swanson 1986), graded by time slicing (Yetisgen-Yildiz and Pratt 2009; Science4Cast, Krenn et al. 2023). Concepts: the 1500 most bursty words of the books up to 1850 (words that cluster in the books that use them; capitalised names dropped). Two concepts are linked when they share a sentence in at least two books. Task: of the 639,118 pairs never linked by 1850, which will be linked by 1870? 11,509 are (base rate 1.8%). The combiner's weights are fitted on the 1830 -> 1850 slice and frozen, so nothing after 1850 informs them.

| score | AUC | precision in top 100 | precision in top 1000 |
|---|---|---|---|
| common neighbours | 0.759 | 0.20 | 0.149 |
| Adamic-Adar | 0.760 | 0.18 | 0.151 |
| resource allocation | 0.767 | 0.22 | 0.164 |
| Jaccard | 0.761 | 0.23 | 0.143 |
| preferential attachment | 0.744 | 0.20 | 0.153 |
| momentum | 0.648 | 0.00 | 0.006 |
| model similarity | 0.591 | 0.02 | 0.028 |
| combiner (trained on 1830 -> 1850) | 0.807 | 0.14 | 0.210 |

The frozen combiner ranks future links with AUC 0.81, and its top 1000 are 12 times richer in real future links than chance. The model's own similarity (AUC 0.59) adds nothing the graph does not know: at this size the language model has not learned which ideas belong together, and the counting of Swanson's ABC paths does the work. Top predictions (* = linked by 1870): oxide + muriatic, oxide + chlorine, sulphate + silica, nitrogen + silica, oxide + phenomena, oxide + phosphorus, combination + carbonate, nitric + silica, chlorine + silica, empirical + speculative, manganese + silica, oxide + phosphoric.

## 18. Catching a leak after training: statistics, then replay

Can anyone tell, after training, that a cartridge saw the future? Here the 1850 cartridge's last 120 steps are retrained with some batches replaced by books from 1851-1870 (the same steps, so the same compute), and three tests try to notice. **Random halves** is dataset inference (Maini et al. 2024): split the 56 suspect books in two at random and ask whether the half holding the leaked books got easier. **Replicas** retrains the cartridge from its recorded recipe 8 times with fresh seeds and asks whether the audited cartridge finds the future books easier than every replica does (prediction-interval t-test, df = replicas - 1; *contrast* subtracts held-out past books, so that a seed's shift of every book cancels). Two lessons from the literature are built in: comparing future books with past books measures the drift of language, not memory (Das, Zhang and Tramer 2024; Duan et al. 2024), and one model is one draw of training noise.

| leaked | books x copies | leaked tokens trained on | replicas t (future) | p future | p contrast | random halves p | leaked books' rank AUC |
|---|---|---|---|---|---|---|---|
| nothing (seed only) | 0 x 1 | 0 | +0.1 | 0.55 | 0.89 | 0.89 | - |
| nothing (seed only) | 0 x 1 | 0 | -3.8 | 0.0033 | 0.02 | 0.66 | - |
| nothing (seed only) | 0 x 1 | 0 | -0.3 | 0.38 | 0.035 | 0.48 | - |
| nothing (seed only) | 0 x 1 | 0 | -1.1 | 0.15 | 0.39 | 0.07 | - |
| 1851-1870 books | 4 x 1 | 6,144 | -0.8 | 0.21 | 0.76 | 0.69 | 0.55 |
| 1851-1870 books | 4 x 1 | 6,144 | -4.6 | 0.0012 | 0.0069 | 0.55 | 0.62 |
| 1851-1870 books | 4 x 8 | 38,912 | -4.9 | 0.00086 | 0.065 | 0.15 | 1.00 |
| 1851-1870 books | 4 x 8 | 30,720 | -7.7 | 6e-05 | 0.004 | 0.15 | 0.97 |
| 1851-1870 books | 16 x 1 | 30,720 | -6.6 | 0.00015 | 0.003 | 0.34 | 0.60 |
| 1851-1870 books | 16 x 1 | 32,768 | -11.3 | 4.8e-06 | 0.00015 | 0.09 | 0.70 |
| unseen books of 1807-1830 | 4 x 8 | 63,488 | -1.6 | 0.08 | 0.064 | 0.95 | - |
| unseen books of 1807-1830 | 4 x 8 | 67,584 | -4.2 | 0.0021 | 0.0071 | 0.30 | - |

**What the statistics can and cannot do.** Large leaks stand out: every leak of 30,720 tokens or more was caught. The 2 smaller leaks, 6,144 tokens each: 1 caught and 1 missed (p = 0.0012, 0.21). The random-halves test caught 0 of 6. But on 12 audits of clean cartridges (4 fresh seeds and each replica against the others) the *future* test raised 1 false alarm and the *contrast* test 2, where 5% of 12 is 0.6. The most extreme clean seed came out 3.8 replica standard deviations from the replicas: training noise has heavier tails than a t-test assumes (plausibly, some seeds' random batches hold more late text). The exact rank test against the replicas is valid whatever the tails, but with 8 replicas its smallest possible p is 0.11. And the placebo, books from 1807-1830 that the cartridge had not seen either, is flagged too (future p = 0.08, 0.0021; contrast p = 0.064, 0.0071): any extra text from near the cutoff makes the next decades easier, so a loss test can say 'trained on something extra' but not 'trained on the future'.

**Replay.** So the firewall checks the process instead of the model (the idea behind Proof-of-Learning, Jia et al. 2021). `hindsight.audit.replay` records each training run's recipe (every setting, the seed included), the SHA-256 of the token stream, whose books the Archaeology Stack dated, the SHA-256 of the weights it produced, and a hashed checkpoint every 30 steps (weights, optimizer state, both random generators). An auditor with the public-domain books reruns the recipe. On the same software and thread count CPU training is bit-exact, so the honest cartridge's replay reproduces its weight hash (passed; largest weight difference 0). Now a leak of a single sequence: at step 45, one of the 16 sequences in the batch is 128 tokens of a book from 1859, and every other token and random draw is the same: 128 tokens out of 245,760. Its record names the honest recipe and data. The replay catches it (largest weight difference 0.2), and replaying segment by segment finds where: every other segment replays exactly and segment 2 (steps 30-60) lands 5.7e-02 of its own movement away from its recorded end. The replica test gives this cartridge p = 0.29.

**Across hardware.** A different thread count changes the order of floating-point sums, as different hardware would. Replayed on one thread instead of 4, the honest segments land 6.1e-07, 1.9e-05, 2.3e-03, 6.9e-07 of their movement from their checkpoints, and the one-sequence leak's segment 5.7e-02, 24 times the worst honest segment. The worst honest segment is the Time Cartridge's doing (the witness below removes it): each token reads its top 16 memory slots, and a rounding difference can flip a near-tie, so a slot gets a gradient the recorded run gave another. So the trainer also records every slot choice (a routing witness, 128 KB per step here, hashed into the record), and the auditor replays with the recorded choices after checking each one against its own arithmetic: a recorded slot must score within 1e-4 of the auditor's own k-th best, so a trainer cannot route as it pleases. This applies the rounding logs of Srivastava, Arora and Boneh (2024) to routing; Megatron Core's router replay enforces recorded mixture-of-experts routing in the same way, without the check. With the witness, the honest segments land 6.1e-07, 5.6e-07, 5.8e-07, 6.9e-07 (largest recorded-choice gap 0; 2 near-ties flipped), and the leaked segment 4.7e-02, 68,348 times the floor. Its forger published the routing the honest batch would have made at the leaked step; the choices recorded after it, made by the leaked weights, fail the near-tie check as well (largest gap 0.11). A tolerance is still a gap a forger can use (Fang et al. 2023), so it is part of the record and is set from the floor measured on the auditor's hardware.

`scripts/segment_replay.py` repeats this on 1 and 2 threads, with leaks of 1, 4 and 16 sequences at the first, middle and last step of segment 2, each forger publishing the routing the honest batch would have made (`reports/segment_replay.json`):

| leak | step | plain replay on 1 thread | times the plain floor | witnessed replay | times the witnessed floor | near-tie check |
|---|---|---|---|---|---|---|
| 1 sequence (128 tokens) | 45 | 5.7e-02 | 24.1 | 4.7e-02 | 68,348 | fails (gap 0.11) |
| 4 sequences (512 tokens) | 45 | 1.5e-01 | 63.2 | 1.4e-01 | 201,327 | fails (gap 0.55) |
| 16 sequences (2,048 tokens) | 45 | 2.5e-01 | 107.0 | 2.4e-01 | 350,484 | fails (gap 0.54) |
| 1 sequence (128 tokens) | 30 | 1.2e-01 | 52.3 | 7.8e-02 | 113,586 | fails (gap 0.14) |
| 1 sequence (128 tokens) | 59 | 5.8e-03 | 2.5 | 5.8e-03 | 8,354 | passes (gap 0) |

Over 8 honest segment replays on other thread counts, the floor is 2.3e-03 plain (median 1.9e-05) and 6.9e-07 with the witness (median 5.7e-07; 5 recorded choices disagreed with the auditor's own, the largest gap 0). Replayed whole with nothing to reset it, the honest run ends 6.6e-07 (1 thread) and 6.8e-03 (2 threads) of its movement from the recorded weights. Without the witness, a one-sequence leak at the last step of a segment lands only 2.5 times the plain floor, which a tolerance with any safety margin would let through. With the witness, the weakest one-sequence leak lands 8,354 times the floor, and a tolerance at the floor would let through less than one leaked token per segment (about 0.015 of one, scaling the weakest leak's distance down to the floor; the distance grows less than linearly with the leak, so this overstates what could hide). A naive forger, who publishes the routing training really made, fails the witness check outright (largest gap 24.45). Thread counts are the mildest hardware difference; GPU kernels and reduced precision differ far more, so the floor has to be measured on the hardware that runs the audit.


---
Total runtime 1623 s. Section timings: firewall 0.0s, tokenizer 0.0s, clock 0.1s, surprise_matrix 5.2s, delta_maps 1.7s, foresight_panel 142.5s, counterfactual_ablation 27.9s, leak_audit 17.4s, prequential_rl 17.9s, era_labs 421.1s, existence 0.0s, graveyard 11.2s, arena 0.0s, sealed_oracle 0.0s, microverse_controls 596.6s, prospective_influence 0.0s, swanson 34.6s, replay_audit 346.3s