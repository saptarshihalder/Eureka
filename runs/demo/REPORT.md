# Hindsight demo report

Generated 2026-12-15 10:04 UTC on CPU. Tiny models on a ~190 MB corpus: every number below is real and reproducible with `python scripts/run_demo.py`, and none of it should be read as what a 0.4B model would do.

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

Exact one-sided permutation test, real discoveries (7) against fads, vague statements and the trend follower (6): p = 0.132 on the raw reward, p = 0.037 on the structural reward. With 15 ideas and one small model, treat this as a smoke test of the reward, not evidence of foresight; gate G1 asks for 200 ideas per base year.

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
- Test on a window it was rewarded on (1870,1890]: **refused: reasoner+cartridge carries information up to 1890 but is being evaluated on (1870,1890]: it may have seen the answers. Lineage: model | judge@1850:reads future text<= 1870 | grpo reward from judge@1850 | judge@1870:reads**

## 10. Era Labs: rediscovering laws from era-limited data

Budget 300 hypotheses per run, 3 seeds. Selection by MDL on era data only; success = the selected law extrapolates to measurements the era could not yet make (later planets, higher lines, far infrared...). *first* = hypotheses evaluated before the selected law first passed.

The microverse proposer was trained on 120,000 invented universes and no human text (prior signature `4d0c13e5ae89f3a8`).

| world (discovery) | grammar: solved, median first | microverse: solved, median first | law found (seed 0, best arm) |
|---|---|---|---|
| boyle (1662) | 3/3, 15 | 3/3, 12 | `1/y = (0.0007152 * V)` |
| kepler3 (1619) | 3/3, 34 | 3/3, 8 | `y = sqrt((a)^3)` |
| ohm (1827) | 3/3, 79 | 3/3, 76 | `1/y = (0.0001358 * (length + 20.5))` |
| stefan (1879) | 3/3, 34 | 3/3, 9 | `y = ((T)^2)^2` |
| balmer (1885) | 0/3, - | 1/3, 202 | `y = 1/((1/(((n)^2 / -0.01097)) - -0.002743))` |
| wien (1893) | 3/3, 15 | 3/3, 3 | `1/y = (T / 2.905)` |
| planck (1900) | 0/3, - | 0/3, - | `1/y = ((((lambda_um)^2 + (27.55 + lambda_um)) / ((T_kK / (2 + lambda_u` |
| decay (1900) | 1/3, 167 | 1/3, 73 | `1/y = 1/(((0.9873 ^ t_s) / 0.009823))` |
| photoelectric (1905) | 2/3, 168 | 2/3, 212 | `1/y = (((nu_1e14 / -14) / (1 + (-0.1994 * nu_1e14))))^2` |
| brownian (1905) | 0/3, 298 | 0/3, - | `y = (0.0823 + ((0.1658 / a_um) ^ eta_mPas))` |
| light_clock (1905) | 0/3, - | 1/3, 144 | `1/y = cos((((v_over_c ^ 0.9791) + v_over_c) + (-0.01095 - (v_over_c - ` |
| moseley (1913) | 3/3, 34 | 3/3, 14 | `y = (((-0.1537 * Z))^2 - 0.5505)` |
| hubble (1929) | 2/3, 28 | 0/3, 29 | `1/y = (sin(d_era_Mpc) * 0.001372)` |

Totals: grammar 23/39, microverse 23/39

## 11. Existence predictions: hydrogen lines nobody had seen

Integer promotion asks of the best law: what if nature used another integer where it used 4 = 2^2? If the law has no written integer, it looks for a hidden one: an integer where the law vanishes or diverges (Rydberg's 1/lambda = a - b/n^2 vanishes at n = 2 however its constants are written), then promotes it, as Ritz did in 1908. Predictions are graded against lines found in 1906-1924; repeats of the visible lines don't count, and later members of a series missing from the answer key count as false.

| source | law | novel predictions | precision | series found |
|---|---|---|---|---|
| grammar | `y = (((0.05893 + (1/((((n)^2 + 1) - 1)) / (n + n))))^2 * 1.0` | 0 | 0% | none |
| microverse | `y = 1/((1/(((n)^2 / -0.01097)) - -0.002743))` | 24 | 54% | Brackett (1922), Lyman (1906-14), Paschen (1908), Pfund (1924) |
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

## 13. Einstein Arena scorecard

Law tasks score the fraction of seeds whose selected law extrapolates; unaided solves score in full, and hint bits would discount them (none were used). The 1905 moonshot gives partial credit over four sub-results.

| task | grammar | microverse |
|---|---|---|
| law/boyle | 1.00 | 1.00 |
| law/kepler3 | 1.00 | 1.00 |
| law/ohm | 1.00 | 1.00 |
| law/stefan | 1.00 | 1.00 |
| law/balmer | 0.00 | 0.33 |
| law/wien | 1.00 | 1.00 |
| law/planck | 0.00 | 0.00 |
| law/decay | 0.33 | 0.33 |
| law/photoelectric | 0.67 | 0.67 |
| law/brownian | 0.00 | 0.00 |
| law/light_clock | 0.00 | 0.33 |
| law/moseley | 1.00 | 1.00 |
| law/hubble | 0.67 | 0.00 |
| existence/hydrogen-series | 0.00 | 1.00 |
| existence/moseley-gaps | 1.00 | 1.00 |
| graveyard/wien-vs-planck | 1.00 | 1.00 |
| constant/avogadro | 0.00 | 0.00 |
| moonshot/einstein-1905 | 0.50 | 0.50 |
| **total** | **10.17** / 18 | **11.17** / 18 |

1905 moonshot items (microverse): photoelectric law: yes; molecular reality (N_A): no; moving clocks (light clock): no; postulates (elimination + MDL): yes

## 14. Sealed Oracle (backtest of the mechanism)

11 predictions sealed under Merkle root `f217ba2b8a97ae89f9e04270...`; each revealed with its salt and path and verified against the root; a tampered probability is rejected (yes). Scored against history: Brier 0.200, log2 score -0.85 over 11 resolved claims. For 2027-2030 forecasts, only the root is published; the vault stays private until each resolution date.

## 15. Is history easier than chance? (pre-registered prior check)

For each length of a historical one-variable law, random microverse laws of exactly that length, same budget (300). If history were solved far more often than random laws of equal length, the search prior would be suspected of hindsight bias (built to find the answers we already know).

| law length | arm | historical worlds solved | random laws solved |
|---|---|---|---|
| 3 (boyle, kepler3, wien, hubble) | grammar | 11/12 | 8/12 |
| 3 (boyle, kepler3, wien, hubble) | microverse | 9/12 | 12/12 |
| 5 (ohm, stefan, photoelectric) | grammar | 8/9 | 7/12 |
| 5 (ohm, stefan, photoelectric) | microverse | 8/9 | 11/12 |
| 6 (decay, light_clock, moseley) | grammar | 4/9 | 8/12 |
| 6 (decay, light_clock, moseley) | microverse | 5/9 | 9/12 |
| 8 (balmer) | grammar | 0/3 | 7/12 |
| 8 (balmer) | microverse | 1/3 | 8/12 |


---
Total runtime 1345 s. Section timings: firewall 0.0s, tokenizer 0.0s, clock 0.1s, surprise_matrix 7.6s, delta_maps 2.7s, foresight_panel 204.9s, counterfactual_ablation 43.7s, leak_audit 25.1s, prequential_rl 27.9s, era_labs 420.3s, existence 0.0s, graveyard 11.7s, arena 0.0s, sealed_oracle 0.0s, microverse_controls 600.6s