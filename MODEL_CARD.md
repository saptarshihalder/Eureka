# Model card: the Hindsight demo clock

These are the small models trained for the CPU demo. They exist to test the machinery
described in [`BLUEPRINT.md`](BLUEPRINT.md). They are not useful language models, and
none of their numbers says what the planned 0.4B model would do.

## Models

| Model | Files | Size | Trained on |
|---|---|---|---|
| Core | `runs/clock/core.pt` | 2,397,888 parameters | Books dated up to 1850, then frozen |
| Time Cartridges 1850, 1870, 1890, 1910, 1918 | `runs/clock/cartridge_*.pt` | 451,584 parameters each | Each era's books, continuing from the previous cartridge with replay |
| Period tokenizer | `runs/clock/tokenizer/` | 4,096 tokens | Text dated up to 1850 |
| Law proposer | `runs/proposer/proposer.pt` | set encoder and grammar-constrained decoder | 120,000 invented universes, no human law (prior signature `4d0c13e5ae89f3a8`) |

The core is a decoder-only transformer: model width 192, 4 layers, 6 attention heads with 2
key-value heads, SwiGLU feed-forward width 512, rotary positions, context 256, tied input and
output embeddings. A Time Cartridge is a product-key memory after layer 2: 48² = 2,304
slots, 2 heads, the top 16 slots per head, 96-dimensional keys. Swapping a cartridge file
moves the model between eras; the core never changes.

Every cartridge file carries a **taint** (the last year its training data saw: 1849, 1870,
1890, 1910 and 1917) and a **provenance ledger** (for every memory slot, the years and
documents that wrote it). The code refuses to evaluate a model on years it has seen
(`TemporalLeakError`).

## Data

465 English books from Project Gutenberg, through the PG-19 dataset, about 190 MB. These
texts are in the public domain in the United States. Before training, the Archaeology Stack
dated every book. It accepted 291 as catalogued, re-dated 119 later (a "1625" Huxley is from
1863) and quarantined 55, mostly modern facsimile reprints whose introductions know the
twentieth century. Its stylometric dating is off by about 37 years per book on average, so
some misdated text may remain. The books are not in the repository; `scripts/fetch_corpus.py`
and `scripts/run_firewall.py` rebuild the dated corpus.

## Evaluation

Held-out bits per token (lower is better). Each row is a cartridge, each column an era whose
unseen books are read:

| cartridge \ books from | up to 1850 | up to 1870 | up to 1890 | up to 1910 | up to 1918 |
|---|---|---|---|---|---|
| 1850 | 5.781 | 6.065 | 6.173 | 6.115 | 6.350 |
| 1870 | 5.791 | 6.025 | 6.129 | 6.072 | 6.293 |
| 1890 | 5.787 | 6.007 | 6.092 | 6.028 | 6.257 |
| 1910 | 5.788 | 6.011 | 6.074 | 5.998 | 6.228 |
| 1918 | 5.806 | 6.025 | 6.072 | 6.013 | 6.219 |

What the models can and cannot do, from `runs/demo/REPORT.md` and `reports/`:

- **Judging ideas: no.** In a pre-registered test on 70 ideas written in period vocabulary,
  neither judge built on the 1850 model ranks later-vindicated discoveries above fads, vague
  statements or trend lists (AUC 0.41 and 0.44; chance is 0.5). Scoring each idea against its
  own negation, in a second and weaker pre-registered test, does not help either (AUC 0.51 and
  0.56). The per-book attribution of the gradient judge does point at the right future books
  (17 of 23 discoveries, p = 0.017).
- **Concept links: the graph, not the model.** Predicting which concept pairs first meet in
  1851-1870 from the books up to 1850 reaches AUC 0.81 with graph statistics. The model's
  own similarity between the two words scores 0.59.
- **Proposing laws: faster, not better.** The microverse proposer solves 23 of 39 Era Labs runs
  (grammar search: 23), in fewer tries. It solves 83% of random laws and 70% of
  historical ones, so its prior shows no sign of hindsight. As the second stage of the hybrid
  search it lifts the random-law score from 24 to 33 of 48, and in a pre-registered test on
  96 fresh random laws from 56 to 74.
- **Generating text: no.** At this size the samples are not sentences.
- **Memorisation:** a 5-digit secret repeated 256 times in an era's training text reaches
  2.9 bits of exposure out of 9.0; repeated less often, it stays near chance.

## Intended use

Research and teaching about temporal generalisation, contamination and leak audits, and
rewards that grade ideas by what happened later. The models are the substrate for those
experiments, not tools for any other task.

## Limitations and risks

- **Size.** 2.4M parameters over 190 MB of text. Every result above is a floor for this
  design, not an estimate of what a larger model would do.
- **Period content.** The books are mostly British and American, written between the
  seventeenth and early twentieth centuries. They contain the period's views on race, sex,
  religion, colonialism and medicine, and the models reproduce the statistics of that text.
  Nothing a model or judge outputs is a fact or advice; period medicine in particular is
  often dangerous.
- **Dating.** The firewall reduces leaks but cannot prove their absence. The replay audit
  (`hindsight/audit/replay.py`) verifies that a cartridge was trained exactly as its record
  says, on the data the record names: bit for bit on the same software, and within a measured
  tolerance elsewhere, segment by segment with the recorded memory-slot choices. It verifies
  the process, not the dates of that data.
- **Simulated labs.** The Era Labs data are generated from known laws, with era-accurate
  ranges and noise, and are labelled as simulated.
- **The jump engine is not one of these models.** `hindsight/jump/` is a symbolic program
  with no learned weights. Its results on 1899 data (section 7 of the blueprint) say nothing
  about what these language models, or any language model, can do.

## Reproduce

```bash
pip install -e .
python scripts/fetch_corpus.py --out data/raw/pg19_demo.jsonl
python scripts/run_firewall.py data/raw/pg19_demo.jsonl data/clean/pg19_demo_dated.jsonl
python scripts/train_clock.py        # retrains the core and the cartridges (about 25 min on 4 CPU cores)
python scripts/run_demo.py           # every number in runs/demo/REPORT.md
python scripts/confirm_panel.py run  # the pre-registered test of the judge
```
