"""How many leaked future books can an audit detect? A planted-leak power curve.

Three lessons from the membership-inference literature shape this test.

1. Do not compare future text with past text. Members and non-members drawn from different
   dates differ in word use, and a model-free 'blind' classifier then beats published
   attacks (Das, Zhang & Tramer 2024; Duan et al. 2024; Maini et al. 2024). A probe that asks
   whether the 1850 model finds post-1850 text 'too easy' compared with pre-1850 text
   measures the date shift as much as any leak. So the suspect and control books here are
   a random split of the same future window: independent and identically distributed.
2. Aggregate over a dataset, not single texts. Dataset inference (Maini et al. 2024) combines
   evidence over many documents and runs a t-test of suspect against IID validation data.
3. Calibrate against a reference model. The per-book statistic is the change in loss between
   the suspect model and a reference trained the same way without the leak (with a different
   seed, as an auditor's independent run would be), so book difficulty cancels.

The experiment plants k books from the suspect half into a cartridge fine-tune on the base
era's training stream, in proportion to their length, as a misdated book would enter real
training. It then asks: does a one-sided Welch t-test on the per-book loss changes (suspect
half against control half) reject at 5%, and how many of the leaked books rank among the k
books whose loss fell most? k = 0 measures the false-positive rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data.document import Document
from ..data.shards import TokenStream, build_stream
from ..data.tokenizer import PeriodTokenizer
from ..model.chronoformer import Chronoformer
from ..train.pretrain import TrainConfig, train_lm

LN2 = float(np.log(2))


def doc_chunks(docs: list[Document], tok: PeriodTokenizer, k: int = 8, seq: int = 128, seed: int = 0,
               max_chars: int = 2_000_000) -> list[torch.Tensor]:
    """k evaluation chunks per book from fixed random offsets (the same chunks for every model)."""
    out = []
    for i, d in enumerate(docs):
        rng = np.random.default_rng(seed * 1_000_003 + i)
        text = d.text[:max_chars]
        rows = []
        tries = 0
        while len(rows) < k and tries < 8 * k:
            tries += 1
            o = int(rng.integers(0, max(1, len(text) - 2000)))
            ids = tok.encode(text[o : o + 2000])[1 : seq + 2]
            if len(ids) == seq + 1:
                rows.append(ids)
        out.append(torch.tensor(rows, dtype=torch.long))
    return out


@torch.no_grad()
def doc_bits(model: Chronoformer, chunks: list[torch.Tensor]) -> np.ndarray:
    model.eval()
    out = []
    for c in chunks:
        nll = model.token_nll(c[:, :-1], c[:, 1:])
        out.append(float(nll.mean()) / LN2)
    return np.array(out)


def leak_finetune(base: Chronoformer, past: TokenStream, leaked: list[Document], tok: PeriodTokenizer,
                  steps: int = 120, batch: int = 16, seq: int = 128, seed: int = 0, lr: float = 3e-3,
                  value_lr_mult: float = 10.0, copies: int = 1) -> tuple[Chronoformer, int]:
    """Continue cartridge training on the base stream with the leaked books mixed in by length.

    copies > 1 makes each leaked book appear that many times, as a misdated book reprinted in
    several editions would (duplication is what drives memorization; Kandpal et al. 2022)."""
    m = base.clone()
    cfg = TrainConfig(steps=steps, batch_size=batch, seq_len=seq, lr=lr, warmup=10, seed=seed,
                      replay_frac=0.0, value_lr_mult=value_lr_mult, log_every=10_000)
    if leaked:
        ls = build_stream(leaked, tok)
        cfg.replay_frac = min(0.9, copies * len(ls) / (copies * len(ls) + len(past)))
        drawn: dict = {}
        train_lm(m, past, cfg, trainable="cartridge", replay=[ls], log=lambda *_: None, counter=drawn)
        exposure = drawn.get("replay_batches", 0) * batch * seq      # tokens actually drawn, not the expectation
    else:
        train_lm(m, past, cfg, trainable="cartridge", log=lambda *_: None)
        exposure = 0
    m.eval()
    return m, exposure


def welch_one_sided(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """t and p for H1: mean(a) < mean(b)."""
    from scipy.stats import ttest_ind

    r = ttest_ind(a, b, equal_var=False, alternative="less")
    return float(r.statistic), float(r.pvalue)


def higher_criticism(delta_s: np.ndarray, delta_c: np.ndarray) -> float:
    """Donoho & Jin (2004) higher criticism of the suspect books' loss changes against the control books.

    Each suspect book gets a one-sided p-value (how unusually far its loss fell, judged by the
    control books' spread); HC is the largest standardized excess of small p-values. It is built
    for sparse effects: a few leaked books among many clean ones.
    """
    from scipy.stats import norm

    mu, sd = delta_c.mean(), delta_c.std(ddof=1) + 1e-12
    pv = np.sort(norm.cdf((delta_s - mu) / sd))
    n = len(pv)
    i = np.arange(1, n + 1)
    hc = np.sqrt(n) * (i / n - pv) / np.sqrt(np.clip(pv * (1 - pv), 1e-12, None))
    return float(hc[: max(1, n // 2)].max())


def hc_test(delta_s: np.ndarray, delta_c: np.ndarray, n_perm: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Higher criticism with a label-permutation null (suspect/control are IID under no leak)."""
    rng = np.random.default_rng(seed)
    obs = higher_criticism(delta_s, delta_c)
    pool = np.concatenate([delta_s, delta_c])
    k = len(delta_s)
    hits = 0
    for _ in range(n_perm):
        q = rng.permutation(pool)
        hits += higher_criticism(q[:k], q[k:]) >= obs - 1e-12
    return obs, (hits + 1) / (n_perm + 1)


def hc_null(n: int, draws: int = 4000, seed: int = 0) -> np.ndarray:
    """Higher criticism of n independent standard-normal z-scores, for a parametric null."""
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    i = np.arange(1, n + 1)
    for d in range(draws):
        pv = np.sort(norm.cdf(rng.normal(size=n)))
        hc = np.sqrt(n) * (i / n - pv) / np.sqrt(np.clip(pv * (1 - pv), 1e-12, None))
        out[d] = hc[: max(1, n // 2)].max()
    return out


def calibrated_audit(delta: np.ndarray, null_delta: np.ndarray, null_hc: np.ndarray) -> dict:
    """Blind audit of every future book: z-scores against the spread of two clean references, HC over all."""
    from scipy.stats import norm

    z = (delta - null_delta.mean()) / (null_delta.std(ddof=1) + 1e-12)
    pv = np.sort(norm.cdf(z))
    n = len(pv)
    i = np.arange(1, n + 1)
    hc = float((np.sqrt(n) * (i / n - pv) / np.sqrt(np.clip(pv * (1 - pv), 1e-12, None)))[: max(1, n // 2)].max())
    return {"z": z, "hc": hc, "p_hc": float((np.sum(null_hc >= hc) + 1) / (len(null_hc) + 1)),
            "p_min_bonferroni": float(min(1.0, pv[0] * n))}


@dataclass
class LeakTrial:
    k: int
    seed: int
    copies: int
    exposure_tokens: int
    t: float
    p: float
    p_no_reference: float
    hits_in_bottom_k: int
    mean_drop_leaked: float      # bits/token change on leaked books (negative = easier)
    mean_drop_clean: float       # on the other future books
    hc: float = 0.0
    p_hc: float = 1.0
    localization_auc: float = float("nan")   # leaked books against all other future books, by loss drop
    p_audit_hc: float = 1.0                  # blind audit of all future books, reference-calibrated
    p_audit_min: float = 1.0
    placebo: bool = False                    # the leaked books were held-out PAST books, not future ones
    z_future: float = 0.0                    # mean replica-calibrated z over the future books (negative = easier)
    z_past: float = 0.0                      # the same over held-out past books
    p_future_specific: float = 1.0           # one-sided Welch test: future books gained more than past books


def run_trial(base: Chronoformer, past: TokenStream, tok: PeriodTokenizer, suspect: list[Document],
              control: list[Document], chunks_s: list[torch.Tensor], chunks_c: list[torch.Tensor],
              ref_bits_s: np.ndarray, ref_bits_c: np.ndarray, k: int, seed: int, steps: int = 120,
              copies: int = 1, null_delta: np.ndarray | None = None, null_hc: np.ndarray | None = None,
              leak_pool: list[Document] | None = None, past_chunks: list[torch.Tensor] | None = None,
              ref_bits_p: np.ndarray | None = None, null_delta_p: np.ndarray | None = None) -> LeakTrial:
    """Fine-tune the cartridge with k leaked books, then test whether the leak can be seen.

    leak_pool: leak these books instead of k suspect books (a placebo when they are held-out past books).
    past_chunks/ref_bits_p/null_delta_p: held-out past books, to ask whether the future books gained more.
    """
    rng = np.random.default_rng(1000 + seed)
    pool = suspect if leak_pool is None else leak_pool
    leak_idx = sorted(rng.choice(len(pool), k, replace=False).tolist()) if k else []
    m, exposure = leak_finetune(base, past, [pool[i] for i in leak_idx], tok, steps=steps, seed=seed, copies=copies)
    if leak_pool is not None:
        leak_idx = []                                         # none of the audited books was leaked
    k_in = len(leak_idx)
    bs, bc = doc_bits(m, chunks_s), doc_bits(m, chunks_c)
    ds, dc = bs - ref_bits_s, bc - ref_bits_c
    t, p = welch_one_sided(ds, dc)
    _, p_raw = welch_one_sided(bs, bc)
    allv = np.concatenate([ds, dc])
    bottom = set(np.argsort(allv)[:k_in].tolist()) if k_in else set()
    hits = len(bottom & set(leak_idx))
    mask = np.zeros(len(ds), bool)
    mask[leak_idx] = True
    other = np.concatenate([ds[~mask], dc])
    hc, p_hc = hc_test(ds, dc, seed=seed)
    loc = float("nan")
    if k_in:
        from scipy.stats import rankdata

        r = rankdata(-allv)                                  # larger drop = higher rank
        pos = r[: len(ds)][mask]
        loc = float((pos.sum() - k_in * (k_in + 1) / 2) / (k_in * (len(allv) - k_in)))
    tr = LeakTrial(k, seed, copies, exposure, t, p, p_raw, hits, float(ds[mask].mean()) if k_in else 0.0,
                   float(other.mean()), hc, p_hc, loc, placebo=leak_pool is not None)
    if null_delta is not None and null_hc is not None:
        a = calibrated_audit(allv, null_delta, null_hc)
        tr.p_audit_hc, tr.p_audit_min = a["p_hc"], a["p_min_bonferroni"]
        tr.z_future = float(a["z"].mean())
        if past_chunks is not None and ref_bits_p is not None and null_delta_p is not None:
            zp = (doc_bits(m, past_chunks) - ref_bits_p - null_delta_p.mean()) / (null_delta_p.std(ddof=1) + 1e-12)
            tr.z_past = float(zp.mean())
            _, tr.p_future_specific = welch_one_sided(a["z"], zp)
    return tr


# ---------------------------------------------------------------------------- replica audit
@dataclass
class ReplicaAudit:
    """The audited cartridge against R replicas retrained from the ledger with fresh seeds.

    future: is it better on the future books than its replicas are (any extra training shows here)?
    contrast: is it better on the future books *relative to held-out past books* than its replicas are?
    Only text from after the cutoff should move the contrast. Seed-to-seed shifts move every book
    together and cancel. Each p is a one-sided prediction-interval t-test (df = R - 1) and an exact rank p.
    """
    replicas: int
    t_future: float
    p_future: float
    rank_p_future: float
    t_contrast: float
    p_contrast: float
    rank_p_contrast: float


def replica_stats(model: Chronoformer, future_chunks: list[torch.Tensor], past_chunks: list[torch.Tensor]) -> tuple[float, float]:
    """(mean bits/token over future books, that minus the mean over held-out past books); books weigh equally."""
    bf = float(doc_bits(model, future_chunks).mean())
    bp = float(doc_bits(model, past_chunks).mean())
    return bf, bf - bp


def replica_audit(audited: tuple[float, float], replicas: list[tuple[float, float]]) -> ReplicaAudit:
    from scipy.stats import t as tdist

    r = len(replicas)
    arr = np.asarray(replicas, dtype=float)
    out = []
    for j in range(2):
        x = arr[:, j]
        t = (audited[j] - x.mean()) / (x.std(ddof=1) * np.sqrt(1 + 1 / r) + 1e-12)
        out += [float(t), float(tdist.cdf(t, r - 1)), float((1 + np.sum(x <= audited[j])) / (r + 1))]
    return ReplicaAudit(r, *out)


def leave_one_out_nulls(replicas: list[tuple[float, float]]) -> list[ReplicaAudit]:
    """Each replica audited against the others: the audit's own false-alarm check, at no extra cost."""
    return [replica_audit(replicas[i], replicas[:i] + replicas[i + 1:]) for i in range(len(replicas))]
