"""The Swanson engine: which ideas will the next generation connect?

Swanson (1986) noticed that two literatures which never cite each other can still imply a
link through a shared intermediate (fish oil lowers blood viscosity; Raynaud's patients have
viscous blood; so fish oil may help Raynaud's). Literature-based discovery has since been
graded by time slicing (Yetisgen-Yildiz & Pratt 2009): build the concept graph from text up
to a cutoff, predict which unlinked pairs become linked after it, check against later text.
Science4Cast (Krenn et al. 2023) runs the same test on 64,000 AI concepts.

Here the text is the dated book corpus. A concept is a word that the books before the cutoff
use often enough (and that is not among the most common words). Two concepts are linked when
they occur in the same sentence in at least `min_docs` different books. The task: from the
graph at t alone, rank the pairs that are unlinked at t by how likely they are to become
linked in (t, t + window]. Scores:

    common neighbours, Adamic-Adar, Jaccard, resource allocation   (Swanson's ABC, counted)
    preferential attachment                                         (popular concepts link more)
    momentum                                                        (concepts rising before t)
    model similarity                                                (cosine of the frozen model's
                                                                     contextual vectors for the two words)

and a logistic combiner trained on an earlier slice (t0 -> t0 + window) and frozen before it
sees the test slice, so its weights carry no information from after t.
"""
from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..data.document import Document

_SENT = re.compile(r"(?<=[.!?;])\s+")
_WORD = re.compile(r"\b[a-z]{5,}\b")
_CAP = re.compile(r"(?<![.!?]\s)\b[A-Z][a-z]{4,}\b")
STOP = set("""about above after again against along already although always among another anything around
because become becomes before began being below beneath beside besides between beyond cannot could
doing during either enough every everything further hence however indeed itself might mighty myself
neither never nothing often other others otherwise ought ourselves perhaps rather really seems seemed
shall should since something sometimes still their theirs themselves there thereby therefore these
thing things those though through throughout thus together toward towards under until unto unless
upon usually where whereas wherein whether which while whilst whose within without would yours
yourself yourselves first second third great little large small whole quite almost certain certainly
having being made make makes making taken takes taking given gives giving found finds finding seen
shown think thought known knows called first former latter greater greatest least means place
point points sense state times years year found manner order since words cases.""".split())


@dataclass
class Slice:
    t: int
    horizon: int
    concepts: list[str]
    past: sp.csr_matrix               # concept x concept: number of past books with a co-occurring sentence
    future: sp.csr_matrix             # same, books in (t, t+horizon]
    momentum: np.ndarray              # per concept: log frequency ratio, recent vs older past
    stats: dict = field(default_factory=dict)


def _sentences(text: str, max_chars: int) -> list[set[str]]:
    out = []
    for s in _SENT.split(text[:max_chars].lower()):
        ws = set(_WORD.findall(s))
        if len(ws) >= 2:
            out.append(ws)
    return out


def _book_pairs(text: str, index: dict[str, int], max_chars: int) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for ws in _sentences(text, max_chars):
        ids = sorted(index[w] for w in ws if w in index)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.add((ids[i], ids[j]))
    return pairs


def _pair_matrix(docs: list[Document], index: dict[str, int], max_chars: int) -> sp.csr_matrix:
    n = len(index)
    cnt: collections.Counter = collections.Counter()
    for d in docs:
        cnt.update(_book_pairs(d.text, index, max_chars))
    if not cnt:
        return sp.csr_matrix((n, n))
    ij = np.array(list(cnt.keys()))
    v = np.array(list(cnt.values()), dtype=np.float64)
    m = sp.coo_matrix((v, (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()
    return m + m.T


def build_slice(docs: list[Document], t: int, horizon: int, n_concepts: int = 1500, skip_top: int = 400,
                min_book_df: int = 5, max_chars: int = 400_000, recent: int = 30, select: str = "bursty") -> Slice:
    """select='bursty': concepts are words whose uses cluster in some books (mean count per book that uses
    them, times log book frequency), which favours topical words (steam, glacier, orbit) over generic
    ones (stated, useful); select='frequent': the most widely used words."""
    past = [d for d in docs if d.year is not None and d.year <= t]
    fut = [d for d in docs if d.year is not None and t < d.year <= t + horizon]
    df: collections.Counter = collections.Counter()
    tf: collections.Counter = collections.Counter()
    cap: collections.Counter = collections.Counter()
    for d in past:
        ws = _WORD.findall(d.text[:max_chars].lower())
        tf.update(ws)
        df.update(set(ws))
        cap.update(w.lower() for w in _CAP.findall(d.text[:max_chars]))
    common = {w for w, _ in tf.most_common(skip_top)}
    # names are not concepts: drop words written with a capital in most of their uses. Ties in book
    # frequency are broken by the word, so the list does not depend on Python's string hashing.
    cands = [w for w, c in sorted(df.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_book_df
             and w not in common and w not in STOP and cap[w] <= 0.5 * tf[w]]
    if select == "bursty":
        cands.sort(key=lambda w: -(tf[w] / df[w]) * math.log(df[w]))
    concepts = cands[:n_concepts]
    index = {w: i for i, w in enumerate(concepts)}
    P = _pair_matrix(past, index, max_chars)
    F = _pair_matrix(fut, index, max_chars)
    # momentum: frequency in the last `recent` years before t against the years before that
    old = collections.Counter()
    new = collections.Counter()
    for d in past:
        c = new if d.year > t - recent else old
        c.update(w for w in _WORD.findall(d.text[:max_chars].lower()) if w in index)
    no, nn = sum(old.values()) or 1, sum(new.values()) or 1
    mom = np.array([math.log(((new[w] + 1) / nn) / ((old[w] + 1) / no)) for w in concepts])
    return Slice(t, horizon, concepts, P, F, mom, {"past_books": len(past), "future_books": len(fut)})


def candidate_pairs(sl: Slice, min_docs: int = 2, neg_per_pos: int = 20, seed: int = 0,
                    present_in_future: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Unlinked-at-t pairs; label 1 if linked in >= min_docs future books. Negatives are sampled."""
    rng = np.random.default_rng(seed)
    n = len(sl.concepts)
    linked_past = sl.past >= 1
    fut_deg = np.asarray((sl.future > 0).sum(1)).ravel()
    active = np.where(fut_deg > 0)[0] if present_in_future else np.arange(n)
    Fu = sp.triu(sl.future, k=1).tocoo()
    pos = [(i, j) for i, j, v in zip(Fu.row, Fu.col, Fu.data) if v >= min_docs and not linked_past[i, j]]
    pos_set = set(pos)
    k = len(pos) * neg_per_pos
    neg: set = set()
    tries = 0
    while len(neg) < k and tries < 50 * k + 1000:
        tries += 1
        i, j = sorted(rng.choice(active, 2, replace=False))
        if (i, j) in pos_set or linked_past[i, j] or sl.future[i, j] >= 1:
            continue
        neg.add((int(i), int(j)))
    pairs = np.array(pos + sorted(neg), dtype=np.int64).reshape(-1, 2)
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return pairs, y


def graph_features(sl: Slice, pairs: np.ndarray) -> dict[str, np.ndarray]:
    """Link-prediction scores from the graph at t, for the given pairs (dense algebra: n_concepts is small)."""
    A = (sl.past >= 1).astype(np.float32).toarray()
    np.fill_diagonal(A, 0)
    deg = A.sum(1).astype(np.float64)
    inv_log = (1.0 / np.log(np.maximum(deg, 2))).astype(np.float32)
    inv_deg = (1.0 / np.maximum(deg, 1)).astype(np.float32)
    i, j = pairs[:, 0], pairs[:, 1]
    cn = (A @ A)[i, j].astype(np.float64)
    aa = ((A * inv_log[None, :]) @ A)[i, j].astype(np.float64)
    ra = ((A * inv_deg[None, :]) @ A)[i, j].astype(np.float64)
    union = deg[i] + deg[j] - cn
    jac = np.where(union > 0, cn / np.maximum(union, 1), 0.0)
    pa = deg[i] * deg[j]
    return {"common neighbours": cn, "Adamic-Adar": aa, "resource allocation": ra, "Jaccard": jac,
            "preferential attachment": pa, "momentum": sl.momentum[i] + sl.momentum[j]}


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(scores)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def precision_at(scores: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-scores, kind="stable")[:k]
    return float(y[top].mean())


class Combiner:
    """Standardized log-features into a logistic regression, fit on an earlier slice only."""

    def __init__(self, names: list[str]):
        self.names = names

    @staticmethod
    def _tf(name: str, v: np.ndarray) -> np.ndarray:
        return v if name in ("momentum", "model similarity", "Jaccard") else np.log1p(np.maximum(v, 0))

    def _X(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        return np.stack([self._tf(n, feats[n]) for n in self.names], axis=1)

    def fit(self, feats: dict[str, np.ndarray], y: np.ndarray) -> "Combiner":
        from sklearn.linear_model import LogisticRegression

        X = self._X(feats)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - self.mu) / self.sd, y)
        return self

    def score(self, feats: dict[str, np.ndarray]) -> np.ndarray:
        return self.lr.decision_function((self._X(feats) - self.mu) / self.sd)

    def weights(self) -> dict[str, float]:
        return {n: float(w) for n, w in zip(self.names, self.lr.coef_[0])}


def model_vectors(model, tok, concepts: list[str], docs: list[Document], per_concept: int = 12,
                  max_chars: int = 400_000, max_tokens: int = 48, seed: int = 0) -> np.ndarray:
    """Contextual vector per concept: the frozen model's mean final hidden state over past sentences using it."""
    import torch

    want = {w: [] for w in concepts}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    for k in order:
        d = docs[k]
        for s in _SENT.split(d.text[:max_chars]):
            low = s.lower()
            for w in set(_WORD.findall(low)):
                lst = want.get(w)
                if lst is not None and len(lst) < per_concept and 40 < len(s) < 400:
                    lst.append(s.replace("\n", " "))
        if all(len(v) >= per_concept for v in want.values()):
            break
    d_model = model.cfg.d_model
    out = np.zeros((len(concepts), d_model))
    model.eval()
    with torch.no_grad():
        for ci, w in enumerate(concepts):
            sents = want[w]
            if not sents:
                continue
            ids = [tok.encode(s)[:max_tokens] for s in sents]
            L = max(len(x) for x in ids)
            x = torch.full((len(ids), L), tok.pad_id, dtype=torch.long)
            mask = torch.zeros(len(ids), L)
            for r, seq in enumerate(ids):
                x[r, : len(seq)] = torch.tensor(seq)
                mask[r, : len(seq)] = 1
            h = model.emb(x)
            for b in model.blocks:
                h = b(h, model.cos, model.sin)
            h = model.norm(h)
            v = (h * mask[..., None]).sum((0, 1)) / mask.sum()
            out[ci] = v.numpy()
    out -= out.mean(0, keepdims=True)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


def model_similarity(vecs: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", vecs[pairs[:, 0]], vecs[pairs[:, 1]])


def all_unlinked_pairs(sl: Slice) -> np.ndarray:
    """Every pair unlinked at t whose concepts both appear in the future books (the full ranking task)."""
    fut_deg = np.asarray((sl.future > 0).sum(1)).ravel()
    active = np.zeros(len(sl.concepts), bool)
    active[fut_deg > 0] = True
    linked = (sl.past >= 1).toarray()
    ok = np.triu(~linked & active[:, None] & active[None, :], k=1)
    i, j = np.nonzero(ok)
    return np.stack([i, j], axis=1).astype(np.int64)


def labels_for(sl: Slice, pairs: np.ndarray, min_docs: int = 2) -> np.ndarray:
    F = sl.future.tocsr()
    return np.asarray(F[pairs[:, 0], pairs[:, 1]]).ravel() >= min_docs
