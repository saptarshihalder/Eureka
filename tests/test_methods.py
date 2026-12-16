"""Tests for the judge, the panel, structured law search, the Swanson engine and the leak audit."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hindsight.audit.leak_power import (calibrated_audit, hc_null, higher_criticism, leave_one_out_nulls,  # noqa: E402
                                        replica_audit)
from hindsight.data.document import Document  # noqa: E402
from hindsight.labs.structured import fit_p_value, hybrid_discover, structured_discover  # noqa: E402
from hindsight.links.swanson import all_unlinked_pairs, build_slice, graph_features, labels_for  # noqa: E402
from hindsight.reward.influence import CountSketch, LexicalFuture, auc, perm_test_auc, spearman  # noqa: E402
from hindsight.reward.panel import (period_vocabulary, preregister, verify_prereg,  # noqa: E402
                                    vocabulary_violations)


def _doc(i, year, text):
    return Document(doc_id=f"d{i}", text=text, claimed_year=year, year=year)


# ------------------------------------------------------------------------------ judge statistics
def test_countsketch_preserves_inner_products():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(20000, generator=g), torch.randn(20000, generator=g)
    y = 0.6 * x + 0.8 * y
    cs = CountSketch(20000, 4096, seed=1)
    sx, sy = cs(x), cs(y)
    true = float(x @ y / (x.norm() * y.norm()))
    est = float(sx @ sy / (sx.norm() * sy.norm()))
    assert abs(est - true) < 0.05


def test_auc_and_permutation_test():
    assert auc([3, 4, 5], [0, 1, 2]) == 1.0
    assert auc([1, 1], [1, 1]) == 0.5
    assert perm_test_auc([5, 6, 7, 8, 9], [0, 1, 2, 3, 4], n=2000) < 0.01
    assert perm_test_auc([0, 1, 2], [3, 4, 5], n=2000) > 0.9
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_lexical_baseline_rewards_words_that_rise():
    past = [_doc(i, 1840, "the steam engine and the horse carriage " * 50) for i in range(3)]
    fut = [_doc(10 + i, 1860, "the telegraph wire and the steam engine " * 50) for i in range(3)]
    lex = LexicalFuture(past, fut)
    assert lex.score("telegraph wire") > lex.score("horse carriage")


# ------------------------------------------------------------------------------ panel
def test_vocabulary_rule_and_preregistration(tmp_path):
    docs = [_doc(0, 1840, "Water carries disease. water water disease disease"), _doc(1, 1900, "bacteria " * 9)]
    vocab = period_vocabulary(docs, 1850)
    assert vocabulary_violations("Water carries disease", vocab, min_count=1) == []
    assert vocabulary_violations("Bacteria in water", vocab, min_count=1) == ["bacteria"]
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"ideas": [{"label": "discovery", "text": "x"}]}))
    cfg = {"params": "head", "seed": 0}
    out = tmp_path / "prereg.json"
    preregister(panel, cfg, ["H1"], out, analysis={"n": 1})
    assert verify_prereg(out, panel, cfg)["hypotheses"] == ["H1"]
    with pytest.raises(ValueError):
        verify_prereg(out, panel, {"params": "all", "seed": 0})
    rec = json.loads(out.read_text())
    rec["hypotheses"] = ["H1 (edited)"]
    out.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        verify_prereg(out, panel, cfg)
    preregister(panel, cfg, ["H1"], out)
    panel.write_text(json.dumps({"ideas": []}))
    with pytest.raises(ValueError):
        verify_prereg(out, panel, cfg)


# ------------------------------------------------------------------------------ structured law search
def test_structured_search_finds_an_inverse_square_law_and_extrapolates():
    rng = np.random.default_rng(0)
    x = np.linspace(1.0, 5.0, 12)
    y = 2.5 / x ** 2 * (1 + rng.normal(0, 0.005, x.size))
    res = structured_discover(x[None], y, 0.005 * y, budget=60)
    pred = res.best.predict(np.array([[10.0]]))[0]
    assert abs(pred - 0.025) / 0.025 < 0.02


def test_structured_search_finds_a_rydberg_form():
    n = np.arange(3.0, 9.0)
    y = 1.0 / (0.002743 - 0.01097 / n ** 2)
    res = structured_discover(n[None], y, 1e-4 * y, budget=80)
    pred = res.best.predict(np.array([[12.0]]))[0]
    true = 1.0 / (0.002743 - 0.01097 / 144)
    assert abs(pred - true) / true < 0.005


# ------------------------------------------------------------------------------ Swanson engine
def test_swanson_slice_counts_abc_paths_and_future_links():
    past = [_doc(i, 1840, "apple berry. berry cherry. dates elder.") for i in range(3)]
    fut = [_doc(10 + i, 1860, "apple cherry. dates elder. apple dates berry.") for i in range(3)]
    sl = build_slice(past + fut, 1850, 20, n_concepts=10, skip_top=0, min_book_df=1)
    idx = {w: i for i, w in enumerate(sl.concepts)}
    assert {"apple", "berry", "cherry", "dates", "elder"} <= set(idx)
    pairs = all_unlinked_pairs(sl)
    keys = [tuple(sorted((sl.concepts[i], sl.concepts[j]))) for i, j in pairs]
    assert ("apple", "cherry") in keys and ("apple", "berry") not in keys
    y = labels_for(sl, pairs)
    f = graph_features(sl, pairs)
    k_ac, k_ad = keys.index(("apple", "cherry")), keys.index(("apple", "dates"))
    assert y[k_ac] and f["common neighbours"][k_ac] == 1 and f["common neighbours"][k_ad] == 0


def _concepts_under_hash_seed(root: str, seed: int) -> str:
    import os
    import subprocess
    code = (f"import sys; sys.path.insert(0, {root!r})\n"
            "from hindsight.data.document import Document\n"
            "from hindsight.links.swanson import build_slice\n"
            "words = 'apple berry cherry dates elder figs grape hazel'.split()\n"
            "docs = [Document(f'd{i}', ' '.join(words) + '.', claimed_year=1840, year=1840) for i in range(3)]\n"
            "print(build_slice(docs, 1850, 20, n_concepts=5, skip_top=0, min_book_df=1).concepts)\n")
    env = {**os.environ, "PYTHONHASHSEED": str(seed)}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout


def test_swanson_concepts_do_not_depend_on_string_hashing():
    # every word ties on every count, so only the tie-break decides which five become concepts
    root = str(Path(__file__).resolve().parents[1])
    outs = {_concepts_under_hash_seed(root, s) for s in (1, 2, 3)}
    assert len(outs) == 1


# ------------------------------------------------------------------------------ leak audit
def test_replica_audit_flags_an_outlier_and_not_a_replica():
    rng = np.random.default_rng(0)
    reps = [(float(a), float(b)) for a, b in rng.normal(0, 1, (8, 2))]
    assert replica_audit((-6.0, -6.0), reps).p_contrast < 0.01
    assert replica_audit((0.0, 0.0), reps).p_contrast > 0.2
    loo = leave_one_out_nulls(reps)
    assert len(loo) == 8 and all(0 < a.p_future < 1 for a in loo)


def test_higher_criticism_detects_a_sparse_shift():
    rng = np.random.default_rng(1)
    control = rng.normal(0, 1, 60)
    clean = rng.normal(0, 1, 60)
    sparse = clean.copy()
    sparse[:4] -= 6
    assert higher_criticism(sparse, control) > higher_criticism(clean, control)
    nh = hc_null(60, draws=500)
    null_delta = rng.normal(0, 1, 60)
    assert calibrated_audit(sparse, null_delta, nh)["p_min_bonferroni"] < 0.01
    assert calibrated_audit(clean, null_delta, nh)["p_hc"] > 0.01


def test_replay_audit_passes_the_honest_run_and_catches_a_forged_record():
    import dataclasses

    from hindsight.audit.replay import replay_audit, train_recorded, weights_sha256
    from hindsight.data.shards import TokenStream
    from hindsight.model.chronoformer import ChronoConfig, Chronoformer
    from hindsight.train.pretrain import TrainConfig

    torch.manual_seed(0)
    base = Chronoformer(ChronoConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64,
                                     max_seq_len=16, memory_layers=(1,), mem_n_keys=8, mem_heads=1, mem_topk=4,
                                     mem_key_dim=16))
    def stream(n, seed):
        r = np.random.default_rng(seed)
        return TokenStream(tokens=r.integers(0, 64, n).astype(np.int32), years=np.full(n, 1840, np.int16),
                           doc_idx=np.zeros(n, np.int32), doc_ids=[f"s{seed}"])

    past, leak = stream(4000, 1), stream(400, 2)
    cfg = TrainConfig(steps=6, batch_size=4, seq_len=12, lr=1e-2, warmup=2, seed=3, replay_frac=0.0, log_every=10_000)
    honest, rec = train_recorded(base, past, cfg)
    assert replay_audit(rec, base, past, shipped=honest)["passed"]
    cfg_leak = dataclasses.replace(cfg, replay_frac=0.2)
    leaked, rec_leak = train_recorded(base, past, cfg_leak, replay=[leak])
    forged = dataclasses.replace(rec, weights_sha256=weights_sha256(leaked))
    out = replay_audit(forged, base, past, shipped=leaked)
    assert not out["passed"] and not out["weights_match"] and out["max_abs_weight_diff"] > 0
    assert replay_audit(rec_leak, base, past, replay=[leak], shipped=leaked)["passed"]


def test_segment_replay_is_exact_keeps_checkpoints_and_finds_one_swapped_sequence():
    from hindsight.audit.replay import segment_audit, train_recorded, train_segmented
    from hindsight.data.shards import TokenStream
    from hindsight.model.chronoformer import ChronoConfig, Chronoformer
    from hindsight.train.pretrain import TrainConfig

    torch.manual_seed(0)
    base = Chronoformer(ChronoConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64,
                                     max_seq_len=16, memory_layers=(1,), mem_n_keys=8, mem_heads=1, mem_topk=4,
                                     mem_key_dim=16))
    r = np.random.default_rng(1)
    past = TokenStream(tokens=r.integers(0, 64, 4000).astype(np.int32), years=np.full(4000, 1840, np.int16),
                       doc_idx=np.zeros(4000, np.int32), doc_ids=["s1"])
    cfg = TrainConfig(steps=9, batch_size=4, seq_len=12, lr=1e-2, warmup=2, seed=3, replay_frac=0.0, log_every=10_000)
    _, rec0 = train_recorded(base, past, cfg)
    _, rec, snaps = train_segmented(base, past, cfg, every=3)
    assert rec.weights_sha256 == rec0.weights_sha256            # checkpointing does not change the run
    assert [c["step"] for c in rec.checkpoints] == [0, 3, 6, 9]
    for _ in range(2):                                          # a second audit sees the same checkpoints
        a = segment_audit(rec, snaps, base, past, tol=0.0)
        assert a["passed"] and a["checkpoints_unchanged"] and [s["rel_dist"] for s in a["segments"]] == [0.0] * 3
    other = torch.from_numpy(r.integers(0, 64, 13).astype(np.int64))

    def swap(step, x, y):
        if step != 4:
            return x, y
        x, y = x.clone(), y.clone()
        x[0], y[0] = other[:-1], other[1:]
        return x, y

    _, rec_l, snaps_l = train_segmented(base, past, cfg, every=3, batch_hook=swap)
    a = segment_audit(rec_l, snaps_l, base, past, tol=0.0)
    d = [s["rel_dist"] for s in a["segments"]]
    assert not a["passed"] and d[0] == 0.0 and d[1] > 1e-4 and d[2] == 0.0

    # routing witness: an honest witness replays exactly; a forged slot choice is caught
    _, rec_w, snaps_w = train_segmented(base, past, cfg, every=3, witness=True)
    assert rec_w.weights_sha256 == rec0.weights_sha256          # recording the choices changes nothing
    a = segment_audit(rec_w, snaps_w, base, past, tol=0.0, witness=True)
    assert a["passed"] and all(s["flips"] == 0 and s["max_gap"] == 0.0 for s in a["segments"])
    forged = [t.copy() for t in snaps_w[1]["witness"]]
    forged[0] = np.roll(forged[0], 1, axis=1)                   # give token t the slots of token t - 1
    snaps_w[1]["witness"] = forged
    a = segment_audit(rec_w, snaps_w, base, past, tol=0.0, witness=True)
    bad = a["segments"][1]
    assert not a["passed"] and not bad["witness_matches"] and bad["max_gap"] > 1e-3

    # a forger who swaps in leaked text and publishes the honest batch's routing: the witness looks clean,
    # the weights do not
    from hindsight.audit.replay import leaked_batch

    windows = torch.from_numpy(r.integers(0, 64, (2, 13)).astype(np.int64))
    _, rec_f, snaps_f = train_segmented(base, past, cfg, every=3, witness=True, hook_factory=leaked_batch(4, 1, windows))
    a = segment_audit(rec_f, snaps_f, base, past, tol=0.0, witness=True)
    seg = a["segments"][1]
    assert seg["witness_matches"] and seg["witness_ok"] and seg["max_gap"] == 0.0
    assert not a["passed"] and seg["rel_dist"] > 1e-4 and a["segments"][0]["rel_dist"] == 0.0


def test_hybrid_keeps_a_fitting_law_and_escalates_on_a_rejected_one():
    rng = np.random.default_rng(0)
    x = np.linspace(1.0, 4.0, 40)[None]
    y = 2.5 * x[0] ** 1.5
    s = 0.02 * y
    kept = hybrid_discover(x, y + rng.normal(0, s), s, budget=120, seed=0)
    assert not kept.escalated and kept.gof_p >= 0.01 and kept.stage == "structured"
    assert fit_p_value(kept.best) == kept.gof_p
    y2 = 2 + np.sin(x[0] ** 2)                   # no power law, exponential or straight line fits this
    s2 = 0.02 * y2
    esc = hybrid_discover(x, y2 + rng.normal(0, s2), s2, budget=120, seed=0)
    assert esc.escalated and esc.gof_p < 0.01
    assert esc.n_evaluated <= 120               # the general search only gets what is left of the budget

